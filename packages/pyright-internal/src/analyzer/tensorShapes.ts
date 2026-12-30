/*
 * tensorShapes.ts
 *
 * Shape comments on tensors. A comment that starts with a bracket after an assignment
 * (`logp = logits.log_softmax(-1)  # [C B T V]`), a variable annotation
 * (`logits: Tensor  # [C, B, T, V]`) or a docstring line naming a parameter (`t: [C]`)
 * gives the torch.Tensor values there that shape. The shape is the text inside the
 * brackets, kept as written, and the tensor prints as Tensor[C B T V]. It travels with
 * the type (copies, reads later on, attribute access), and any operation on the tensor
 * gives a plain Tensor again. Display only: nothing is checked against it.
 */

import {
    ArgCategory,
    ArgumentNode,
    AssignmentNode,
    CallNode,
    ClassNode,
    ComprehensionNode,
    DictionaryKeyEntryNode,
    ExpressionNode,
    FunctionNode,
    IndexNode,
    ModuleNode,
    ParamCategory,
    ParameterNode,
    ParseNode,
    ParseNodeType,
    ReturnNode,
    ShapeComment,
    ShapeSpec,
    SliceNode,
    isExpressionNode,
} from '../parser/parseNodes';
import { KeywordType, OperatorType } from '../parser/tokenizerTypes';
import { getDocString, getModuleNode, printExpression } from './parseTreeUtils';
import { getChildNodes } from './parseTreeWalker';
import {
    AnyType,
    ClassType,
    FunctionType,
    OverloadedType,
    Type,
    UnknownType,
    isAnyOrUnknown,
    isClass,
    isClassInstance,
    isFunction,
    isModule,
    isOverloaded,
    isUnion,
} from './types';
import { doForEachSubtype, getSpecializedTupleType, isTupleClass, mapSubtypes, requiresSpecialization, specializeTupleClass } from './typeUtils';
import { Shape, ShapeSeparator, exactDivisions, isSameShapeText, parseShape, restyleShape, splitTopLevel } from './shapeText';

// `# [?]`: no shape of its own, it asks the editor to show the worked-out one there.
// (`# []` is a 0-d tensor: an editor types the closing bracket for you, so an empty pair
// doesn't say anything was asked for.)
export function isShapeMarker(comment: ShapeComment): boolean {
    const spec = comment.specs[0];
    return comment.specs.length === 1 && spec.kind === 'tensor' && spec.shape === '?';
}

export interface ShapeCommentOptions {
    // torch.Tensor: an empty list takes it as its element (`norms = []  # [[C]]`).
    getTensorType?: () => ClassType | undefined;

    // numpy.ndarray, for a spec that says `np`.
    getArrayType?: () => ClassType | undefined;

    // A builtin class by name, for an empty dict's key (`acts = {}  # {str: [B, T, E]}`).
    getBuiltinType?: (name: string) => Type | undefined;
}

// Puts a comment's specs on a type. Several specs go one per element of a tuple, left to
// right: the names of a tuple target (`x, y = ...`, nested tuples flattened; a count that
// doesn't match leaves it alone), else the elements of a tuple value (a returned tuple, an
// `out:` line). `each` gives its one spec to every name or element. One spec without `each`
// is the value's: `[B, T]` its tensors, `[[B, T]]` a list's elements, `{str: [B, T]}` a dict's
// values; it never spreads over a tuple.
export function applyShapeComment(
    type: Type,
    comment: ShapeComment,
    target?: ExpressionNode,
    options?: ShapeCommentOptions
): Type {
    const specs = comment.specs;
    const tupleTarget = target ? unwrapTarget(target) : undefined;
    const isTupleTarget =
        !!tupleTarget && (tupleTarget.nodeType === ParseNodeType.Tuple || tupleTarget.nodeType === ParseNodeType.List);
    if (comment.each) {
        return isTupleTarget
            ? applySpecsByTarget(type, specs, tupleTarget!, { index: 0 }, options) ?? type
            : applySpecsToElements(type, specs, options) ?? type;
    }
    if (comment.signature) {
        return applyTensorSignature(type, comment.shape);
    }
    if (isTupleTarget) {
        const targets: ExpressionNode[] = [];
        collectTargets(tupleTarget!, targets);
        if (targets.length !== specs.length) {
            return type;
        }
        return applySpecsByTarget(type, specs, tupleTarget!, { index: 0 }, options) ?? type;
    }
    if (specs.length > 1) {
        return applySpecsToElements(type, specs, options) ?? type;
    }
    return applySpec(type, specs[0], options);
}

function unwrapTarget(target: ExpressionNode): ExpressionNode {
    return target.nodeType === ParseNodeType.TypeAnnotation ? target.d.valueExpr : target;
}

// One spec on one value.
export function applySpec(type: Type, spec: ShapeSpec, options?: ShapeCommentOptions): Type {
    switch (spec.kind) {
        case 'tensor': {
            // An Any value (`w = zs[0] @ W  # [D]` with zs untyped): the comment says it's a
            // tensor, as an unannotated parameter's shape line does.
            if (isAnyOrUnknown(type)) {
                type = emptyElement(spec, options) ?? type;
            }
            return applyTensorShape(type, spec);
        }
        case 'signature':
            return applyTensorSignature(type, spec.text);
        case 'list':
            return mapSubtypes(type, (subtype) => {
                if (!isClassInstance(subtype) || ClassType.isShapedArray(subtype)) {
                    return subtype;
                }
                // An nn.ModuleList: its modules (`[(...) -> ...]`).
                if (subtype.priv.torchModuleListElement) {
                    return ClassType.cloneForTorchModuleListElement(
                        subtype,
                        applySpec(subtype.priv.torchModuleListElement, spec.element, options)
                    );
                }
                if (isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
                    return specializeTupleClass(
                        subtype,
                        subtype.priv.tupleTypeArgs.map((arg) => ({ ...arg, type: applySpec(arg.type, spec.element, options) }))
                    );
                }
                const typeArgs = subtype.priv.typeArgs;
                if (!typeArgs || typeArgs.length === 0) {
                    return subtype;
                }
                // An empty list: what the comment says it will hold (tensors, or lists or dicts of them).
                const element = isAnyOrUnknown(typeArgs[0]) ? emptyElement(spec.element, options) ?? typeArgs[0] : typeArgs[0];
                const shaped = applySpec(element, spec.element, options);
                let result =
                    shaped === typeArgs[0]
                        ? subtype
                        : ClassType.specialize(subtype, [shaped, ...typeArgs.slice(1)], subtype.priv.isTypeArgExplicit);
                if (spec.count !== undefined && result.priv.torchModuleListLength !== spec.count) {
                    result = ClassType.cloneForTorchModuleListLength(result, spec.count);
                }
                return result;
            });
        case 'dict':
            return mapSubtypes(type, (subtype) => {
                const typeArgs = isClassInstance(subtype) ? subtype.priv.typeArgs : undefined;
                if (!isClassInstance(subtype) || !typeArgs || typeArgs.length < 2) {
                    return subtype;
                }
                // An empty dict: the comment's key type and tensors are what it will hold.
                let key = typeArgs[0];
                const value = isAnyOrUnknown(typeArgs[1]) ? emptyElement(spec.value, options) ?? typeArgs[1] : typeArgs[1];
                if (isAnyOrUnknown(key) && value !== typeArgs[1]) {
                    key = options?.getBuiltinType?.(spec.key) ?? key;
                }
                const shaped = applySpec(value, spec.value, options);
                let result =
                    shaped === typeArgs[1] && key === typeArgs[0]
                        ? subtype
                        : ClassType.specialize(subtype, [key, shaped, ...typeArgs.slice(2)], subtype.priv.isTypeArgExplicit);
                const entries = subtype.priv.knownEntries;
                if (entries && value !== typeArgs[1]) {
                    // An empty dict the comment types: like an annotation, it holds any keys.
                    result = ClassType.cloneForKnownEntries(result, undefined);
                } else if (entries) {
                    // Known keys: each value takes the spec.
                    const shapedEntries = new Map<string, Type>();
                    entries.forEach((entryType, entryKey) =>
                        shapedEntries.set(entryKey, applySpec(entryType, spec.value, options))
                    );
                    result = ClassType.cloneForKnownEntries(result, shapedEntries);
                }
                return result;
            });
        case 'tuple':
            return mapSubtypes(type, (subtype) => {
                if (!isClassInstance(subtype) || !isTupleClass(subtype) || !subtype.priv.tupleTypeArgs) {
                    return subtype;
                }
                const args = subtype.priv.tupleTypeArgs;
                if (args.some((arg) => arg.isUnbounded) || args.length !== spec.items.length) {
                    return subtype;
                }
                return specializeTupleClass(
                    subtype,
                    args.map((arg, index) => ({ ...arg, type: applySpec(arg.type, spec.items[index], options) }))
                );
            });
    }
}

// What an empty list or dict holds, by its comment: a tensor for `[[C]]`, a list for
// `[L * [[T, D]]]`, a dict for `[{str: [D]}]` (then shaped by applySpec, as a value would be).
function emptyElement(spec: ShapeSpec, options: ShapeCommentOptions | undefined): Type | undefined {
    switch (spec.kind) {
        case 'tensor': {
            const arrayClass = spec.numpy ? options?.getArrayType?.() : options?.getTensorType?.();
            return arrayClass ? ClassType.cloneAsInstance(arrayClass) : undefined;
        }
        case 'list':
        case 'dict': {
            // list[Unknown] / dict[Unknown, Unknown], for applySpec to fill in.
            const builtin = options?.getBuiltinType?.(spec.kind);
            if (!builtin || !isClassInstance(builtin)) {
                return undefined;
            }
            const params = builtin.shared.typeParams;
            return ClassType.specialize(builtin, params.map(() => UnknownType.create()));
        }
        default:
            return undefined;
    }
}

// Specs along a tuple target's names: one spec for all, or specs[next.index...] one per name.
// Undefined when the names and the value's tuple don't line up; a value that isn't a tuple (a
// generator, a list) is left to each name's own comment.
function applySpecsByTarget(
    type: Type,
    specs: ShapeSpec[],
    target: ExpressionNode,
    next: { index: number },
    options: ShapeCommentOptions | undefined
): Type | undefined {
    const items =
        target.nodeType === ParseNodeType.Tuple || target.nodeType === ParseNodeType.List ? target.d.items : null;
    if (items === null) {
        const spec = specs.length === 1 ? specs[0] : specs[next.index++];
        return spec ? applySpec(type, spec, options) : undefined;
    }
    if (!isClassInstance(type) || !isTupleClass(type)) {
        return type;
    }
    const args = type.priv.tupleTypeArgs;
    if (!args || args.some((arg) => arg.isUnbounded) || items.length !== args.length) {
        return undefined;
    }
    const newArgs = [];
    for (let index = 0; index < args.length; index++) {
        const item = items[index];
        if (item.nodeType === ParseNodeType.Unpack) {
            return undefined;
        }
        const argType = applySpecsByTarget(args[index].type, specs, item, next, options);
        if (!argType) {
            return undefined;
        }
        newArgs.push({ ...args[index], type: argType });
    }
    return specializeTupleClass(type, newArgs);
}

// Specs on the elements of a tuple value (`return x, y  # [B, T+1], [B, T]`, an `out:` line):
// one for all (`each`), or one per element.
function applySpecsToElements(type: Type, specs: ShapeSpec[], options: ShapeCommentOptions | undefined): Type | undefined {
    return mapSubtypes(type, (subtype) => {
        if (!isClassInstance(subtype) || !isTupleClass(subtype) || !subtype.priv.tupleTypeArgs) {
            return subtype;
        }
        const args = subtype.priv.tupleTypeArgs;
        if (specs.length === 1) {
            return specializeTupleClass(
                subtype,
                args.map((arg) => ({ ...arg, type: applySpec(arg.type, specs[0], options) }))
            );
        }
        if (args.some((arg) => arg.isUnbounded) || args.length !== specs.length) {
            return subtype;
        }
        return specializeTupleClass(
            subtype,
            args.map((arg, index) => ({ ...arg, type: applySpec(arg.type, specs[index], options) }))
        );
    });
}

// A written dtype (`# long[B, T]`) replaces the tensor's, `float` clears it; with none written,
// the dtype the tensor has stays. A spec that says `np` is for numpy arrays, any other for tensors.
function applyTensorShape(type: Type, spec: TensorText): Type {
    const { shape, dtype, numpy } = spec;
    return mapSubtypes(type, (subtype) => {
        if (!isClassInstance(subtype) || !ClassType.isShapedArray(subtype) || ClassType.isNumpyArray(subtype) !== !!numpy) {
            return subtype;
        }
        const shaped = ClassType.cloneForTensorShape(subtype, shape);
        return dtype === undefined
            ? shaped
            : ClassType.cloneForTensorDtype(shaped, dtype === 'float' && !numpy ? undefined : dtype);
    });
}

// Gives the callable instances in a type (modules, not tensors) the signature.
function applyTensorSignature(type: Type, signature: string): Type {
    return mapSubtypes(type, (subtype) =>
        !isClassInstance(subtype) || ClassType.isShapedArray(subtype)
            ? subtype
            : ClassType.cloneForTensorSignature(subtype, signature)
    );
}

// The shape comment of the statement a variable's name belongs to: the name is the
// target of an assignment (`x = ...  # [B]`, `x: Tensor = ...  # [B]`) or a variable
// annotation (`x: Tensor  # [B]`). A name inside a tuple target takes an `each` comment's
// spec, or its own spec of a `[..], [..]` comment (by its place among the target's names, nested
// tuples flattened); the caller gets a plain comment for the one name.
export function getShapeCommentForTarget(nameNode: ParseNode): ShapeComment | undefined {
    let node: ParseNode = nameNode;
    let leaf: ParseNode | undefined;

    while (node.parent) {
        const parent: ParseNode = node.parent;
        if (parent.nodeType === ParseNodeType.Tuple || parent.nodeType === ParseNodeType.List) {
            leaf ??= node;
        } else if (parent.nodeType === ParseNodeType.TypeAnnotation) {
            if (parent.d.valueExpr !== node) {
                return undefined;
            }
            if (parent.d.shapeComment) {
                return pickComment(parent.d.shapeComment, parent.d.valueExpr, leaf);
            }
        } else if (parent.nodeType === ParseNodeType.Assignment) {
            if (parent.d.leftExpr !== node) {
                return undefined;
            }
            return parent.d.shapeComment ? pickComment(parent.d.shapeComment, parent.d.leftExpr, leaf) : undefined;
        } else if (parent.nodeType !== ParseNodeType.MemberAccess || parent.d.member !== node) {
            return undefined;
        }
        node = parent;
    }

    return undefined;
}

// `leaf`: the name's own item in the tuple target, or undefined when the target isn't a tuple.
function pickComment(comment: ShapeComment, target: ExpressionNode, leaf: ParseNode | undefined): ShapeComment | undefined {
    if (isShapeMarker(comment)) {
        return undefined;
    }
    if (!leaf) {
        return comment;
    }
    if (comment.each) {
        return commentForSpec(comment, comment.specs[0]);
    }
    if (comment.signature) {
        return undefined;
    }
    const targets: ExpressionNode[] = [];
    collectTargets(target, targets);
    const index = targets.indexOf(leaf as ExpressionNode);
    if (targets.length !== comment.specs.length || index < 0) {
        return undefined;
    }
    return commentForSpec(comment, comment.specs[index]);
}

function commentForSpec(comment: ShapeComment, spec: ShapeSpec): ShapeComment {
    return {
        ...comment,
        specs: [spec],
        shape: spec.kind === 'tensor' ? spec.shape : ShapeComment.write(spec),
        dtype: spec.kind === 'tensor' ? spec.dtype : undefined,
        each: undefined,
        ...(spec.kind === 'signature' ? { signature: { inputs: spec.inputs, outputs: spec.outputs } } : {}),
    };
}

// A function's return shape from its docstring: a line `out: [B, T]`, with the tuple forms
// `out: x, y each [B, T]` (one shape for both), `out: x, y [B, T+1], [B, T]` (names before the
// shapes are for the reader). `returns:` and `return:` work too.
const returnShapeCache = new WeakMap<FunctionNode, ShapeComment | null>();
const returnLineRegEx = /^\s*(?:out|returns?)\s*:(.*)$/;

export function getReturnShapeFromDocstring(functionNode: FunctionNode): ShapeComment | undefined {
    const cached = returnShapeCache.get(functionNode);
    if (cached !== undefined) {
        return cached ?? undefined;
    }
    // A comment after the signature's colon comes first: `) -> Tensor:  # [B, T, V]`.
    const returnComment = functionNode.d.returnShapeComment;
    if (returnComment && !isShapeMarker(returnComment) && !returnComment.signature) {
        returnShapeCache.set(functionNode, returnComment);
        return returnComment;
    }
    let result: ShapeComment | undefined;
    for (const line of getShapeLines(functionNode)) {
        const match = line.match(returnLineRegEx);
        const start = match ? ShapeComment.search(match[1]) : -1;
        if (!match || start < 0) {
            continue;
        }
        const parsed = ShapeComment.parse(match[1].slice(start));
        if (parsed && parsed.shape !== '?') {
            const { closeIndex, length, ...comment } = parsed;
            result = { ...comment, closeBracketOffset: -1 };
            break;
        }
    }
    returnShapeCache.set(functionNode, result ?? null);
    return result;
}

// The lines that can give a function's shapes: its docstring's, then the comment lines at the
// top of its body (`# x: [B, T]`).
function getShapeLines(functionNode: FunctionNode): string[] {
    const docString = getDocString(functionNode.d.suite.d.statements);
    return [...(docString?.split(/\r?\n/) ?? []), ...(functionNode.d.leadingComments ?? [])];
}

// A parameter's shape from its function's docstring or top comments: a line `name: [shape]`,
// maybe with a dtype (`idx: long[B, T]`), or a container's spec, as a variable's comment writes it
// (`stories: [long[T]]`, `zs: L * [[T, H]]`, `acts: {str: [B, T, D]}`, `pair: [B], [T]` a tuple).
// `x, y: [B]` (or `x, y: each [B]`) gives both the shape, `x, y: [B], [T]` one each. `spec` is
// what's written; `shape` and `dtype` are set when it's a tensor.
export interface ParamShape {
    spec: ShapeSpec;
    shape?: string | undefined;
    dtype?: string | undefined;
}

function paramShapeOf(spec: ShapeSpec): ParamShape {
    return spec.kind === 'tensor' ? { spec, shape: spec.shape, dtype: spec.dtype } : { spec };
}

// One value's spec from a comment's: several make a tuple (`[B], [T]`).
function singleSpec(specs: ShapeSpec[]): ShapeSpec {
    return specs.length === 1 ? specs[0] : { kind: 'tuple', items: specs };
}

export function getParamShapeFromDocstring(paramNode: ParameterNode): ParamShape | undefined {
    // A comment at the end of the parameter's line comes first: `x: Tensor,  # [B, T]`.
    const comment = paramNode.d.shapeComment;
    if (comment && !isShapeMarker(comment) && !comment.each) {
        return paramShapeOf(singleSpec(comment.specs));
    }
    const name = paramNode.d.name?.d.value;
    const functionNode = paramNode.parent;
    if (!name || functionNode?.nodeType !== ParseNodeType.Function) {
        return undefined;
    }
    for (const line of getShapeLines(functionNode as FunctionNode)) {
        const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*:\s*(.*)$/);
        const names = match?.[1].split(',').map((text) => text.trim());
        // Several names are parameters sharing a shape only when they all are: prose (`first, x: [..]`) isn't.
        const params = (functionNode as FunctionNode).d.params;
        if (
            !match ||
            !names!.includes(name) ||
            (names!.length > 1 && !names!.every((text) => params.some((param) => param.d.name?.d.value === text)))
        ) {
            continue;
        }
        const parsed = ShapeComment.parse(match[2]);
        // `x: [B, T, C] or [B, T - 1, C]` isn't one shape.
        if (!parsed || /^\s*or\b/.test(match[2].slice(parsed.length)) || isShapeMarker({ ...parsed, closeBracketOffset: 0 })) {
            continue;
        }
        if (parsed.each || parsed.specs.length === 1) {
            return paramShapeOf(parsed.specs[0]);
        }
        if (names!.length === 1) {
            return paramShapeOf(singleSpec(parsed.specs));
        }
        // One spec per name, left to right.
        if (parsed.specs.length === names!.length) {
            return paramShapeOf(parsed.specs[names!.indexOf(name)]);
        }
    }
    return undefined;
}

// Whether a spec is for numpy arrays (`np[B, T]`, a list of them, ...).
export function isNumpySpec(spec: ShapeSpec): boolean {
    switch (spec.kind) {
        case 'tensor':
            return !!spec.numpy;
        case 'list':
            return isNumpySpec(spec.element);
        case 'dict':
            return isNumpySpec(spec.value);
        case 'tuple':
            return spec.items.some(isNumpySpec);
        case 'signature':
            return false;
    }
}

// A value of the type a spec writes, for a parameter with no annotation: a tensor for `[B, T]`, a
// list or dict of tensors for `[[B, T]]` or `{str: [B, T]}`.
export function typeForSpec(spec: ShapeSpec, options: ShapeCommentOptions): Type | undefined {
    const empty = emptyElement(spec, options);
    return empty ? applySpec(empty, spec, options) : undefined;
}

// The shape of what iterating a tensor of this shape gives: [3, B, T] gives [B, T].
export function getIteratedTensorShape(shape: string): string | undefined {
    const parsed = parseShape(shape);
    if (!parsed || parsed.dims.length === 0) {
        return undefined;
    }
    return formatShape({ dims: parsed.dims.slice(1), sep: parsed.sep });
}

// How many items a list display or list comprehension makes, as a size: [a, b] is 2,
// [f() for _ in range(n_head)] is n_head (or the legend's letter for it).
export function getListLengthText(node: ExpressionNode, context: ShapeInferenceContext): string | undefined {
    if (node.nodeType !== ParseNodeType.List && node.nodeType !== ParseNodeType.Tuple) {
        return undefined;
    }
    const items = node.d.items;
    const comprehension = items.length === 1 ? items[0] : undefined;
    if (comprehension?.nodeType !== ParseNodeType.Comprehension) {
        return items.some((item) => item.nodeType === ParseNodeType.Unpack) ? undefined : String(items.length);
    }
    const clauses = comprehension.d.forIfNodes;
    if (clauses.length !== 1 || clauses[0].nodeType !== ParseNodeType.ComprehensionFor) {
        return undefined;
    }
    return new ShapeInference(context).iterationCount(clauses[0].d.iterableExpr);
}

// The dim of a shaped tensor that a call reads: len(rows) of a [n, T+1] tensor is n, as are
// rows.size(0) and rows.shape[0].
export function getDimReadBy(node: ExpressionNode, context: ShapeInferenceContext): string | undefined {
    return new ShapeInference(context).dimReadBy(node);
}

// The type with its tensors' shapes dropped: what a list, set or dict holds, since one
// can later hold tensors of other shapes (`xs = [a]; xs.append(b)`). Tuples keep them.
export function removeTensorShapes(type: Type): Type {
    return mapSubtypes(type, (subtype) =>
        isClassInstance(subtype) && subtype.priv.tensorFields
            ? ClassType.cloneForTensorFields(subtype, undefined)
            : isClassInstance(subtype) && (subtype.priv.tensorShape !== undefined || subtype.priv.tensorDtype !== undefined)
            ? ClassType.cloneForTensorDtype(ClassType.cloneForTensorShape(subtype, undefined), undefined)
            : subtype
    );
}

// ---------------------------------------------------------------------------------------
// Working shapes out. A shape's text is split into dims ("C, B, T, V" or "C B T V"); the
// operations below compute the result's dims. They print in the project's style
// (`shapeSeparator`, see typePrinter), whatever style they were written or worked out in. Dim sizes
// add and subtract (T+1 sliced by :-1 is T), anything else is kept as text. Whatever isn't
// handled gives a plain Tensor.

const maxDims = 12;
const maxDimLength = 40;

function formatShape(shape: Shape): string | undefined {
    if (shape.dims.length > maxDims || shape.dims.some((dim) => dim.length > maxDimLength)) {
        return undefined;
    }
    // A source with 0 or 1 dims says nothing about the style: commas.
    return shape.dims.join(shape.sep ?? ', ');
}

// A dim size as a sum: atoms ("T", "B*T", "(B T)") with whole-number counts, plus a constant.
interface DimSum {
    atoms: Map<string, number>;
    constant: number;
}

function parseDimSum(dim: string): DimSum {
    const text = dim.replace(/\s+/g, '');
    const sum: DimSum = { atoms: new Map(), constant: 0 };
    let depth = 0;
    let start = 0;
    const addTerm = (term: string) => {
        let sign = 1;
        while (term.startsWith('+') || term.startsWith('-')) {
            if (term[0] === '-') {
                sign = -sign;
            }
            term = term.slice(1);
        }
        if (term === '') {
            return;
        }
        // A count in front, written 3*E or 3E, is a count of E.
        const counted = term.match(/^(\d+)\*?([A-Za-z_][A-Za-z0-9_.]*)$/);
        if (/^\d+$/.test(term)) {
            sum.constant += sign * Number(term);
        } else if (counted) {
            sum.atoms.set(counted[2], (sum.atoms.get(counted[2]) ?? 0) + sign * Number(counted[1]));
        } else {
            sum.atoms.set(term, (sum.atoms.get(term) ?? 0) + sign);
        }
    };
    for (let i = 0; i < text.length; i++) {
        const char = text[i];
        if (char === '(' || char === '[') {
            depth++;
        } else if (char === ')' || char === ']') {
            depth--;
        } else if (depth === 0 && (char === '+' || char === '-') && i > start) {
            addTerm(text.slice(start, i));
            start = i;
        }
    }
    addTerm(text.slice(start));
    return sum;
}

function formatDimSum(sum: DimSum): string {
    let text = '';
    sum.atoms.forEach((count, atom) => {
        if (count === 0) {
            return;
        }
        const magnitude = Math.abs(count) === 1 ? atom : `${Math.abs(count)}*${atom}`;
        text += count < 0 ? `-${magnitude}` : text === '' ? magnitude : `+${magnitude}`;
    });
    if (text === '') {
        return String(sum.constant);
    }
    if (sum.constant !== 0) {
        text += sum.constant > 0 ? `+${sum.constant}` : `-${-sum.constant}`;
    }
    return text;
}

// `_`: a size not known (how many items a list has, how many positions a mask keeps). Anything
// worked out from it is `_` too, and two `_` are never the same size.
const unknownDim = '_';

function hasUnknownDim(dim: string): boolean {
    const atoms: string[] = dim.match(/[A-Za-z_][A-Za-z0-9_.]*/g) ?? [];
    return atoms.includes(unknownDim);
}

function addDims(dims: string[]): string {
    if (dims.some(hasUnknownDim)) {
        return unknownDim;
    }
    const total: DimSum = { atoms: new Map(), constant: 0 };
    const add = (sum: DimSum, times = 1) => {
        sum.atoms.forEach((count, atom) => total.atoms.set(atom, (total.atoms.get(atom) ?? 0) + times * count));
        total.constant += times * sum.constant;
    };
    for (const dim of dims) {
        add(parseDimSum(dim));
    }
    // Parts that divide evenly add up: Dh/2 and Dh/2 is Dh, 2*(Dh/2) too.
    total.atoms.forEach((count, atom) => {
        if (count === 0 || !atom.includes('/') || (Math.abs(count) < 2 && !atom.includes('*'))) {
            return;
        }
        const whole = multiplyDims([String(Math.abs(count)), atom]);
        if (!whole.includes('/')) {
            total.atoms.delete(atom);
            add(parseDimSum(whole), Math.sign(count));
        }
    });
    return formatDimSum(total);
}

function subtractDim(dim: string, amount: string): string {
    if (hasUnknownDim(dim) || hasUnknownDim(amount)) {
        return unknownDim;
    }
    const sum = parseDimSum(amount);
    const negated: DimSum = { atoms: new Map(), constant: -sum.constant };
    sum.atoms.forEach((count, atom) => negated.atoms.set(atom, -count));
    return addDims([dim, formatDimSum(negated)]);
}

// A dim of at most this size: ≤B, ≤(T+1). At most an at-most size is the same.
function atMost(dim: string): string {
    if (dim.startsWith('≤') || hasUnknownDim(dim)) {
        return dim;
    }
    return /^[A-Za-z0-9_.*]+$/.test(dim) ? `≤${dim}` : `≤(${dim})`;
}

// The size an at-most dim is bounded by: ≤B is B, ≤(T+1) is T+1.
function atMostBound(dim: string): string | undefined {
    if (!dim.startsWith('≤')) {
        return undefined;
    }
    const bound = dim.slice(1);
    return isOneGroup(bound) ? bound.slice(1, -1) : bound;
}

// Dims written differently but equal in size ("T+1-1" and "T") are the same.
function canonicalDim(dim: string): string {
    const sum = parseDimSum(dim);
    const atoms = [...sum.atoms.entries()].filter(([, count]) => count !== 0).sort(([a], [b]) => (a < b ? -1 : 1));
    return formatDimSum({ atoms: new Map(atoms), constant: sum.constant });
}

// A dim for comparing, with its divisions put back together: 2*(D/2) is D, n//B is n/B.
function comparableDim(dim: string): string {
    return canonicalDim(addDims([exactDivisions(dim)]));
}

function sameDim(dim1: string, dim2: string): boolean {
    if (hasUnknownDim(dim1) || hasUnknownDim(dim2)) {
        return false;
    }
    return dim1 === dim2 || comparableDim(dim1) === comparableDim(dim2);
}

// Whether a size is the dim divided by one thing: n/B and n/(B*C) of n, but not n/B*C or n/B+1,
// which can be more than n.
function isPartOf(size: string, dim: string): boolean {
    const parts = splitTopLevel(size, (char) => char === '/');
    if (parts.length !== 2 || hasUnknownDim(size)) {
        return false;
    }
    const [whole, divisor] = parts;
    return (
        (/^[A-Za-z0-9_.*]+$/.test(whole) || isOneGroup(whole)) &&
        (/^[A-Za-z0-9_.]+$/.test(divisor) || isOneGroup(divisor)) &&
        sameDim(isOneGroup(whole) ? whole.slice(1, -1) : whole, dim)
    );
}

function productDim(dims: string[]): string {
    if (dims.some(hasUnknownDim)) {
        return unknownDim;
    }
    // A 1 changes nothing: B*T*1 is B*T.
    dims = dims.filter((dim) => dim !== '1');
    if (dims.length === 0) {
        return '1';
    }
    if (dims.length === 1) {
        return dims[0];
    }
    return dims.map((dim) => (/[+\-\s]/.test(dim) ? `(${dim})` : dim)).join('*');
}

// A dim's factors: "B*T" is B and T, "(T+1)" is T+1, "1"s are dropped.
function dimFactors(dim: string): string[] {
    return splitTopLevel(dim, (char) => char === '*')
        .map((factor) => factor.trim())
        .map((factor) => (isOneGroup(factor) ? factor.slice(1, -1) : factor))
        .flatMap((factor) => {
            // 3E is 3 and E.
            const counted = factor.match(/^(\d+)([A-Za-z_][A-Za-z0-9_.]*)$/);
            return counted ? [counted[1], counted[2]] : [factor];
        })
        .filter((factor) => factor !== '' && factor !== '1');
}

// "(T+1)", but not "(A)-(B)": the first ( closes at the end.
function isOneGroup(text: string): boolean {
    if (!text.startsWith('(') || !text.endsWith(')')) {
        return false;
    }
    let depth = 0;
    for (let i = 0; i < text.length; i++) {
        depth += text[i] === '(' ? 1 : text[i] === ')' ? -1 : 0;
        if (depth === 0 && i < text.length - 1) {
            return false;
        }
    }
    return true;
}

// The size a -1 stands for: the source's factors with the given sizes' factors taken out,
// or undefined when a given factor isn't one of the source's.
function remainingDim(source: string[], given: string[]): string | undefined {
    const left = source.flatMap(dimFactors);
    for (const factor of given.flatMap(dimFactors)) {
        const index = left.findIndex((other) => sameDim(other, factor));
        if (index < 0) {
            return undefined;
        }
        left.splice(index, 1);
    }
    return productDim(left);
}

// The size a -1 stands for (as remainingDim), or one dim split by numbers: [N, D].view(N, -1, 2)
// is [N, D/2, 2], D taken as dividing evenly. Several dims left ([B, T, E].view(-1, 2)) give undefined.
function inferredSize(source: string[], given: string[]): string | undefined {
    const exact = remainingDim(source, given);
    if (exact !== undefined) {
        return exact;
    }
    const left = source.flatMap(dimFactors);
    const divisors: string[] = [];
    for (const factor of given.flatMap(dimFactors)) {
        const index = left.findIndex((other) => sameDim(other, factor));
        if (index >= 0) {
            left.splice(index, 1);
        } else if (/^\d+$/.test(factor)) {
            divisors.push(factor);
        } else {
            return undefined;
        }
    }
    if (left.length !== 1 || divisors.length === 0) {
        return undefined;
    }
    return splitDim(left[0], divisors.join('*'));
}

// A dim cut into `count` equal parts: Dh in 2 is Dh/2, 8 in 2 is 4. Undefined when the parts
// can't be equal (8 in 3) or the size isn't exact (`_`, ≤T).
function splitDim(dim: string, count: string): string | undefined {
    if (hasUnknownDim(dim) || hasUnknownDim(count) || dim.startsWith('≤')) {
        return undefined;
    }
    if (/^\d+$/.test(dim) && /^\d+(\*\d+)*$/.test(count)) {
        const divisor = count.split('*').reduce((total, factor) => total * Number(factor), 1);
        return divisor > 0 && Number(dim) % divisor === 0 ? String(Number(dim) / divisor) : undefined;
    }
    return divideDim(dim, [count]);
}

// Two shapes lined up from the right: a 1 or a missing dim takes the other's size.
function broadcastShapes(shapes: Shape[]): Shape | undefined {
    const rank = Math.max(...shapes.map((shape) => shape.dims.length));
    const dims: string[] = [];
    for (let i = 0; i < rank; i++) {
        let dim: string | undefined;
        for (const shape of shapes) {
            const index = shape.dims.length - rank + i;
            if (index < 0) {
                continue;
            }
            const other = shape.dims[index];
            if (dim === undefined || dim === '1') {
                dim = other;
            } else if (other !== '1' && sameDim(dim, other)) {
                // Dh//2 against Dh/2: the size that divides evenly, so it can cancel later.
                if (dim.includes('//') && !other.includes('//')) {
                    dim = other;
                }
            } else if (other !== '1') {
                // `_` against a size: `_` must be 1 or that size, so the result is that size.
                if (hasUnknownDim(dim) || hasUnknownDim(other)) {
                    dim = hasUnknownDim(dim) ? other : dim;
                    continue;
                }
                // At most B against B: at most B.
                const bound = atMostBound(dim) ?? atMostBound(other);
                const exact = atMostBound(dim) !== undefined ? other : dim;
                if (bound === undefined || !sameDim(bound, exact)) {
                    return undefined;
                }
                dim = atMost(bound);
            }
        }
        dims.push(dim!);
    }
    return { dims, sep: shapes.find((shape) => shape.sep)?.sep };
}

function matmulShapes(left: Shape, right: Shape): Shape | undefined {
    const sep = left.sep ?? right.sep;
    const l = left.dims;
    const r = right.dims;
    if (l.length === 0 || r.length === 0) {
        return undefined;
    }
    if (l.length === 1 && r.length === 1) {
        return { dims: [], sep };
    }
    if (l.length === 1) {
        return { dims: [...r.slice(0, -2), r[r.length - 1]], sep };
    }
    if (r.length === 1) {
        return { dims: l.slice(0, -1), sep };
    }
    const batch = broadcastShapes([
        { dims: l.slice(0, -2), sep },
        { dims: r.slice(0, -2), sep },
    ]);
    if (!batch) {
        return undefined;
    }
    return { dims: [...batch.dims, l[l.length - 2], r[r.length - 1]], sep };
}

function normalizeAxis(axis: number, rank: number): number | undefined {
    const normalized = axis < 0 ? axis + rank : axis;
    return normalized >= 0 && normalized < rank ? normalized : undefined;
}

// The callbacks the inference needs from the evaluator.
export interface ShapeInferenceContext {
    getType(node: ExpressionNode): Type;

    // The bound forward a module instance's call runs, if its class defines its own.
    getTorchModuleForward?(node: ExpressionNode, classType: ClassType): Type | undefined;

    // An instance of int, for the sizes in a numpy array's `a.shape`.
    getIntType?(): Type | undefined;

    // What `left > right` gives, for numpy's `==` (see numpyResultType).
    getOrderedComparisonType?(left: ExpressionNode, right: ExpressionNode): Type | undefined;
}

interface Args {
    positional: ExpressionNode[];
    keywords: Map<string, ExpressionNode>;

    // Positional ones written with a star (`randn(*x.shape)`), when getArgs is asked to take them.
    unpacked?: Set<ExpressionNode> | undefined;

    // The axis to join along when the function's name says it: np.vstack, np.hstack.
    joinAxis?: number;
}

function getArgs(args: ArgumentNode[], skip = 0, takeUnpacked = false): Args | undefined {
    const result: Args = { positional: [], keywords: new Map() };
    for (const arg of args) {
        if (takeUnpacked && arg.d.argCategory === ArgCategory.UnpackedList) {
            (result.unpacked ??= new Set()).add(arg.d.valueExpr);
            result.positional.push(arg.d.valueExpr);
            continue;
        }
        if (arg.d.argCategory !== ArgCategory.Simple) {
            return undefined;
        }
        if (arg.d.name) {
            result.keywords.set(arg.d.name.d.value, arg.d.valueExpr);
        } else {
            result.positional.push(arg.d.valueExpr);
        }
    }
    result.positional = result.positional.slice(skip);
    return result;
}

function getArg(args: Args, index: number, ...names: string[]): ExpressionNode | undefined {
    if (index >= 0 && index < args.positional.length) {
        return args.positional[index];
    }
    for (const name of names) {
        const arg = args.keywords.get(name);
        if (arg) {
            return arg;
        }
    }
    return undefined;
}

function literalOf(type: Type, className: string): number | boolean | string | undefined {
    if (isClassInstance(type) && ClassType.isBuiltIn(type, className) && type.priv.literalValue !== undefined) {
        const value = type.priv.literalValue;
        return typeof value === 'bigint' ? Number(value) : (value as number | boolean | string);
    }
    return undefined;
}

// A size argument: its expression, or the dim itself when it comes from a whole shape
// (`x.shape` of [B, T] gives 'B' and 'T').
type SizeItem = ExpressionNode | string;

// A torch.Size that remembers its tensor's dims (`s = x.shape` is Size[B, T]). It's no tensor:
// shapeOf doesn't read them.
function isTorchSize(type: ClassType): boolean {
    return type.shared.name === 'Size' && type.shared.fullName.startsWith('torch.');
}

class ShapeInference {
    constructor(readonly context: ShapeInferenceContext) {}

    shapeOf(node: ExpressionNode): Shape | undefined {
        return this.shapeOfType(this.context.getType(node));
    }

    shapeOfType(type: Type): Shape | undefined {
        if (isClassInstance(type) && type.priv.tensorShape !== undefined && !isTorchSize(type)) {
            return parseShape(type.priv.tensorShape);
        }
        return undefined;
    }

    // A tensor's dtype (undefined: a float, or not known).
    dtypeOf(node: ExpressionNode): string | undefined {
        const type = this.context.getType(node);
        return isClassInstance(type) ? type.priv.tensorDtype : undefined;
    }

    // An operand's dtype for promotion: a tensor's ('float' when it has none, which is then
    // read as not known: undefined), or a Python number's kind ('pybool', 'pyint', 'pyfloat').
    operandDtype(node: ExpressionNode): string | undefined {
        const type = this.context.getType(node);
        if (!isClassInstance(type)) {
            return undefined;
        }
        if (ClassType.isTorchTensor(type)) {
            return type.priv.tensorDtype;
        }
        if (ClassType.isBuiltIn(type, 'bool')) {
            return 'pybool';
        }
        if (ClassType.isBuiltIn(type, 'int')) {
            return 'pyint';
        }
        if (ClassType.isBuiltIn(type, 'float')) {
            return 'pyfloat';
        }
        return undefined;
    }

    // torch.bool, torch.long, ...: the dtype it names (undefined for a float), or null when the
    // expression isn't one.
    torchDtype(node: ExpressionNode): string | undefined | null {
        if (node.nodeType !== ParseNodeType.MemberAccess) {
            return null;
        }
        const member = node.d.member.d.value;
        if (!(member in torchDtypeNames)) {
            return null;
        }
        const type = this.context.getType(node);
        if (!isClassInstance(type) || type.shared.name !== 'dtype') {
            return null;
        }
        return torchDtypeNames[member];
    }

    torchDtypeOrUnknown(node: ExpressionNode): string | undefined {
        return this.torchDtype(node) ?? undefined;
    }

    // The same from the data as written: a list display's items (its own type may be list[Any],
    // from torch.tensor's `data: Any`).
    dataNodeDtype(node: ExpressionNode, depth = 0): string | undefined {
        if ((node.nodeType === ParseNodeType.List || node.nodeType === ParseNodeType.Tuple) && depth <= 8) {
            const items = node.d.items;
            if (items.length === 0 || items.some((item) => item.nodeType === ParseNodeType.Unpack)) {
                return undefined;
            }
            if (items.length === 1 && items[0].nodeType === ParseNodeType.Comprehension) {
                const element = items[0].d.expr;
                return isExpressionNode(element) ? this.dataNodeDtype(element, depth + 1) : undefined;
            }
            const kinds = items.map((item) => this.dataNodeDtype(item, depth + 1));
            return kinds.every((kind) => kind === kinds[0]) ? kinds[0] : undefined;
        }
        return this.dataDtype(this.context.getType(node));
    }

    // What torch.tensor(data) makes of Python data: bools, ints (long) or floats.
    dataDtype(type: Type, depth = 0): string | undefined {
        if (depth > 8 || !isClassInstance(type)) {
            return undefined;
        }
        if (ClassType.isTorchTensor(type)) {
            return type.priv.tensorDtype;
        }
        if (ClassType.isBuiltIn(type, 'bool')) {
            return 'bool';
        }
        if (ClassType.isBuiltIn(type, 'int')) {
            return 'long';
        }
        if (isTupleClass(type) && type.priv.tupleTypeArgs) {
            const kinds = type.priv.tupleTypeArgs.map((arg) => this.dataDtype(arg.type, depth + 1));
            return kinds.length > 0 && kinds.every((kind) => kind === kinds[0]) ? kinds[0] : undefined;
        }
        if (ClassType.isBuiltIn(type, ['list', 'Sequence', 'tuple']) && type.priv.typeArgs?.length === 1) {
            return this.dataDtype(type.priv.typeArgs[0], depth + 1);
        }
        return undefined;
    }

    // torch.cat / torch.stack: the dtype all the joined tensors share (a list's, a tuple's, or
    // a comprehension's element's).
    joinedDtype(tensors: ExpressionNode | undefined): string | undefined {
        if (!tensors) {
            return undefined;
        }
        if (tensors.nodeType === ParseNodeType.List || tensors.nodeType === ParseNodeType.Tuple) {
            const items = tensors.d.items;
            if (items.length === 1 && items[0].nodeType === ParseNodeType.Comprehension) {
                const element = items[0].d.expr;
                return isExpressionNode(element) ? this.dtypeOf(element) : undefined;
            }
            if (items.length === 0 || items.some((item) => item.nodeType === ParseNodeType.Unpack)) {
                return undefined;
            }
            const dtypes = items.map((item) => this.dtypeOf(item));
            return dtypes.every((dtype) => dtype === dtypes[0]) ? dtypes[0] : undefined;
        }
        if (tensors.nodeType === ParseNodeType.Comprehension) {
            return isExpressionNode(tensors.d.expr) ? this.dtypeOf(tensors.d.expr) : undefined;
        }
        return undefined;
    }

    isTensor(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return isClassInstance(type) && ClassType.isShapedArray(type);
    }

    // A bool tensor or numpy array: a mask.
    isBoolArray(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        if (!isClassInstance(type) || !ClassType.isShapedArray(type)) {
            return false;
        }
        return ClassType.isNumpyArray(type) ? ClassType.numpyDtypeName(type) === 'bool' : type.priv.tensorDtype === 'bool';
    }

    isNumpyArray(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return isClassInstance(type) && ClassType.isNumpyArray(type);
    }

    // A numpy array's dtype as torch names it (int64 -> long, float64 -> double; float32 is the
    // default float, so none).
    numpyArrayDtype(node: ExpressionNode): string | undefined {
        const type = this.context.getType(node);
        const name = isClassInstance(type) && ClassType.isNumpyArray(type) ? ClassType.numpyDtypeName(type) : undefined;
        return name !== undefined ? numpyToTorchDtype[name] : undefined;
    }

    // The same by numpy's name.
    numpyDtype(node: ExpressionNode): string | undefined {
        const type = this.context.getType(node);
        return isClassInstance(type) && ClassType.isNumpyArray(type) ? ClassType.numpyDtypeName(type) : undefined;
    }

    isNumber(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return (
            isClassInstance(type) &&
            (['int', 'float', 'bool', 'complex'].some((name) => ClassType.isBuiltIn(type, name)) ||
                isNumpyScalar(type, 'generic'))
        );
    }

    // An int index: a Python int or a numpy one (what np.argmax(x) gives).
    isInt(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return isClassInstance(type) && (ClassType.isBuiltIn(type, 'int') || isNumpyScalar(type, 'integer'));
    }

    // The axis torch.cat, torch.stack and numpy's join along: NaN when it's given but not known.
    joinAxis(args: Args): number {
        const axis = getArg(args, 1, 'dim', 'axis');
        return args.joinAxis ?? this.intOf(axis) ?? (axis ? NaN : 0);
    }

    intOf(node: SizeItem | undefined): number | undefined {
        if (!node || typeof node === 'string') {
            return undefined;
        }
        const value = literalOf(this.context.getType(node), 'int');
        return typeof value === 'number' ? value : undefined;
    }

    isNone(node: ExpressionNode | undefined): boolean {
        return node?.nodeType === ParseNodeType.Constant && node.d.constType === KeywordType.None;
    }

    // One int, or a tuple or list of them: dim=-1, dim=(1, 2).
    intsOf(node: ExpressionNode | undefined): number[] | undefined {
        if (!node) {
            return undefined;
        }
        if (node.nodeType === ParseNodeType.Tuple || node.nodeType === ParseNodeType.List) {
            const items = node.nodeType === ParseNodeType.Tuple ? node.d.items : node.d.items;
            const values = items.map((item) => this.intOf(item));
            return values.every((value) => value !== undefined) ? (values as number[]) : undefined;
        }
        const value = this.intOf(node);
        return value === undefined ? undefined : [value];
    }

    boolOf(node: ExpressionNode | undefined, defaultValue: boolean): boolean | undefined {
        if (!node) {
            return defaultValue;
        }
        const value = literalOf(this.context.getType(node), 'bool');
        return typeof value === 'boolean' ? value : undefined;
    }

    strOf(node: ExpressionNode | undefined): string | undefined {
        if (!node) {
            return undefined;
        }
        const value = literalOf(this.context.getType(node), 'str');
        return typeof value === 'string' ? value : undefined;
    }

    // A size argument as a dim: a number as written, or the expression's text, even when its
    // value is known (expand(C, -1) with C = 3 gives C: the name says more than 3).
    sizeText(node: SizeItem): string | undefined {
        if (typeof node === 'string') {
            return node;
        }
        // `*sizes` in a display, of sizes that aren't known.
        if (node.nodeType === ParseNodeType.Unpack) {
            return undefined;
        }
        const isNumberLiteral =
            node.nodeType === ParseNodeType.Number ||
            (node.nodeType === ParseNodeType.UnaryOperation && node.d.expr.nodeType === ParseNodeType.Number);
        const value = this.intOf(node);
        if (isNumberLiteral && value !== undefined) {
            return String(value);
        }
        const type = this.context.getType(node);
        // An int, or a 0-d tensor (an element of a tensor of indices: `for i in ix`).
        const isZeroDimTensor = isClassInstance(type) && ClassType.isShapedArray(type) && type.priv.tensorShape === '';
        if (!isClassInstance(type) || (!ClassType.isBuiltIn(type, 'int') && !isZeroDimTensor)) {
            return undefined;
        }
        // len(W), W.shape[0], W.size(0) read a dim of a shaped tensor: that dim (V), also inside
        // arithmetic (len(d) - 4 is N-4).
        const whole = this.dimReadBy(node);
        if (whole !== undefined) {
            return whole;
        }
        const reads: { text: string; dim: string }[] = [];
        const visit = (child: ParseNode) => {
            const dim = isExpressionNode(child) ? this.dimReadBy(child) : undefined;
            if (dim !== undefined) {
                const simple = /^[A-Za-z0-9_.≤]*$/.test(dim);
                reads.push({ text: printExpression(child as ExpressionNode).replace(/\s+/g, ''), dim: simple ? dim : `(${dim})` });
                return;
            }
            getChildNodes(child).forEach((grandchild) => grandchild && visit(grandchild));
        };
        visit(node);
        return dimExpressionText(node, reads);
    }

    // The dim of a shaped tensor that len(x), x.shape[i] or x.size(i) reads.
    dimReadBy(node: ExpressionNode): string | undefined {
        let tensor: ExpressionNode | undefined;
        let index: number | undefined;
        if (node.nodeType === ParseNodeType.Call && node.d.args.length === 1 && !node.d.args[0].d.name) {
            const callee = node.d.leftExpr;
            if (callee.nodeType === ParseNodeType.Name && callee.d.value === 'len') {
                tensor = node.d.args[0].d.valueExpr;
                index = 0;
            } else if (callee.nodeType === ParseNodeType.MemberAccess && callee.d.member.d.value === 'size') {
                tensor = callee.d.leftExpr;
                index = this.intOf(node.d.args[0].d.valueExpr);
            }
        } else if (
            node.nodeType === ParseNodeType.Index &&
            node.d.items.length === 1 &&
            !node.d.items[0].d.name &&
            node.d.leftExpr.nodeType === ParseNodeType.MemberAccess &&
            node.d.leftExpr.d.member.d.value === 'shape'
        ) {
            tensor = node.d.leftExpr.d.leftExpr;
            index = this.intOf(node.d.items[0].d.valueExpr);
        } else if (
            // s[0] of `s = x.shape`.
            node.nodeType === ParseNodeType.Index &&
            node.d.items.length === 1 &&
            !node.d.items[0].d.name &&
            node.d.leftExpr.nodeType === ParseNodeType.Name
        ) {
            const dims = this.sizesOf(node.d.leftExpr);
            const at = this.intOf(node.d.items[0].d.valueExpr);
            const dim = dims && at !== undefined ? dims[at < 0 ? dims.length + at : at] : undefined;
            return typeof dim === 'string' ? dim : undefined;
        }
        if (!tensor || index === undefined) {
            return undefined;
        }
        const tensorType = this.context.getType(tensor);
        if (!isClassInstance(tensorType) || !ClassType.isShapedArray(tensorType)) {
            return undefined;
        }
        const dims = this.shapeOf(tensor)?.dims;
        if (!dims) {
            return undefined;
        }
        const position = index < 0 ? dims.length + index : index;
        return position >= 0 && position < dims.length ? dims[position] : undefined;
    }

    // Several sizes in one value: a tuple or list display (`(B, *x.shape[1:])`), a shaped tensor's
    // `x.shape` or `x.size()`, a slice of one (`x.shape[:-1]`), or two added (`x.shape[:-1] + (V,)`).
    // `isBeingWorkedOut`: the node's own type is what's asked for, so it can't be read.
    sizesOf(node: ExpressionNode, isBeingWorkedOut = false): SizeItem[] | undefined {
        if (isSizeDisplay(node)) {
            return node.d.items.flatMap((item): SizeItem[] =>
                item.nodeType === ParseNodeType.Unpack ? this.sizesOf(item.d.expr) ?? [item] : [item]
            );
        }
        if (node.nodeType === ParseNodeType.BinaryOperation && node.d.operator === OperatorType.Add) {
            const left = this.sizesOf(node.d.leftExpr);
            const right = left && this.sizesOf(node.d.rightExpr);
            return left && right ? [...left, ...right] : undefined;
        }
        if (node.nodeType === ParseNodeType.Index) {
            const slice = node.d.items.length === 1 ? node.d.items[0].d.valueExpr : undefined;
            if (slice?.nodeType !== ParseNodeType.Slice || slice.d.stepValue) {
                return undefined;
            }
            const sizes = this.sizesOf(node.d.leftExpr);
            const start = this.intOf(slice.d.startValue);
            const end = this.intOf(slice.d.endValue);
            if (
                !sizes ||
                (slice.d.startValue && start === undefined) ||
                (slice.d.endValue && end === undefined) ||
                // How many dims a `...` or an unknown `*sizes` stands for isn't known.
                sizes.some((size) => (typeof size === 'string' ? size.includes('...') : size.nodeType === ParseNodeType.Unpack))
            ) {
                return undefined;
            }
            return sizes.slice(start, end);
        }
        let tensor: ExpressionNode | undefined;
        if (node.nodeType === ParseNodeType.MemberAccess && node.d.member.d.value === 'shape') {
            tensor = node.d.leftExpr;
        } else if (
            node.nodeType === ParseNodeType.Call &&
            node.d.args.length === 0 &&
            node.d.leftExpr.nodeType === ParseNodeType.MemberAccess &&
            node.d.leftExpr.d.member.d.value === 'size'
        ) {
            tensor = node.d.leftExpr.d.leftExpr;
        }
        if (tensor && this.isTensor(tensor)) {
            return this.shapeOf(tensor)?.dims;
        }
        // A variable or a call with a Size that remembers its dims: `s = x.shape`, `sizes(x)`.
        if (isBeingWorkedOut) {
            return undefined;
        }
        const type = this.context.getType(node);
        return isClassInstance(type) && isTorchSize(type) && type.priv.tensorShape !== undefined
            ? parseShape(type.priv.tensorShape)?.dims
            : undefined;
    }

    // Size arguments given one by one or as one value: view(B, T, -1), view((B, T, -1)),
    // view(x.shape), view(*x.shape[:2], -1).
    sizeArgs(args: Args): SizeItem[] {
        if (args.positional.length === 1 && !args.unpacked) {
            return this.sizesOf(args.positional[0]) ?? args.positional;
        }
        if (args.positional.length === 0) {
            const size = args.keywords.get('size') ?? args.keywords.get('shape');
            return (size && this.sizesOf(size)) ?? [];
        }
        // A star on sizes that aren't known leaves its tuple, which is no size: no shape.
        return args.positional.flatMap((arg): SizeItem[] =>
            args.unpacked?.has(arg) ? this.sizesOf(arg) ?? [arg] : [arg]
        );
    }

    // Dims from size arguments: all must be sizes (ints), or there's no shape.
    sizeDims(sizes: SizeItem[]): Shape | undefined {
        const dims = sizes.map((size) => this.sizeText(size));
        return dims.every((dim) => dim !== undefined) ? { dims: dims as string[], sep: undefined } : undefined;
    }

    reduce(shape: Shape, dimArg: ExpressionNode | undefined, keepdim: boolean | undefined): Shape | undefined {
        if (keepdim === undefined) {
            return undefined;
        }
        if (!dimArg || this.isNone(dimArg)) {
            return { dims: keepdim ? shape.dims.map(() => '1') : [], sep: shape.sep };
        }
        const axes = this.intsOf(dimArg)?.map((axis) => normalizeAxis(axis, shape.dims.length));
        if (!axes || axes.some((axis) => axis === undefined)) {
            return undefined;
        }
        const dims = keepdim
            ? shape.dims.map((dim, index) => (axes.includes(index) ? '1' : dim))
            : shape.dims.filter((_, index) => !axes.includes(index));
        return { dims, sep: shape.sep };
    }

    // A method of a tensor with this shape, or a torch function whose first argument it is.
    method(shape: Shape, name: string, args: Args): Shape | undefined {
        const rank = shape.dims.length;

        if (keepShapeMethods.has(name) || keepShapeFunctions.has(name)) {
            // numpy's argsort(axis=None) sorts the flattened array.
            const axis = name === 'argsort' ? args.keywords.get('axis') ?? args.positional[0] : undefined;
            if (axis && this.isNone(axis)) {
                return undefined;
            }
            return shape;
        }

        if (broadcastMethods.has(name)) {
            return this.broadcastWith(shape, getArg(args, 0, 'other', 'exponent'));
        }

        if (reduceMethods.has(name)) {
            const keepdim = this.boolOf(
                name === 'std' || name === 'var'
                    ? args.keywords.get('keepdim') ?? args.keywords.get('keepdims')
                    : getArg(args, 1, 'keepdim', 'keepdims'),
                false
            );
            return this.reduce(shape, getArg(args, 0, 'dim', 'axis'), keepdim);
        }

        switch (name) {
            // Data-dependent sizes: how many entries are kept isn't known.
            case 'masked_select':
                return { dims: [unknownDim], sep: shape.sep };
            case 'nonzero':
            case 'argwhere': {
                if (name === 'nonzero' && this.boolOf(args.keywords.get('as_tuple'), false) !== false) {
                    return undefined;
                }
                return { dims: [unknownDim, String(rank)], sep: shape.sep ?? ', ' };
            }
            case 'unique': {
                if (getArg(args, 3, 'dim') !== undefined || args.keywords.has('return_inverse') || args.keywords.has('return_counts')) {
                    return undefined;
                }
                return { dims: [unknownDim], sep: shape.sep };
            }

            // x.norm(p, dim, keepdim), torch.linalg.vector_norm(x, ord, dim, keepdim): a reduction
            // whose dim comes second.
            case 'norm':
            case 'vector_norm': {
                const keepdim = this.boolOf(getArg(args, 2, 'keepdim'), false);
                return this.reduce(shape, getArg(args, 1, 'dim'), keepdim);
            }

            case 'unsqueeze': {
                const axis = this.intOf(getArg(args, 0, 'dim'));
                const index = axis === undefined ? undefined : normalizeAxis(axis, rank + 1);
                if (index === undefined) {
                    return undefined;
                }
                return { dims: [...shape.dims.slice(0, index), '1', ...shape.dims.slice(index)], sep: shape.sep };
            }

            case 'squeeze': {
                const dimArg = getArg(args, 0, 'dim');
                if (!dimArg) {
                    return { dims: shape.dims.filter((dim) => dim !== '1'), sep: shape.sep };
                }
                const axes = this.intsOf(dimArg)?.map((axis) => normalizeAxis(axis, rank));
                if (!axes || axes.some((axis) => axis === undefined)) {
                    return undefined;
                }
                // A size that may not be 1 can't be told apart: give up.
                if (axes.some((axis) => shape.dims[axis!] !== '1' && !/^\d+$/.test(shape.dims[axis!]))) {
                    return undefined;
                }
                return {
                    dims: shape.dims.filter((dim, index) => !(axes.includes(index) && dim === '1')),
                    sep: shape.sep,
                };
            }

            case 'expand': {
                const sizes = this.sizeArgs(args);
                if (sizes.length < rank) {
                    return undefined;
                }
                const dims: string[] = [];
                for (let i = 0; i < sizes.length; i++) {
                    const existing = i - (sizes.length - rank);
                    if (this.intOf(sizes[i]) === -1) {
                        if (existing < 0) {
                            return undefined;
                        }
                        dims.push(shape.dims[existing]);
                    } else {
                        const text = this.sizeText(sizes[i]);
                        if (text === undefined) {
                            return undefined;
                        }
                        dims.push(text);
                    }
                }
                return { dims, sep: shape.sep };
            }

            case 'multinomial': {
                // [..., V] -> [..., num_samples]
                const samples = getArg(args, 0, 'num_samples');
                const size = samples ? this.sizeText(samples) : undefined;
                return rank >= 1 && size ? { dims: [...shape.dims.slice(0, -1), size], sep: shape.sep } : undefined;
            }

            case 'view':
            case 'reshape': {
                const sizes = this.sizeArgs(args);
                if (sizes.length === 1 && this.intOf(sizes[0]) === -1) {
                    return { dims: [multiplyDims(shape.dims)], sep: shape.sep };
                }
                const texts = sizes.map((size) => (this.intOf(size) === -1 ? undefined : this.sizeText(size)));
                const inferred = texts.filter((text) => text === undefined).length;
                if (inferred > 1 || texts.some((text, i) => text === undefined && this.intOf(sizes[i]) !== -1)) {
                    return undefined;
                }
                if (inferred === 1) {
                    // One -1: what the other sizes leave of the source's dims
                    // ([B, T, V].reshape(B * T, -1) is [B*T, V]).
                    // A -1 that can't be worked out is `_` (x.view(-1, 2) of [B, T, E] is [_, 2]).
                    const rest = inferredSize(shape.dims, texts.filter((text): text is string => !!text)) ?? unknownDim;
                    return { dims: texts.map((text) => text ?? rest), sep: shape.sep };
                }
                return { dims: texts as string[], sep: shape.sep };
            }

            case 'unflatten': {
                // [B, T, Dh].unflatten(-1, (-1, 2)) is [B, T, Dh/2, 2]: one dim split into the sizes given.
                const axis = normalizeAxis(this.intOf(getArg(args, 0, 'dim')) ?? NaN, rank);
                const sizesArg = getArg(args, 1, 'sizes');
                const sizes = sizesArg && this.sizesOf(sizesArg);
                if (axis === undefined || !sizes || sizes.length === 0) {
                    return undefined;
                }
                const texts = sizes.map((size) => (this.intOf(size) === -1 ? undefined : this.sizeText(size)));
                const inferred = texts.filter((text) => text === undefined).length;
                if (inferred > 1 || texts.some((text, i) => text === undefined && this.intOf(sizes[i]) !== -1)) {
                    return undefined;
                }
                const given = texts.filter((text): text is string => !!text);
                const rest = inferred === 1 ? inferredSize([shape.dims[axis]], given) ?? unknownDim : undefined;
                return {
                    dims: [...shape.dims.slice(0, axis), ...texts.map((text) => text ?? rest!), ...shape.dims.slice(axis + 1)],
                    sep: shape.sep,
                };
            }

            case 'flatten': {
                const start = normalizeAxis(this.intOf(getArg(args, 0, 'start_dim')) ?? 0, rank);
                const end = normalizeAxis(this.intOf(getArg(args, 1, 'end_dim')) ?? -1, rank);
                if (rank === 0) {
                    return { dims: ['1'], sep: shape.sep };
                }
                if (start === undefined || end === undefined || start > end) {
                    return undefined;
                }
                return {
                    dims: [
                        ...shape.dims.slice(0, start),
                        multiplyDims(shape.dims.slice(start, end + 1)),
                        ...shape.dims.slice(end + 1),
                    ],
                    sep: shape.sep,
                };
            }

            case 'diagonal': {
                // The two dims go, the diagonal's length comes last: [L, B, H, T, T].diagonal(-1, -2, -1)
                // is [L, B, H, T-1]. Two differently named dims give `_` (the smaller one isn't known).
                const offsetArg = getArg(args, 0, 'offset');
                const offset = offsetArg ? this.intOf(offsetArg) : 0;
                const dim1Arg = getArg(args, 1, 'dim1');
                const dim2Arg = getArg(args, 2, 'dim2');
                const a = normalizeAxis(dim1Arg ? this.intOf(dim1Arg) ?? NaN : 0, rank);
                const b = normalizeAxis(dim2Arg ? this.intOf(dim2Arg) ?? NaN : 1, rank);
                if (offset === undefined || a === undefined || b === undefined || a === b) {
                    return undefined;
                }
                const [d1, d2] = [shape.dims[a], shape.dims[b]];
                let length: string;
                if (sameDim(d1, d2)) {
                    length = subtractDim(d1, String(Math.abs(offset)));
                } else if (/^\d+$/.test(d1) && /^\d+$/.test(d2)) {
                    const [n1, n2] = [Number(d1), Number(d2)];
                    length = String(Math.max(0, offset >= 0 ? Math.min(n1, n2 - offset) : Math.min(n1 + offset, n2)));
                } else {
                    length = unknownDim;
                }
                return { dims: [...shape.dims.filter((_, index) => index !== a && index !== b), length], sep: shape.sep };
            }

            case 'transpose':
            case 'swapaxes':
            case 'swapdims': {
                const a = normalizeAxis(this.intOf(getArg(args, 0, 'dim0', 'axis0')) ?? NaN, rank);
                const b = normalizeAxis(this.intOf(getArg(args, 1, 'dim1', 'axis1')) ?? NaN, rank);
                if (a === undefined || b === undefined) {
                    return undefined;
                }
                const dims = [...shape.dims];
                [dims[a], dims[b]] = [dims[b], dims[a]];
                return { dims, sep: shape.sep };
            }

            case 't': {
                return rank < 2
                    ? shape
                    : rank === 2
                    ? { dims: [shape.dims[1], shape.dims[0]], sep: shape.sep }
                    : undefined;
            }

            case 'permute': {
                const order = this.sizeArgs(args).map((arg) => this.intOf(arg));
                const axes = order.map((axis) => (axis === undefined ? undefined : normalizeAxis(axis, rank)));
                if (axes.length !== rank || axes.some((axis) => axis === undefined)) {
                    return undefined;
                }
                return { dims: axes.map((axis) => shape.dims[axis!]), sep: shape.sep };
            }

            case 'expand_as':
            case 'view_as':
            case 'reshape_as': {
                const other = getArg(args, 0, 'other');
                return other ? this.shapeOf(other) : undefined;
            }

            case 'gather': {
                const index = getArg(args, 1, 'index');
                return index ? this.shapeOf(index) : undefined;
            }

            case 'outer':
            case 'ger': {
                // [N] outer [M] is [N, M].
                const other = getArg(args, 0, 'vec2');
                const otherShape = other ? this.shapeOf(other) : undefined;
                if (rank !== 1 || otherShape?.dims.length !== 1) {
                    return undefined;
                }
                return { dims: [shape.dims[0], otherShape.dims[0]], sep: shape.sep ?? otherShape.sep };
            }

            case 'matmul': {
                const other = getArg(args, 0, 'other');
                const otherShape = other ? this.shapeOf(other) : undefined;
                return otherShape ? matmulShapes(shape, otherShape) : undefined;
            }

            case 'new_tensor': {
                const data = getArg(args, 0, 'data');
                return data ? this.literalDataShape(data, shape.sep) : undefined;
            }

            case 'new_empty':
            case 'new_zeros':
            case 'new_ones':
            case 'new_full': {
                // x.new_empty(C, n * T, E), x.new_zeros((B, T)), x.new_full((B, T), 0.0): the sizes given.
                const size = name === 'new_full' ? getArg(args, 0, 'size') : undefined;
                const sizes = name === 'new_full' ? ((size && this.sizesOf(size)) ?? []) : this.sizeArgs(args);
                return sizes.length > 0 ? this.sizeDims(sizes) : undefined;
            }
        }

        return undefined;
    }

    broadcastWith(shape: Shape, other: ExpressionNode | undefined): Shape | undefined {
        if (!other) {
            return undefined;
        }
        const otherType = this.context.getType(other);
        if (this.isNumber(other) || (isClassInstance(otherType) && ClassType.isBuiltIn(otherType, 'str'))) {
            // A string too: names == 'left'.
            return shape;
        }
        const otherShape = this.shapeOf(other);
        return otherShape ? broadcastShapes([shape, otherShape]) : undefined;
    }

    // The shape of a list display of numbers: torch.tensor([1.0, 2.0]) is [2].
    literalDataShape(node: ExpressionNode, sep: string | undefined): Shape | undefined {
        if (node.nodeType !== ParseNodeType.List && node.nodeType !== ParseNodeType.Tuple) {
            return this.isNumber(node) ? { dims: [], sep } : undefined;
        }
        const items = node.d.items;
        if (items.length === 0) {
            return { dims: ['0'], sep };
        }
        const inner = items.map((item) => this.literalDataShape(item, sep));
        const first = inner[0];
        if (!first || inner.some((shape) => !shape || shape.dims.join(',') !== first.dims.join(','))) {
            return undefined;
        }
        return { dims: [String(items.length), ...first.dims], sep: sep ?? (first.dims.length > 0 ? ' ' : undefined) };
    }

    // What np.array(data) makes of its data: an array's own shape, a display of numbers, strings or
    // arrays (`np.array([a, b])`), or a list, whose length isn't known (`_`).
    dataShape(node: ExpressionNode): Shape | undefined {
        if (node.nodeType === ParseNodeType.List || node.nodeType === ParseNodeType.Tuple) {
            const items = node.d.items;
            const only = items.length === 1 ? items[0] : undefined;
            if (only?.nodeType === ParseNodeType.Comprehension) {
                return this.comprehensionShape(only);
            }
            if (items.length === 0) {
                return { dims: ['0'], sep: undefined };
            }
            const inner = items.map((item) => this.dataShape(item));
            const first = inner[0];
            return first && inner.every((shape) => shape && sameShape(shape, first))
                ? { dims: [String(items.length), ...first.dims], sep: first.sep }
                : undefined;
        }
        return this.dataTypeShape(this.context.getType(node));
    }

    comprehensionShape(node: ComprehensionNode): Shape | undefined {
        const element = isExpressionNode(node.d.expr) ? this.dataShape(node.d.expr) : undefined;
        const clauses = node.d.forIfNodes;
        const count =
            clauses.length === 1 && clauses[0].nodeType === ParseNodeType.ComprehensionFor
                ? this.iterationCount(clauses[0].d.iterableExpr)
                : undefined;
        return element && { dims: [count ?? unknownDim, ...element.dims], sep: element.sep };
    }

    dataTypeShape(type: Type, depth = 0): Shape | undefined {
        if (depth > 8 || !isClassInstance(type)) {
            return undefined;
        }
        if (ClassType.isShapedArray(type)) {
            return this.shapeOfType(type);
        }
        if (
            ['int', 'float', 'bool', 'complex', 'str'].some((name) => ClassType.isBuiltIn(type, name)) ||
            isNumpyScalar(type, 'generic')
        ) {
            return { dims: [], sep: undefined };
        }
        if (isTupleClass(type) && type.priv.tupleTypeArgs?.length && !type.priv.tupleTypeArgs.some((arg) => arg.isUnbounded)) {
            const inner = type.priv.tupleTypeArgs.map((arg) => this.dataTypeShape(arg.type, depth + 1));
            const first = inner[0];
            return first && inner.every((shape) => shape && sameShape(shape, first))
                ? { dims: [String(inner.length), ...first.dims], sep: first.sep }
                : undefined;
        }
        if (ClassType.isBuiltIn(type, 'list') && type.priv.typeArgs?.length === 1) {
            const element = this.dataTypeShape(type.priv.typeArgs[0], depth + 1);
            return element && { dims: [type.priv.torchModuleListLength ?? unknownDim, ...element.dims], sep: element.sep };
        }
        return undefined;
    }

    // How many dims the arrays being joined have.
    joinedRank(seq: ExpressionNode | undefined): number | undefined {
        const rank = seq && this.dataShape(seq)?.dims.length;
        if (rank !== undefined) {
            return rank - 1;
        }
        // Parts of different sizes: the first one's.
        const first = seq && isSizeDisplay(seq) ? seq.d.items[0] : undefined;
        return first && this.shapeOf(first)?.dims.length;
    }

    // torch.cat / torch.stack of a list or tuple display of tensors.
    joinShapes(name: string, args: Args): Shape | undefined {
        const seq = getArg(args, 0, 'tensors', 'arrays', 'tup');
        if (!seq) {
            return undefined;
        }
        if (seq.nodeType !== ParseNodeType.List && seq.nodeType !== ParseNodeType.Tuple) {
            return this.joinValue(name, seq, args);
        }
        // torch.stack([f(i) for i in ix]): one element shape, as many as ix has.
        const comprehension = seq.d.items.length === 1 ? seq.d.items[0] : undefined;
        if (comprehension?.nodeType === ParseNodeType.Comprehension) {
            return name === 'stack'
                ? this.stackComprehension(comprehension, args)
                : this.catComprehension(comprehension, args, seq);
        }
        const shapes = seq.d.items.map((item) => this.shapeOf(item));
        if (shapes.length === 0 || shapes.some((shape) => !shape)) {
            return undefined;
        }
        const first = shapes.find((shape) => shape!.sep) ?? shapes[0]!;
        const rank = shapes[0]!.dims.length;
        const axisValue = this.joinAxis(args);

        if (name === 'stack') {
            const axis = normalizeAxis(axisValue, rank + 1);
            if (axis === undefined || shapes.some((shape) => !sameShape(shape!, shapes[0]!))) {
                return undefined;
            }
            const dims = [...shapes[0]!.dims];
            dims.splice(axis, 0, String(shapes.length));
            return { dims, sep: first.sep };
        }

        const axis = normalizeAxis(axisValue, rank);
        if (axis === undefined || shapes.some((shape) => shape!.dims.length !== rank)) {
            return undefined;
        }
        const dims: string[] = [];
        for (let i = 0; i < rank; i++) {
            if (i === axis) {
                dims.push(addDims(shapes.map((shape) => shape!.dims[i])));
            } else if (shapes.every((shape) => sameDim(shape!.dims[i], shapes[0]!.dims[i]))) {
                dims.push(shapes[0]!.dims[i]);
            } else {
                return undefined;
            }
        }
        return { dims, sep: first.sep };
    }

    // torch.stack(parts) of a list of [B, T, E]: [_, B, T, E], as many as the list holds;
    // torch.cat(parts) is [_, T, E] (an unknown number of B). A tuple of known length counts.
    joinValue(name: string, seq: ExpressionNode, args: Args): Shape | undefined {
        const type = this.context.getType(seq);
        if (!isClassInstance(type)) {
            return undefined;
        }
        let shapes: (Shape | undefined)[];
        let count: string | undefined;
        if (isTupleClass(type) && type.priv.tupleTypeArgs && !type.priv.tupleTypeArgs.some((arg) => arg.isUnbounded)) {
            shapes = type.priv.tupleTypeArgs.map((arg) => this.shapeOfType(arg.type));
            count = String(shapes.length);
        } else {
            const element = isTupleClass(type) ? type.priv.tupleTypeArgs?.[0]?.type : type.priv.typeArgs?.[0];
            shapes = element ? [this.shapeOfType(element)] : [];
            // A list with a count from its comment (`# L * [[B, T, E]]`).
            count = type.priv.torchModuleListLength;
        }
        if (shapes.length === 0 || shapes.some((shape) => !shape)) {
            return undefined;
        }
        const first = shapes[0]!;
        if (shapes.some((shape) => !sameShape(shape!, first))) {
            return undefined;
        }
        const axisValue = this.joinAxis(args);
        if (name === 'stack') {
            const axis = normalizeAxis(axisValue, first.dims.length + 1);
            if (axis === undefined) {
                return undefined;
            }
            const dims = [...first.dims];
            dims.splice(axis, 0, count ?? unknownDim);
            return { dims, sep: first.sep };
        }
        const axis = normalizeAxis(axisValue, first.dims.length);
        if (axis === undefined) {
            return undefined;
        }
        const dims = [...first.dims];
        dims[axis] =
            count === undefined
                ? unknownDim
                : shapes.length > 1
                ? addDims(shapes.map((shape) => shape!.dims[axis]))
                : multiplyDims([count, first.dims[axis]]);
        return { dims, sep: first.sep };
    }

    // torch.cat([h(x) for h in heads], dim=-1): the elements' dim along the axis, times how many
    // there are (nh heads of [B, T, hs] give [B, T, nh*hs], which the legend may name: E).
    catComprehension(comprehension: ComprehensionNode, args: Args, node: ExpressionNode): Shape | undefined {
        const clauses = comprehension.d.forIfNodes;
        if (clauses.length !== 1 || clauses[0].nodeType !== ParseNodeType.ComprehensionFor) {
            return undefined;
        }
        // Over something whose length isn't known: `_` of them.
        const count = this.iterationCount(clauses[0].d.iterableExpr) ?? unknownDim;
        const element = comprehension.d.expr;
        if (!isExpressionNode(element)) {
            return undefined;
        }
        const shape = this.shapeOf(element);
        const axis = shape ? normalizeAxis(this.joinAxis(args), shape.dims.length) : undefined;
        if (!shape || axis === undefined) {
            return undefined;
        }
        const derived = derivedDims(node);
        const dims = [...shape.dims];
        dims[axis] = nameDerivedDim(multiplyDims([count, dims[axis]], derived), derived);
        return { dims, sep: shape.sep };
    }

    stackComprehension(comprehension: ComprehensionNode, args: Args): Shape | undefined {
        const clauses = comprehension.d.forIfNodes;
        if (clauses.length !== 1 || clauses[0].nodeType !== ParseNodeType.ComprehensionFor) {
            return undefined;
        }
        const count = this.iterationCount(clauses[0].d.iterableExpr) ?? unknownDim;
        const element = comprehension.d.expr;
        if (!isExpressionNode(element)) {
            return undefined;
        }
        const shape = this.shapeOf(element);
        if (!shape) {
            return undefined;
        }
        const axis = normalizeAxis(this.joinAxis(args), shape.dims.length + 1);
        if (axis === undefined) {
            return undefined;
        }
        const dims = [...shape.dims];
        dims.splice(axis, 0, count);
        return { dims, sep: shape.sep };
    }

    // How many items iterating this gives: a tensor's first dim, range(n)'s n, range(a, b)'s b-a, a
    // ModuleList's count.
    iterationCount(node: ExpressionNode): string | undefined {
        if (this.isTensor(node)) {
            return this.shapeOf(node)?.dims[0];
        }
        const type = this.context.getType(node);
        if (isClassInstance(type) && type.priv.torchModuleListLength !== undefined) {
            return type.priv.torchModuleListLength;
        }
        if (node.nodeType !== ParseNodeType.Call || printExpression(node.d.leftExpr) !== 'range') {
            return undefined;
        }
        const args = getArgs(node.d.args);
        if (!args || args.keywords.size > 0 || args.positional.length === 0 || args.positional.length > 2) {
            return undefined;
        }
        const sizes = args.positional.map((arg) => this.sizeText(arg));
        if (sizes.some((size) => size === undefined)) {
            return undefined;
        }
        return sizes.length === 1 ? sizes[0] : subtractDim(sizes[1]!, sizes[0]!);
    }

    // x[...]: an int drops a dim, a slice keeps it (with + and - worked out), None adds a
    // dim of 1, and ... stands for the dims not named.
    index(shape: Shape, node: IndexNode): Shape | undefined {
        if (node.d.items.some((item) => item.d.argCategory !== ArgCategory.Simple || item.d.name)) {
            return undefined;
        }
        const items = node.d.items.map((item) => item.d.valueExpr);
        const ellipsisCount = items.filter((item) => item.nodeType === ParseNodeType.Ellipsis).length;
        if (ellipsisCount > 1) {
            return undefined;
        }
        // A mask stands for as many dims as it has.
        const consuming = items
            .filter((item) => item.nodeType !== ParseNodeType.Ellipsis && !this.isNone(item))
            .reduce((total, item) => total + (this.isBoolArray(item) ? this.shapeOf(item)?.dims.length ?? 1 : 1), 0);
        if (consuming > shape.dims.length) {
            return undefined;
        }

        if (items.some((item) => this.isTensor(item) || item.nodeType === ParseNodeType.List)) {
            return this.advancedIndex(shape, items, consuming);
        }

        const dims: string[] = [];
        let position = 0;
        for (const item of items) {
            if (item.nodeType === ParseNodeType.Ellipsis) {
                const count = shape.dims.length - consuming;
                dims.push(...shape.dims.slice(position, position + count));
                position += count;
            } else if (this.isNone(item)) {
                dims.push('1');
            } else if (item.nodeType === ParseNodeType.Slice) {
                const dim = this.sliceDim(shape.dims[position], item);
                if (dim === undefined) {
                    return undefined;
                }
                dims.push(dim);
                position++;
            } else {
                if (!this.isInt(item)) {
                    return undefined;
                }
                position++;
            }
        }
        dims.push(...shape.dims.slice(position));
        return { dims, sep: shape.sep };
    }

    // x[..., q, r] with tensor indices: the tensors (and ints beside them) index together.
    // Their shapes broadcast, and the result takes the dims they index: x[..., q, q] with q [N]
    // on [L, B, T, T] is [L, B, N]. A mask counts as `_` over the dims it covers. As in torch,
    // when a slice, ... or None sits between them, their dims go first instead
    // (x[0, :, q] of [A, B, C] with q [N] is [N, B]).
    advancedIndex(shape: Shape, items: ExpressionNode[], consuming: number): Shape | undefined {
        const indexShapes: Shape[] = [];
        const advanced: number[] = [];
        for (const [i, item] of items.entries()) {
            if (this.isTensor(item)) {
                const indexShape = this.shapeOf(item);
                if (!indexShape) {
                    return undefined;
                }
                indexShapes.push(this.isBoolArray(item) ? { dims: [unknownDim], sep: indexShape.sep } : indexShape);
                advanced.push(i);
            } else if (item.nodeType === ParseNodeType.List) {
                // x[[0, 2]]: the rows listed (a list of bools would be a mask).
                const listed = item.d.items.every((entry) => this.isInt(entry))
                    ? this.literalDataShape(item, undefined)
                    : undefined;
                if (!listed) {
                    return undefined;
                }
                indexShapes.push(listed);
                advanced.push(i);
            } else if (item.nodeType !== ParseNodeType.Ellipsis && !this.isNone(item) && item.nodeType !== ParseNodeType.Slice) {
                if (!this.isInt(item)) {
                    return undefined;
                }
                indexShapes.push({ dims: [], sep: undefined });
                advanced.push(i);
            }
        }
        const joined = broadcastShapes(indexShapes);
        if (!joined) {
            return undefined;
        }
        const together = advanced[advanced.length - 1] - advanced[0] === advanced.length - 1;

        const dims: string[] = [];
        let position = 0;
        for (const [i, item] of items.entries()) {
            if (item.nodeType === ParseNodeType.Ellipsis) {
                const count = shape.dims.length - consuming;
                dims.push(...shape.dims.slice(position, position + count));
                position += count;
            } else if (this.isNone(item)) {
                dims.push('1');
            } else if (item.nodeType === ParseNodeType.Slice) {
                const dim = this.sliceDim(shape.dims[position], item);
                if (dim === undefined) {
                    return undefined;
                }
                dims.push(dim);
                position++;
            } else {
                if (together && i === advanced[0]) {
                    dims.push(...joined.dims);
                }
                position += this.isBoolArray(item) ? this.shapeOf(item)?.dims.length ?? 1 : 1;
            }
        }
        if (position > shape.dims.length) {
            return undefined;
        }
        dims.push(...shape.dims.slice(position));
        return { dims: together ? dims : [...joined.dims, ...dims], sep: shape.sep ?? joined.sep };
    }

    sliceDim(dim: string, slice: SliceNode): string | undefined {
        const { startValue, endValue, stepValue } = slice.d;
        const step = stepValue ? this.intOf(stepValue) : 1;
        if (step === -1 && !startValue && !endValue) {
            // a[::-1], numpy's reversal: every entry.
            return dim;
        }
        if (step === undefined || step < 1) {
            return undefined;
        }
        if (step > 1) {
            // Every 2nd entry from the start (x[..., 0::2], x[..., 1::2]): Dh/2, the dim taken as
            // dividing evenly (RoPE's pairs). A number is counted: [8][1::2] is [4].
            const start = startValue ? this.intOf(startValue) : 0;
            if (endValue || start === undefined || start < 0 || start >= step || dim.startsWith('≤')) {
                return undefined;
            }
            if (/^\d+$/.test(dim)) {
                return String(Math.max(0, Math.ceil((Number(dim) - start) / step)));
            }
            return splitDim(dim, String(step));
        }
        if (!startValue && !endValue) {
            return dim;
        }
        // With a name or an expression, the slice can run past the end and be shorter: at most
        // its length. x[i : i + n] and x[:n] are ≤n, x[i:] is ≤ the dim. Negative ints aren't
        // positions from the start here: x[i:-1] gives no shape.
        const literal = (node: ExpressionNode | undefined) => !node || this.intOf(node) !== undefined;
        if (!literal(startValue) || !literal(endValue)) {
            const negative = (node: ExpressionNode | undefined) =>
                !!node && (this.sizeText(node)?.startsWith('-') ?? true);
            if (negative(startValue) || negative(endValue)) {
                return undefined;
            }
            if (!endValue) {
                return atMost(dim);
            }
            if (!startValue) {
                // x[:T] of a T dim is all of it: tril[:T, :T] of a [T, T] buffer is [T, T].
                // x[: n // B * B] may drop leftover rows: ≤n.
                const end = this.sizeText(endValue);
                const mayRound = printExpression(endValue!).includes('//');
                if (end === undefined) {
                    return undefined;
                }
                // x[: n // B] of an n dim never runs past the end: exactly n/B.
                if (isPartOf(end, dim)) {
                    return end;
                }
                return sameDim(end, dim) && !mayRound ? dim : atMost(end);
            }
            // The length is end - start, worked out: x[i : i + n + 1] is ≤(n+1), x[i:n] is ≤(n-i).
            const start = this.sizeText(startValue);
            const end = this.sizeText(endValue);
            return start === undefined || end === undefined ? undefined : atMost(subtractDim(end, start));
        }
        // Positions as sizes: a negative int counts from the end.
        const position = (node: ExpressionNode): string | undefined => {
            const value = this.intOf(node);
            if (value === undefined) {
                return undefined;
            }
            return value < 0 ? subtractDim(dim, String(-value)) : String(value);
        };
        const startSize = startValue ? position(startValue) : '0';
        const endSize = endValue ? position(endValue) : dim;
        if (startSize === undefined || endSize === undefined) {
            return undefined;
        }
        return subtractDim(endSize, startSize);
    }
}

function isSizeDisplay(node: ExpressionNode): node is ExpressionNode & { d: { items: ExpressionNode[] } } {
    return node.nodeType === ParseNodeType.Tuple || node.nodeType === ParseNodeType.List;
}

// Functions that make a tensor from sizes: torch.zeros(B, T), torch.randint(V, (B, T)), torch.arange(T).
const creationFunctions = new Set([
    'zeros',
    'ones',
    'empty',
    'rand',
    'randn',
    'full',
    'randint',
    'randperm',
    'arange',
    'linspace',
    'logspace',
    'eye',
]);

function creationShape(name: string, args: Args, inference: ShapeInference): Shape | undefined {
    switch (name) {
        case 'zeros':
        case 'ones':
        case 'empty':
        case 'rand':
        case 'randn': {
            const sizes = inference.sizeArgs(args);
            return sizes.length > 0 ? inference.sizeDims(sizes) : undefined;
        }

        case 'full': {
            // full(size, fill_value)
            const size = getArg(args, 0, 'size');
            const sizes = size && inference.sizesOf(size);
            return sizes ? inference.sizeDims(sizes) : undefined;
        }

        case 'randint': {
            // randint(high, size) or randint(low, high, size): only the size counts.
            const size = args.keywords.get('size') ?? args.positional[args.positional.length - 1];
            const sizes = size && inference.sizesOf(size);
            return sizes ? inference.sizeDims(sizes) : undefined;
        }

        case 'randperm': {
            const n = getArg(args, 0, 'n');
            return n ? inference.sizeDims([n]) : undefined;
        }

        case 'linspace':
        case 'logspace': {
            const steps = getArg(args, 2, 'steps');
            return steps ? inference.sizeDims([steps]) : undefined;
        }

        case 'eye': {
            const n = getArg(args, 0, 'n');
            const m = getArg(args, 1, 'm');
            return n ? inference.sizeDims(m ? [n, m] : [n, n]) : undefined;
        }

        case 'arange': {
            // arange(end) or arange(start, end); a step makes the size a division: no shape.
            if (args.positional.length > 2 || args.keywords.has('step')) {
                return undefined;
            }
            const positional = args.positional;
            const startNode = positional.length === 2 ? positional[0] : args.keywords.get('start');
            const endNode = positional.length === 2 ? positional[1] : positional[0] ?? args.keywords.get('end');
            const end = endNode ? inference.sizeText(endNode) : undefined;
            if (end === undefined) {
                return undefined;
            }
            if (!startNode) {
                return { dims: [end], sep: undefined };
            }
            const start = inference.sizeText(startNode);
            return start === undefined ? undefined : { dims: [subtractDim(end, start)], sep: undefined };
        }
    }
    return undefined;
}

function sameShape(shape1: Shape, shape2: Shape): boolean {
    return (
        shape1.dims.length === shape2.dims.length && shape1.dims.every((dim, index) => sameDim(dim, shape2.dims[index]))
    );
}

// Methods that keep the tensor's shape (dtype, device and element-wise changes).
const keepShapeMethods = new Set([
    'numpy',
    'abs',
    'acos',
    'asin',
    'atan',
    'bfloat16',
    'bool',
    'byte',
    'ceil',
    'char',
    'clamp',
    'clamp_max',
    'clamp_min',
    'clip',
    'clone',
    'contiguous',
    'cos',
    'cosh',
    'cpu',
    'cuda',
    'cumprod',
    'cumsum',
    'detach',
    'double',
    'erf',
    'exp',
    'expm1',
    'fill_',
    'float',
    'floor',
    'frac',
    'half',
    'int',
    'log',
    'log10',
    'log1p',
    'log2',
    'log_softmax',
    'logit',
    'long',
    'masked_fill',
    'nan_to_num',
    'neg',
    'negative',
    'normal_',
    'pin_memory',
    'reciprocal',
    'relu',
    'requires_grad_',
    'round',
    'rsqrt',
    'short',
    'sigmoid',
    'sign',
    'sin',
    'sinh',
    'softmax',
    'sqrt',
    'square',
    'tan',
    'tanh',
    'to',
    'tril',
    'triu',
    'trunc',
    'type',
    'type_as',
    'uniform_',
    'zero_',
    'flip',
    'roll',
    'exp_',
    'clamp_',
    'sigmoid_',
    'relu_',
    'tanh_',
    'mul_',
    'add_',
    'sub_',
    'div_',
    'masked_fill_',
    'copy_',
    'argsort',
    'isnan',
    'isinf',
    'isfinite',
    'isneginf',
    'isposinf',
    'isreal',
    'signbit',
    'logical_not',
    'bitwise_not',
]);

// Methods that combine the tensor with another, element by element: shapes broadcast.
const broadcastMethods = new Set([
    'add',
    'sub',
    'subtract',
    'mul',
    'multiply',
    'div',
    'divide',
    'true_divide',
    'floor_divide',
    'remainder',
    'fmod',
    'pow',
    'eq',
    'ne',
    'lt',
    'le',
    'gt',
    'ge',
    'maximum',
    'minimum',
    'logical_and',
    'logical_or',
    'logical_xor',
    'atan2',
    'hypot',
    'isclose',
    'less',
    'less_equal',
    'greater',
    'greater_equal',
    'not_equal',
]);

// Methods that reduce along dim (all dims without one): sum(-1), mean((1, 2)), argmax(-1, keepdim=True).
const reduceMethods = new Set([
    'sum',
    'mean',
    'nansum',
    'nanmean',
    'prod',
    'amax',
    'amin',
    'argmax',
    'argmin',
    'max',
    'min',
    'all',
    'any',
    'logsumexp',
    'std',
    'var',
    'count_nonzero',
]);

// Functions (torch.X, F.X) that keep their first argument's shape, beyond the methods above.
const keepShapeFunctions = new Set([
    'gelu',
    'silu',
    'mish',
    'elu',
    'leaky_relu',
    'softplus',
    'dropout',
    'layer_norm',
    'normalize',
    'hardtanh',
    'relu6',
    'selu',
    'logsigmoid',
    'softsign',
    'tanhshrink',
    'group_norm',
    'batch_norm',
    'rms_norm',
    'celu',
    'hardswish',
    'hardsigmoid',
    'dropout1d',
    'dropout2d',
    'alpha_dropout',
    'instance_norm',
    'local_response_norm',
]);

// torch.X(x, ...) and F.X(x, ...) that work like x.X(...).
const methodLikeFunctions = new Set([
    'norm',
    'vector_norm',
    'masked_select',
    'nonzero',
    'argwhere',
    'unique',
    'diagonal',
    ...keepShapeMethods,
    ...broadcastMethods,
    ...reduceMethods,
    ...keepShapeFunctions,
    'unsqueeze',
    'squeeze',
    'flatten',
    'multinomial',
    'reshape',
    'transpose',
    'swapaxes',
    'permute',
    'gather',
    'matmul',
    't',
    'unflatten',
    'outer',
    'ger',
]);

// Functions whose result has the first argument's shape: torch.zeros_like(x).
const likeFunctions = new Set([
    'zeros_like',
    'ones_like',
    'empty_like',
    'full_like',
    'rand_like',
    'randn_like',
    'randint_like',
]);

// Losses with a `reduction` argument: "none" keeps the input's shape, the others give a 0-d tensor.
const elementwiseLosses = new Set([
    'kl_div',
    'mse_loss',
    'l1_loss',
    'smooth_l1_loss',
    'huber_loss',
    'binary_cross_entropy',
    'binary_cross_entropy_with_logits',
    'soft_margin_loss',
]);
const classLosses = new Set(['cross_entropy', 'nll_loss']);

// The result's type with the shape worked out from the expression, for a call, an index, an
// operator or an attribute of a tensor. A call's result loses any shape it got some other way
// (a generic function returns its argument's type, but not necessarily its shape).
export function inferTensorShape(node: ExpressionNode, resultType: Type, context: ShapeInferenceContext): Type {
    return withKnownNumbers(node, inferShapedType(node, resultType, context), context);
}

// The numbers behind the result's names go with it: this call's own (callNumbers), and those its
// operands bring, so what(cut(x1)), y + 1 and y[:, 0] still know that B is 1. A name two
// operands give different numbers for has none.
function withKnownNumbers(node: ExpressionNode, type: Type, context: ShapeInferenceContext): Type {
    const names = new Set(shapeTextsOf(type).flatMap((text) => text.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? []));
    if (names.size === 0) {
        return type;
    }
    const known = new Map<string, string>();
    const conflicting = new Set<string>();
    for (const operand of shapeOperands(node)) {
        for (const [name, number] of dimNumbersOf(context.getType(operand))) {
            if (names.has(name)) {
                if (known.has(name) && known.get(name) !== number) {
                    conflicting.add(name);
                }
                known.set(name, number);
            }
        }
    }
    conflicting.forEach((name) => known.delete(name));
    callNumbers.get(node)?.forEach((number, name) => known.set(name, number));
    if (known.size === 0) {
        return type;
    }
    callNumbers.set(node, known);
    return withDimNumbers(type, known);
}

function shapeOperands(node: ExpressionNode): ExpressionNode[] {
    switch (node.nodeType) {
        case ParseNodeType.Call: {
            const callee = node.d.leftExpr;
            const owner = callee.nodeType === ParseNodeType.MemberAccess ? [callee.d.leftExpr] : [];
            // torch.cat([a, b]): the tensors listed.
            const args = node.d.args.flatMap(({ d: { valueExpr } }) =>
                isSizeDisplay(valueExpr) ? valueExpr.d.items : [valueExpr]
            );
            return [...owner, ...args.filter((arg) => arg.nodeType !== ParseNodeType.Comprehension)];
        }
        case ParseNodeType.BinaryOperation:
        case ParseNodeType.AugmentedAssignment:
            return [node.d.leftExpr, node.d.rightExpr];
        case ParseNodeType.UnaryOperation:
            return [node.d.expr];
        case ParseNodeType.Index:
        case ParseNodeType.MemberAccess:
            return [node.d.leftExpr];
    }
    return [];
}

// The numbers a tensor's names stand for, also of the tensors in a tuple or list (torch.cat([a, b])).
function dimNumbersOf(type: Type, depth = 0): [string, string][] {
    if (depth > 4 || !isClassInstance(type)) {
        return [];
    }
    if (ClassType.isShapedArray(type)) {
        return [...(type.priv.tensorDimNumbers ?? [])];
    }
    const elements = type.priv.tupleTypeArgs?.map((arg) => arg.type) ?? type.priv.typeArgs ?? [];
    return elements.flatMap((element) => dimNumbersOf(element, depth + 1));
}

function withDimNumbers(type: Type, numbers: Map<string, string>): Type {
    return mapSubtypes(type, (subtype) => {
        if (!isClassInstance(subtype)) {
            return subtype;
        }
        if (ClassType.isShapedArray(subtype)) {
            return subtype.priv.tensorShape === undefined ? subtype : ClassType.cloneForTensorDimNumbers(subtype, numbers);
        }
        if (isTupleClass(subtype) && subtype.priv.tupleTypeArgs && !subtype.priv.tensorFields) {
            return specializeTupleClass(
                subtype,
                subtype.priv.tupleTypeArgs.map((arg) => ({ ...arg, type: withDimNumbers(arg.type, numbers) }))
            );
        }
        return subtype;
    });
}

function inferShapedType(node: ExpressionNode, resultType: Type, context: ShapeInferenceContext): Type {
    const field = tensorFieldOf(node, context);
    if (field) {
        return field;
    }
    const fieldSized = withFieldDimSizes(node, resultType, context);
    if (fieldSized) {
        return fieldSized;
    }
    // x.shape, x.size(), x.shape[:2], x.shape[:-1] + (V,): a Size that remembers its dims.
    if (
        isClassInstance(resultType) &&
        isTorchSize(resultType) &&
        [ParseNodeType.MemberAccess, ParseNodeType.Call, ParseNodeType.Index, ParseNodeType.BinaryOperation].includes(
            node.nodeType
        )
    ) {
        const inference = new ShapeInference(context);
        const sizes = inference.sizesOf(node, /* isBeingWorkedOut */ true);
        const shape = sizes && inference.sizeDims(sizes);
        const text = shape && formatShape(shape);
        if (text !== undefined) {
            return ClassType.cloneForTensorShape(resultType, text);
        }
    }
    const numpyType = numpyResultType(node, resultType, context);
    if (numpyType) {
        return numpyType;
    }
    const joined = joinListShapes(node, resultType, context);
    if (joined) {
        return joined;
    }
    if (node.nodeType === ParseNodeType.Call) {
        const signed = applySignatureAtCall(node, resultType, context);
        if (signed) {
            return signed;
        }
    }
    if (node.nodeType === ParseNodeType.Call) {
        const iterated = keepRowShapes(node, resultType, context);
        if (iterated) {
            return iterated;
        }
    }
    if (node.nodeType === ParseNodeType.Call && returnsInferredType(node, context)) {
        return withCallSizes(node, resultType, context);
    }
    // A method of a container of shaped tensors gives its elements: acts.get(k), parts.pop().
    if (node.nodeType === ParseNodeType.Call && node.d.leftExpr.nodeType === ParseNodeType.MemberAccess) {
        const owner = context.getType(node.d.leftExpr.d.leftExpr);
        if (
            isClassInstance(owner) &&
            !ClassType.isShapedArray(owner) &&
            owner.priv.typeArgs?.some(
                (arg) => isClassInstance(arg) && ClassType.isShapedArray(arg) && arg.priv.tensorShape !== undefined
            )
        ) {
            return resultType;
        }
    }
    // A method with no declared return type can come out as `Any | Tensor` (Tensor.norm): the
    // tensor is what a shape is worked out for.
    if (isUnion(resultType)) {
        const arrays = resultType.priv.subtypes.filter((subtype) => isClassInstance(subtype) && ClassType.isShapedArray(subtype));
        if (arrays.length === 1 && resultType.priv.subtypes.every((subtype) => subtype === arrays[0] || isAnyOrUnknown(subtype))) {
            const shaped = inferShapedType(node, arrays[0], context);
            return isClassInstance(shaped) && shaped.priv.tensorShape !== undefined ? shaped : resultType;
        }
    }
    if (node.nodeType === ParseNodeType.Call) {
        const withFields = withTensorFields(node, resultType, context);
        if (withFields) {
            return withFields;
        }
        const parts = withPartShapes(node, resultType, context);
        if (parts) {
            return parts;
        }
    }
    if (!isClassInstance(resultType) || !ClassType.isShapedArray(resultType)) {
        return node.nodeType === ParseNodeType.Call ? removeTensorShapesInTuple(resultType) : resultType;
    }
    const inference = new ShapeInference(context);
    let shape: Shape | undefined;
    try {
        shape = inferShape(node, inference);
    } catch {
        shape = undefined;
    }
    const text = shape ? formatShape(shape) : undefined;
    let result: Type =
        text !== undefined
            ? ClassType.cloneForTensorShape(resultType, text)
            : node.nodeType === ParseNodeType.Call
            ? removeTensorShapes(resultType)
            : resultType;
    let dtype: DtypeResult;
    try {
        dtype = inferDtype(node, inference);
    } catch {
        dtype = undefined;
    }
    if (dtype && isClassInstance(result) && ClassType.isTorchTensor(result)) {
        result = ClassType.cloneForTensorDtype(result, dtype.dtype);
    }
    if (isClassInstance(result) && ClassType.isNumpyArray(result)) {
        const numpyDtype = inferNumpyDtype(node, inference);
        if (numpyDtype) {
            result = ClassType.cloneForTensorDtype(result, numpyDtype.dtype);
        }
    }
    return result;
}

// The numpy methods whose result has their array's dtype (its stubs say so too, but have no dtype
// to pass on for a plain np.ndarray).
const numpyKeepDtypeMethods = new Set([
    'reshape', 'transpose', 'swapaxes', 'squeeze', 'ravel', 'flatten', 'copy', 'repeat', 'take', 'clip', 'diagonal',
]);
// The same as functions: np.flip(a).
const numpyKeepDtypeFunctions = new Set([
    ...numpyKeepDtypeMethods, 'expand_dims', 'flip', 'fliplr', 'flipud', 'roll', 'rot90', 'tile', 'pad', 'moveaxis',
    'broadcast_to', 'zeros_like', 'ones_like', 'empty_like', 'full_like', 'ascontiguousarray', 'sort',
]);

// A numpy result's dtype where numpy's stubs lose it: x.byte().numpy() is uint8, and what's taken
// from an array whose dtype a comment gave has it too. Undefined: the result's type has the answer.
function inferNumpyDtype(node: ExpressionNode, inference: ShapeInference): DtypeResult {
    if (node.nodeType === ParseNodeType.Index) {
        return inference.isNumpyArray(node.d.leftExpr) ? { dtype: inference.numpyDtype(node.d.leftExpr) } : undefined;
    }
    if (node.nodeType === ParseNodeType.MemberAccess) {
        return ['T', 'mT'].includes(node.d.member.d.value) && inference.isNumpyArray(node.d.leftExpr)
            ? { dtype: inference.numpyDtype(node.d.leftExpr) }
            : undefined;
    }
    if (node.nodeType !== ParseNodeType.Call) {
        return undefined;
    }
    const args = getArgs(node.d.args);
    if (!args || args.keywords.has('dtype')) {
        return { dtype: undefined };
    }
    const callee = node.d.leftExpr;
    if (callee.nodeType === ParseNodeType.MemberAccess) {
        const member = callee.d.member.d.value;
        if (inference.isNumpyArray(callee.d.leftExpr)) {
            return { dtype: numpyKeepDtypeMethods.has(member) ? inference.numpyDtype(callee.d.leftExpr) : undefined };
        }
        if (member === 'numpy' && inference.isTensor(callee.d.leftExpr)) {
            const dtype = inference.dtypeOf(callee.d.leftExpr);
            return { dtype: dtype !== undefined ? torchToNumpyDtype(dtype) : undefined };
        }
    }
    const numpyCallee = getNumpyCallee(node, inference);
    const first = args.positional[0];
    if (numpyCallee?.module === 'numpy' && numpyKeepDtypeFunctions.has(numpyCallee.name) && first) {
        return { dtype: inference.isNumpyArray(first) ? inference.numpyDtype(first) : undefined };
    }
    return { dtype: undefined };
}

// x.topk(5).indices: the field's tensor.
function tensorFieldOf(node: ExpressionNode, context: ShapeInferenceContext): Type | undefined {
    if (node.nodeType !== ParseNodeType.MemberAccess) {
        return undefined;
    }
    const owner = context.getType(node.d.leftExpr);
    return isClassInstance(owner) ? owner.priv.tensorFields?.get(node.d.member.d.value) : undefined;
}

// The operations that return two tensors of one shape (torch.return_types.topk, ...), with where
// their dim and keepdim arguments are (after the tensor) and the dim without one.
const pairMethods: Record<string, { dim: number; keepdim?: number; defaultDim?: number }> = {
    topk: { dim: 1, defaultDim: -1 },
    sort: { dim: 0, defaultDim: -1 },
    cummax: { dim: 0 },
    cummin: { dim: 0 },
    max: { dim: 0, keepdim: 1 },
    min: { dim: 0, keepdim: 1 },
    median: { dim: 0, keepdim: 1 },
    nanmedian: { dim: 0, keepdim: 1 },
    mode: { dim: 0, keepdim: 1, defaultDim: -1 },
    kthvalue: { dim: 1, keepdim: 2, defaultDim: -1 },
    aminmax: { dim: -1, keepdim: -1 },
};

// x.topk(5), torch.max(x, dim=-1): both fields' shapes, the values in the tensor's dtype and the
// indices long (aminmax gives values twice).
function withTensorFields(node: CallNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    if (!isClassInstance(resultType) || !resultType.shared.fullName.startsWith('torch.return_types.')) {
        return undefined;
    }
    const name = resultType.shared.name;
    const method = Object.prototype.hasOwnProperty.call(pairMethods, name) ? pairMethods[name] : undefined;
    const tupleArgs = getSpecializedTupleType(resultType)?.priv.tupleTypeArgs;
    if (!method || tupleArgs?.length !== 2) {
        return undefined;
    }
    const inference = new ShapeInference(context);
    const callee = node.d.leftExpr;
    let tensor: ExpressionNode | undefined;
    let args: Args | undefined;
    if (callee.nodeType === ParseNodeType.MemberAccess && inference.isTensor(callee.d.leftExpr)) {
        tensor = callee.d.leftExpr;
        args = getArgs(node.d.args);
    } else if (getTorchFunctionName(node, inference) === name) {
        args = getArgs(node.d.args);
        tensor = args && getArg(args, 0, 'input');
        if (args && tensor === args.positional[0]) {
            args.positional = args.positional.slice(1);
        }
    }
    if (!tensor || !args) {
        return undefined;
    }

    const shape = inference.shapeOf(tensor);
    const result = shape && pairShape(name, method, shape, args, inference);
    const text = result && formatShape(result);
    const withShape = (type: Type, dtype: string | undefined) =>
        isClassInstance(type) && ClassType.isTorchTensor(type)
            ? ClassType.cloneForTensorDtype(ClassType.cloneForTensorShape(type, text), dtype)
            : type;
    const own = inference.dtypeOf(tensor);
    const isMinMax = name === 'aminmax';
    return ClassType.cloneForTensorFields(
        resultType,
        new Map([
            [isMinMax ? 'min' : 'values', withShape(tupleArgs[0].type, own)],
            [isMinMax ? 'max' : 'indices', withShape(tupleArgs[1].type, isMinMax ? own : 'long')],
        ])
    );
}

function pairShape(
    name: string,
    method: { dim: number; keepdim?: number; defaultDim?: number },
    shape: Shape,
    args: Args,
    inference: ShapeInference
): Shape | undefined {
    const dimArg = getArg(args, method.dim, 'dim', 'axis');
    if (name === 'sort' || name === 'cummax' || name === 'cummin') {
        return shape;
    }
    const axis = dimArg ? inference.intOf(dimArg) : method.defaultDim;
    if (name === 'topk') {
        const index = axis === undefined ? undefined : normalizeAxis(axis, shape.dims.length);
        const k = getArg(args, 0, 'k');
        if (index === undefined || !k) {
            return undefined;
        }
        const size = inference.sizeText(k) ?? unknownDim;
        return { dims: shape.dims.map((dim, i) => (i === index ? size : dim)), sep: shape.sep };
    }
    const keepdim = inference.boolOf(getArg(args, method.keepdim ?? -1, 'keepdim', 'keepdims'), false);
    if (dimArg || method.defaultDim === undefined) {
        return inference.reduce(shape, dimArg, keepdim);
    }
    // No dim given: the last one.
    if (keepdim === undefined) {
        return undefined;
    }
    return { dims: [...shape.dims.slice(0, -1), ...(keepdim && shape.dims.length > 0 ? ['1'] : [])], sep: shape.sep };
}

// x.chunk(2, dim=-1), torch.chunk(x, 2, -1): a tuple of parts, each with the dim cut in 2 ([.., Dh]
// gives [.., Dh/2] parts) and the tensor's dtype. x.unbind(2), torch.unbind(x, 2): the slices along
// a dim, each without it ([B, T, H, D] gives [B, T, D]).
function withPartShapes(node: CallNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    if (!isClassInstance(resultType) || !isTupleClass(resultType) || !resultType.priv.tupleTypeArgs) {
        return undefined;
    }
    const inference = new ShapeInference(context);
    const callee = node.d.leftExpr;
    let name: string | undefined;
    let tensor: ExpressionNode | undefined;
    let args: Args | undefined;
    if (callee.nodeType === ParseNodeType.MemberAccess && inference.isTensor(callee.d.leftExpr)) {
        name = callee.d.member.d.value;
        tensor = callee.d.leftExpr;
        args = getArgs(node.d.args);
    } else {
        name = getTorchFunctionName(node, inference);
    }
    if (name !== 'chunk' && name !== 'unbind') {
        return undefined;
    }
    if (!tensor) {
        args = getArgs(node.d.args);
        tensor = args && getArg(args, 0, 'input');
        if (args && tensor === args.positional[0]) {
            args.positional = args.positional.slice(1);
        }
    }
    if (!tensor || !args) {
        return undefined;
    }
    const shape = inference.shapeOf(tensor);
    const dimArg = getArg(args, name === 'chunk' ? 1 : 0, 'dim');
    const axis = shape && normalizeAxis(dimArg ? inference.intOf(dimArg) ?? NaN : 0, shape.dims.length);
    if (!shape || axis === undefined) {
        return undefined;
    }
    let dims: string[];
    if (name === 'unbind') {
        dims = shape.dims.filter((_, i) => i !== axis);
    } else {
        const chunks = getArg(args, 0, 'chunks');
        const count = chunks && inference.sizeText(chunks);
        const part = count ? splitDim(shape.dims[axis], count) : undefined;
        if (part === undefined) {
            return undefined;
        }
        dims = shape.dims.map((dim, i) => (i === axis ? part : dim));
    }
    const text = formatShape({ dims, sep: shape.sep });
    if (text === undefined) {
        return undefined;
    }
    const dtype = inference.dtypeOf(tensor);
    return specializeTupleClass(
        resultType,
        resultType.priv.tupleTypeArgs.map((arg) =>
            isClassInstance(arg.type) && ClassType.isTorchTensor(arg.type)
                ? { ...arg, type: ClassType.cloneForTensorDtype(ClassType.cloneForTensorShape(arg.type, text), dtype) }
                : arg
        )
    );
}

// What iterating a shaped tensor gives: a tensor of its rows' shape and its dtype.
function rowTypeOf(type: Type | undefined): ClassType | undefined {
    if (
        !type ||
        !isClassInstance(type) ||
        !ClassType.isTorchTensor(type) ||
        (type.priv.tensorShape === undefined && type.priv.tensorDtype === undefined)
    ) {
        return undefined;
    }
    const row = type.priv.tensorShape !== undefined ? getIteratedTensorShape(type.priv.tensorShape) : undefined;
    return ClassType.cloneForTensorDtype(ClassType.cloneForTensorShape(type, row), type.priv.tensorDtype);
}

// zip(names, logits), enumerate(x), reversed(x), iter(x), list(x), sorted(x) over shaped tensors:
// the builtin takes the tensor as an Iterable[T], which solves T from Tensor.__iter__ (a plain
// Tensor). A tensor iterates over its rows, so T is a row: zip(a, b) over [C, V] gives
// tuple[..., Tensor[V]]. Undefined when no argument is a shaped tensor.
function keepRowShapes(node: CallNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    const callee = context.getType(node.d.leftExpr);
    const fullName = !callee
        ? undefined
        : isClass(callee)
        ? callee.shared.fullName
        : isFunction(callee)
        ? callee.shared.fullName
        : isOverloaded(callee)
        ? OverloadedType.getOverloads(callee)[0]?.shared.fullName
        : undefined;
    const name = fullName?.startsWith('builtins.') ? fullName.slice('builtins.'.length) : undefined;
    if (!name || !['zip', 'enumerate', 'reversed', 'iter', 'list', 'sorted'].includes(name)) {
        return undefined;
    }
    const positional = node.d.args.filter((arg) => arg.d.argCategory === ArgCategory.Simple && !arg.d.name);
    if (positional.length !== node.d.args.filter((arg) => !arg.d.name).length) {
        return undefined;
    }
    const rows = positional.map((arg) => rowTypeOf(context.getType(arg.d.valueExpr)));
    if (!rows.some((row) => row !== undefined) || !isClassInstance(resultType)) {
        return undefined;
    }
    const isPlainTensor = (type: Type) => isClassInstance(type) && ClassType.isTorchTensor(type);
    const typeArg = resultType.priv.typeArgs?.[0];
    if (!typeArg) {
        return undefined;
    }
    let newArg: Type | undefined;
    if (name === 'zip') {
        if (!isClassInstance(typeArg) || !isTupleClass(typeArg) || !typeArg.priv.tupleTypeArgs) {
            return undefined;
        }
        const args = typeArg.priv.tupleTypeArgs;
        if (args.length !== rows.length || args.some((arg) => arg.isUnbounded)) {
            return undefined;
        }
        newArg = specializeTupleClass(
            typeArg,
            args.map((arg, i) => (rows[i] && isPlainTensor(arg.type) ? { ...arg, type: rows[i]! } : arg))
        );
    } else if (rows[0] && isPlainTensor(typeArg)) {
        newArg = rows[0];
    }
    return newArg ? ClassType.specialize(resultType, [newArg, ...resultType.priv.typeArgs!.slice(1)]) : undefined;
}

// `parts += [x]` or `parts + [x]` on a list of shaped tensors: list.__iadd__ takes any tensor
// (shapes never fail an assignment), so the result would keep the list's shape. Items of another
// shape drop it, as an item of another class widens the element type.
function joinListShapes(node: ExpressionNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    let right: ExpressionNode;
    if (node.nodeType === ParseNodeType.AugmentedAssignment && node.d.operator === OperatorType.AddEqual) {
        right = node.d.rightExpr;
    } else if (node.nodeType === ParseNodeType.BinaryOperation && node.d.operator === OperatorType.Add) {
        right = node.d.rightExpr;
    } else {
        return undefined;
    }
    let itemTypes: Type[] | undefined;
    const getItemTypes = (): Type[] | undefined => {
        const types: Type[] = [];
        if (right.nodeType === ParseNodeType.List || right.nodeType === ParseNodeType.Tuple) {
            for (const item of right.d.items) {
                if (item.nodeType === ParseNodeType.Comprehension) {
                    const expr = item.d.expr;
                    if (!isExpressionNode(expr)) {
                        return undefined;
                    }
                    types.push(context.getType(expr));
                } else if (item.nodeType === ParseNodeType.Unpack) {
                    return undefined;
                } else {
                    types.push(context.getType(item));
                }
            }
            return types;
        }
        const rightType = context.getType(right);
        if (isClassInstance(rightType) && isTupleClass(rightType) && rightType.priv.tupleTypeArgs) {
            return rightType.priv.tupleTypeArgs.map((arg) => arg.type);
        }
        if (isClassInstance(rightType) && rightType.priv.typeArgs?.[0]) {
            return [rightType.priv.typeArgs[0]];
        }
        return undefined;
    };
    // The shaped tensors among some types (the subtypes of a union too).
    const shapedArrays = (types: Type[]) => {
        const arrays: ClassType[] = [];
        types.forEach((type) =>
            mapSubtypes(type, (subtype) => {
                if (isClassInstance(subtype) && ClassType.isShapedArray(subtype)) {
                    arrays.push(subtype);
                }
                return subtype;
            })
        );
        return arrays;
    };

    let changed = false;
    const joined = mapSubtypes(resultType, (subtype) => {
        if (!isClassInstance(subtype) || isTupleClass(subtype)) {
            return subtype;
        }
        const typeArgs = subtype.priv.typeArgs;
        const element = typeArgs?.[0];
        if (!typeArgs || !element) {
            return subtype;
        }
        const elementArrays = shapedArrays([element]).filter(
            (array) => array.priv.tensorShape !== undefined || array.priv.tensorDtype !== undefined
        );
        if (elementArrays.length === 0) {
            return subtype;
        }
        itemTypes ??= getItemTypes();
        if (!itemTypes) {
            return subtype;
        }
        const differs = shapedArrays(itemTypes).some((item) =>
            elementArrays.some(
                (array) =>
                    !isSameShapeText(item.priv.tensorShape, array.priv.tensorShape) || item.priv.tensorDtype !== array.priv.tensorDtype
            )
        );
        if (!differs) {
            return subtype;
        }
        changed = true;
        return ClassType.specialize(subtype, [removeTensorShapes(element), ...typeArgs.slice(1)], subtype.priv.isTypeArgExplicit);
    });
    return changed ? joined : undefined;
}

// ---------------------------------------------------------------------------------------
// Dtypes. A tensor's dtype is shown when it isn't a float: `bool` for masks, `long` for indices.
// No dtype means a float tensor or one whose dtype isn't known, so an operation with such a
// tensor gives none, except the ones whose dtype doesn't depend on their inputs' (`x > 0` is
// bool, `argmax` is long). Python numbers join in as torch does: long + 1 is long, long + 0.5
// and long / 2 are floats.

// What an operation gives: { dtype } (undefined there: a float, or not known), or undefined
// when the operation says nothing about it (an attribute: the type keeps what it has).
type DtypeResult = { dtype: string | undefined } | undefined;

const integralDtypes = new Set(['long', 'int', 'short', 'int8', 'uint8', 'uint16', 'uint32', 'uint64']);

// torch.<name> as a dtype: torch.bool, torch.long, torch.int64, torch.float.
const torchDtypeNames: Record<string, string | undefined> = {
    bool: 'bool',
    long: 'long',
    int64: 'long',
    int: 'int',
    int32: 'int',
    short: 'short',
    int16: 'short',
    int8: 'int8',
    uint8: 'uint8',
    half: 'half',
    float16: 'half',
    bfloat16: 'bfloat16',
    double: 'double',
    float64: 'double',
    cfloat: 'cfloat',
    complex64: 'cfloat',
    cdouble: 'cdouble',
    complex128: 'cdouble',
    float: undefined,
    float32: undefined,
};

// A numpy dtype as torch names it.
const numpyToTorchDtype: Record<string, string | undefined> = {
    bool: 'bool',
    int64: 'long',
    int32: 'int',
    int16: 'short',
    int8: 'int8',
    uint8: 'uint8',
    uint16: 'uint16',
    uint32: 'uint32',
    uint64: 'uint64',
    float16: 'half',
    float32: undefined,
    float64: 'double',
    complex64: 'cfloat',
    complex128: 'cdouble',
};

// The way back: long -> int64, byte's uint8 -> uint8 (undefined for one numpy doesn't have, and
// for `float`: a tensor with no dtype may be one that isn't known).
function torchToNumpyDtype(dtype: string): string | undefined {
    return Object.keys(numpyToTorchDtype).find((name) => numpyToTorchDtype[name] === dtype);
}

// Methods and functions whose result has their tensor's dtype.
const keepDtypeNames = new Set([
    'view', 'reshape', 'view_as', 'reshape_as', 'transpose', 'swapaxes', 'permute', 'flatten', 'unflatten',
    'squeeze', 'unsqueeze', 'expand', 'expand_as', 'repeat', 'repeat_interleave', 'tile', 'contiguous', 'clone',
    'detach', 'cpu', 'cuda', 'flip', 'fliplr', 'flipud', 'roll', 'narrow', 'tril', 'triu', 'masked_fill',
    'index_select', 'gather', 'take', 'take_along_dim', 'masked_select', 't', 'movedim', 'moveaxis',
    'clamp', 'clip', 'abs', 'neg', 'sign', 'diag', 'diagonal', 'pin_memory', 'requires_grad_', 'scatter',
    'index_fill', 'zero_', 'fill_', 'masked_fill_', 'squeeze_', 'unsqueeze_', 'clamp_', 'detach_', 'unique',
]);

// Ones whose result is bool, or long, whatever goes in.
const boolResultNames = new Set([
    'eq', 'ne', 'lt', 'gt', 'le', 'ge', 'less', 'greater', 'less_equal', 'greater_equal', 'not_equal',
    'isnan', 'isinf', 'isfinite', 'isneginf', 'isposinf', 'isreal', 'isin', 'isclose',
    'logical_not', 'logical_and', 'logical_or', 'logical_xor', 'any', 'all', 'signbit',
]);
const longResultNames = new Set([
    'argmax', 'argmin', 'argsort', 'argwhere', 'nonzero', 'multinomial', 'randint', 'randint_like', 'randperm',
    'bucketize', 'searchsorted', 'one_hot', 'count_nonzero', 'bincount',
]);

// x.bool(), x.long(): a cast.
const castMethods: Record<string, string | undefined> = {
    bool: 'bool',
    long: 'long',
    int: 'int',
    short: 'short',
    char: 'int8',
    byte: 'uint8',
    half: 'half',
    bfloat16: 'bfloat16',
    double: 'double',
    float: undefined,
    cfloat: 'cfloat',
    cdouble: 'cdouble',
};

// Sums of bools or integers are long.
const integralSumNames = new Set(['sum', 'nansum', 'prod', 'cumsum', 'cumprod']);

function inferDtype(node: ExpressionNode, inference: ShapeInference): DtypeResult {
    switch (node.nodeType) {
        case ParseNodeType.UnaryOperation: {
            // ~mask is a mask, -idx indices.
            if (node.d.operator === OperatorType.Not) {
                return undefined;
            }
            return { dtype: inference.dtypeOf(node.d.expr) };
        }

        case ParseNodeType.BinaryOperation:
        case ParseNodeType.AugmentedAssignment: {
            return { dtype: binaryDtype(node.d.operator, node.d.leftExpr, node.d.rightExpr, inference) };
        }

        case ParseNodeType.Index: {
            // An element of a list or tuple keeps its own.
            if (!inference.isTensor(node.d.leftExpr)) {
                return undefined;
            }
            return { dtype: inference.dtypeOf(node.d.leftExpr) };
        }

        case ParseNodeType.MemberAccess: {
            switch (node.d.member.d.value) {
                case 'T':
                case 'mT':
                case 'H':
                case 'mH':
                case 'data':
                    return { dtype: inference.dtypeOf(node.d.leftExpr) };
            }
            return undefined;
        }

        case ParseNodeType.Call: {
            return { dtype: callDtype(node, inference) };
        }
    }
    return undefined;
}

function binaryDtype(
    operator: OperatorType,
    left: ExpressionNode,
    right: ExpressionNode,
    inference: ShapeInference
): string | undefined {
    if (
        [
            OperatorType.Equals,
            OperatorType.NotEquals,
            OperatorType.LessThan,
            OperatorType.LessThanOrEqual,
            OperatorType.GreaterThan,
            OperatorType.GreaterThanOrEqual,
        ].includes(operator)
    ) {
        return 'bool';
    }
    if (operator === OperatorType.Divide || operator === OperatorType.DivideEqual) {
        return undefined;
    }
    const leftDtype = inference.operandDtype(left);
    const rightDtype = inference.operandDtype(right);
    if (leftDtype === undefined || rightDtype === undefined) {
        return undefined;
    }
    // As torch: bool & bool and bool + bool stay bool, long + 1 is long, long * 0.5 a float.
    return promoteDtypes(leftDtype, rightDtype);
}

// Two dtypes (a tensor's, or a Python number's: 'pybool', 'pyint', 'pyfloat') combined as torch
// does. 'float' here is a float tensor or number; the result's float is undefined.
type OperandDtype = string;

function promoteDtypes(a: OperandDtype, b: OperandDtype): string | undefined {
    const rank = (d: string) =>
        d === 'bool' || d === 'pybool' ? 0 : integralDtypes.has(d) || d === 'pyint' ? 1 : 2;
    const isPython = (d: string) => d.startsWith('py');
    if (isPython(a) && isPython(b)) {
        return undefined;
    }
    // A Python number only counts when it's of a higher kind than the tensor: long + 1 is long,
    // bool + 1 is long, long + 0.5 is a float.
    const tensor = isPython(a) ? b : a;
    const other = isPython(a) ? a : b;
    if (isPython(other)) {
        if (rank(other) <= rank(tensor)) {
            return tensor === 'float' ? undefined : tensor;
        }
        return rank(other) === 1 ? 'long' : undefined;
    }
    if (a === b) {
        return a === 'float' ? undefined : a;
    }
    if (rank(a) === 2 || rank(b) === 2) {
        return undefined;
    }
    if (rank(a) === 0) {
        return b;
    }
    if (rank(b) === 0) {
        return a;
    }
    return a === 'long' || b === 'long' ? 'long' : undefined;
}

function callDtype(node: CallNode, inference: ShapeInference): string | undefined {
    const callee = node.d.leftExpr;
    const args = getArgs(node.d.args);
    if (!args) {
        return undefined;
    }
    const explicit = args.keywords.get('dtype');

    // A method of a tensor: x.long(), x.to(torch.bool), x.sum(), x.view(B, T).
    if (callee.nodeType === ParseNodeType.MemberAccess && inference.isTensor(callee.d.leftExpr)) {
        const member = callee.d.member.d.value;
        const own = inference.dtypeOf(callee.d.leftExpr);
        if (member in castMethods) {
            return castMethods[member];
        }
        if (member === 'to' || member === 'type') {
            const target = explicit ?? args.positional.find((arg) => inference.torchDtype(arg) !== null || inference.isTensor(arg));
            if (!target) {
                return own;
            }
            const named = inference.torchDtype(target);
            return named !== null ? named : inference.dtypeOf(target);
        }
        if (member.startsWith('new_')) {
            return explicit ? inference.torchDtypeOrUnknown(explicit) : own;
        }
        return namedDtype(member, own, args, explicit, inference);
    }

    const name = getTorchFunctionName(node, inference);
    if (!name) {
        return undefined;
    }
    if (explicit) {
        return inference.torchDtypeOrUnknown(explicit);
    }
    if (name === 'cat' || name === 'concat' || name === 'concatenate' || name === 'stack') {
        return inference.joinedDtype(getArg(args, 0, 'tensors'));
    }
    if (name === 'where') {
        const a = getArg(args, 1, 'input');
        const b = getArg(args, 2, 'other');
        const da = a ? inference.operandDtype(a) : undefined;
        const db = b ? inference.operandDtype(b) : undefined;
        return da !== undefined && db !== undefined ? promoteDtypes(da, db) : undefined;
    }
    if (name === 'from_numpy') {
        const array = getArg(args, 0, 'ndarray');
        return array ? inference.numpyArrayDtype(array) : undefined;
    }
    if (name === 'tensor' || name === 'as_tensor') {
        const data = getArg(args, 0, 'data');
        if (data && inference.isNumpyArray(data)) {
            return inference.numpyArrayDtype(data);
        }
        return data ? inference.dataNodeDtype(data) : undefined;
    }
    if (name === 'arange') {
        // arange(T), arange(1, T + 1): ints give long; a float anywhere gives floats.
        const values = args.positional.length > 0 ? args.positional : [...args.keywords.values()];
        return values.every((value) => inference.operandDtype(value) === 'pyint') ? 'long' : undefined;
    }
    if (name === 'full') {
        const fill = getArg(args, 1, 'fill_value');
        const kind = fill ? inference.operandDtype(fill) : undefined;
        return kind === 'pybool' ? 'bool' : kind === 'pyint' ? 'long' : undefined;
    }
    if (likeFunctions.has(name) && name !== 'randint_like' && name !== 'rand_like' && name !== 'randn_like') {
        const first = getArg(args, 0, 'input');
        return first ? inference.dtypeOf(first) : undefined;
    }
    if (creationFunctions.has(name) && !longResultNames.has(name)) {
        return undefined;
    }
    const first = getArg(args, 0, 'input');
    return namedDtype(name, first ? inference.dtypeOf(first) : undefined, args, explicit, inference);
}

// A method's or torch function's result dtype by its name, from the tensor's (`own`).
function namedDtype(
    name: string,
    own: string | undefined,
    args: Args,
    explicit: ExpressionNode | undefined,
    inference: ShapeInference
): string | undefined {
    if (boolResultNames.has(name)) {
        return 'bool';
    }
    if (longResultNames.has(name)) {
        return 'long';
    }
    if (integralSumNames.has(name)) {
        if (explicit) {
            return inference.torchDtypeOrUnknown(explicit);
        }
        return own === 'bool' || (own !== undefined && integralDtypes.has(own)) ? 'long' : undefined;
    }
    if (keepDtypeNames.has(name)) {
        return own;
    }
    // max/min/amax without a dim give a value of the tensor's dtype (with one, a tuple).
    if ((name === 'max' || name === 'min' || name === 'amax' || name === 'amin') && own !== undefined) {
        return own;
    }
    return undefined;
}

// ---------------------------------------------------------------------------------------
// The dims legend: a letter per size variable, so shapes print with letters. The project's
// (`[tool.basedpyright.dims]` in pyproject.toml, `"dims"` in pyrightconfig.json), then a `dims:`
// section in the module's docstring, whose lines are the same TOML entries, so a line copies
// between the two unchanged:
//
//     dims:
//     B = "batch_size"  # rows in a batch
//     T = "block_size"  # context length
//     E = "n_embed"
//     hs = "head_size = E/nh"  # a variable and a definition
//     C = "E/nh"  # a definition alone
//
// The docstring's entries win: the same letter replaces the project's, and so does the same
// variable under another letter. The section ends at a blank line or a line that isn't an entry.
//
// A size written with a variable of the legend prints as its letter, matched by the last name
// (cfg.n_embed, self.n_embed and n_embed are all E): nn.Linear(cfg.n_embed, 4 * cfg.n_embed) is
// Linear([..., E]) -> [..., 4*E], x.view(B, T, cfg.n_embed) is [B, T, E].

export interface DimLegendEntry {
    letter: string;

    // The variable the letter stands for: `E = "n_embed"`.
    name?: string;

    // A size made of other letters: `hs = "E/nh"`, or after the variable, `hs = "head_size = E/nh"`.
    // Shapes print E/nh as hs, and nh*hs is E.
    definition?: string;

    description: string;
}

// An entry from a letter and its TOML string: `"n_head"`, `"head_size = E/nh"` or `"E/nh"`. The
// other order (`"E/nh = head_size"`) isn't how Python chains an assignment and gives nothing.
function dimLegendEntry(letter: string, value: string, description = ''): DimLegendEntry | undefined {
    const parts = value.split('=').map((part) => part.trim());
    const isName = (part: string | undefined) => part !== undefined && /^[A-Za-z_][A-Za-z0-9_]*$/.test(part);
    const isSize = (part: string) => part !== '' && /^[A-Za-z0-9_*/()+.\s-]+$/.test(part);
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(letter) || parts.length > 2 || !parts.every(isSize)) {
        return undefined;
    }
    if (parts.length === 2) {
        return isName(parts[0]) ? { letter, name: parts[0], definition: parts[1], description } : undefined;
    }
    return isName(parts[0])
        ? { letter, name: parts[0], description }
        : { letter, definition: parts[0], description };
}

// The project's dims, recorded for each module as it's bound (a settings change binds again).
const projectDims = new WeakMap<ModuleNode, Record<string, string>>();

export function setProjectDims(moduleNode: ModuleNode, dims: Record<string, string>) {
    projectDims.set(moduleNode, dims);
    dimLegendCache.delete(moduleNode);
}

const dimLegendCache = new WeakMap<ModuleNode, DimLegendEntry[]>();

// `B = "batch_size"  # rows in a batch`: a TOML entry, either quote, the comment optional.
const docstringEntryRegEx = /^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')\s*(?:#\s*(.*))?$/;

export function getDimLegend(moduleNode: ModuleNode): DimLegendEntry[] {
    const cached = dimLegendCache.get(moduleNode);
    if (cached) {
        return cached;
    }
    const fileEntries: DimLegendEntry[] = [];
    const lines = getDocString(moduleNode.d.statements)?.split(/\r?\n/) ?? [];
    const start = lines.findIndex((line) => /^\s*dims\s*:\s*$/.test(line));
    if (start >= 0) {
        let indent: number | undefined;
        for (const line of lines.slice(start + 1)) {
            const match = line.match(docstringEntryRegEx);
            if (!match || (indent !== undefined && match[1].length !== indent)) {
                break;
            }
            indent ??= match[1].length;
            const entry = dimLegendEntry(match[2], match[3] ?? match[4], (match[5] ?? '').trim());
            if (entry) {
                fileEntries.push(entry);
            }
        }
    }
    const fileLetters = new Set(fileEntries.map((entry) => entry.letter));
    const fileNames = new Set(fileEntries.flatMap((entry) => (entry.name ? [entry.name] : [])));
    const projectEntries = Object.entries(projectDims.get(moduleNode) ?? {})
        .map(([letter, value]) => dimLegendEntry(letter, value))
        .filter(
            (entry): entry is DimLegendEntry =>
                !!entry && !fileLetters.has(entry.letter) && !(entry.name && fileNames.has(entry.name))
        );
    const entries = [...projectEntries, ...fileEntries];
    dimLegendCache.set(moduleNode, entries);
    return entries;
}

function dimLetters(node: ParseNode): Map<string, string> {
    const moduleNode = getModuleNode(node) as ModuleNode | undefined;
    const letters = new Map<string, string>();
    if (moduleNode) {
        getDimLegend(moduleNode).forEach((entry) => entry.name && letters.set(entry.name, entry.letter));
    }
    return letters;
}

// Whether a name is in the dims legend where the node is. Without a legend every name counts as
// listed, since none is known to matter less.
function listedDims(node: ParseNode): (name: string) => boolean {
    const moduleNode = getModuleNode(node) as ModuleNode | undefined;
    const names = new Set(
        (moduleNode ? getDimLegend(moduleNode) : []).flatMap((entry) => (entry.name ? [entry.letter, entry.name] : [entry.letter]))
    );
    return (name) => names.size === 0 || names.has(name);
}

// The legend's letters defined as sizes of other letters: hs -> E/nh.
function derivedDims(node: ParseNode): Map<string, string> {
    const moduleNode = getModuleNode(node) as ModuleNode | undefined;
    const derived = new Map<string, string>();
    if (moduleNode) {
        getDimLegend(moduleNode).forEach((entry) => entry.definition && derived.set(entry.letter, entry.definition));
    }
    return derived;
}

// A dim written as a derived letter when it's that letter's definition: E/nh is hs.
function nameDerivedDim(dim: string, derived: Map<string, string>): string {
    for (const [letter, definition] of derived) {
        if (definition === dim) {
            return letter;
        }
    }
    return dim;
}

// A size expression's text, with the legend's variables as their letters: `4 * cfg.n_embed` is `4*E`.
// `reads`: parts of the text that read a tensor's dim (`len(d)`), written as that dim.
function dimExpressionText(node: ExpressionNode, reads: { text: string; dim: string }[] = []): string {
    let text = printExpression(node).replace(/\s+/g, '');
    // Placeholders keep the dims out of the legend's renaming.
    reads.forEach((read, index) => {
        text = text.split(read.text).join(`\u0000${index}\u0000`);
    });
    const letters = dimLetters(node);
    if (letters.size > 0) {
        text = text.replace(/[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*/g, (chain) => {
            const last = chain.slice(chain.lastIndexOf('.') + 1);
            return letters.get(last) ?? chain;
        });
    }
    text = exactDivisions(text.replace(/\u0000(\d+)\u0000/g, (_, index) => reads[Number(index)].dim));
    // Parts put back together: 2 * (D // 2) is D.
    return text.includes('/') ? addDims([text]) : text;
}

// ---------------------------------------------------------------------------------------
// Layers whose signature follows from how they're built, without a comment: nn.Linear(in, out)
// is ([..., in]) -> [..., out], nn.Embedding(num, dim) is ([...]) -> [..., dim], and norms,
// dropouts and activations keep the shape. A subclass counts when it doesn't define its own
// forward (ResidualProj(nn.Linear)); one that defines __init__ too must keep the arguments' meaning,
// so only the keep-shape layers allow that.

const keepShapeLayers = new Set([
    'LayerNorm',
    'RMSNorm',
    'GroupNorm',
    'Dropout',
    'Dropout1d',
    'Dropout2d',
    'Dropout3d',
    'AlphaDropout',
    'Identity',
    'ReLU',
    'ReLU6',
    'GELU',
    'SiLU',
    'Mish',
    'Tanh',
    'Sigmoid',
    'LeakyReLU',
    'ELU',
    'SELU',
    'CELU',
    'Softplus',
    'Softsign',
    'Hardtanh',
    'Hardswish',
    'Hardsigmoid',
    'LogSigmoid',
    'Softmax',
    'LogSoftmax',
    'Tanhshrink',
]);

function definingClass(classType: ClassType, member: string): ClassType | undefined {
    for (const mroClass of classType.shared.mro) {
        if (isClass(mroClass) && mroClass.shared.fields.has(member)) {
            return mroClass;
        }
    }
    return undefined;
}

function isTorchNnClass(classType: ClassType): boolean {
    return classType.shared.fullName.startsWith('torch.nn.');
}

// ---------------------------------------------------------------------------------------
// Buffers: `self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))` in a
// method of an nn.Module subclass makes `self.tril` that tensor (Tensor[T, T]), where torch's
// stubs only give Module.__getattr__'s `Tensor | Module`. Found in the class and its bases.

const bufferCache = new WeakMap<ClassNode, Map<string, ExpressionNode>>();

export function getRegisteredBuffer(classType: ClassType, memberName: string): ExpressionNode | undefined {
    if (!classType.shared.mro.some((mroClass) => isClass(mroClass) && mroClass.shared.fullName === 'torch.nn.modules.module.Module')) {
        return undefined;
    }
    for (const mroClass of classType.shared.mro) {
        if (!isClass(mroClass) || isTorchNnClass(mroClass)) {
            continue;
        }
        const classNode = mroClass.shared.declaration?.node;
        if (classNode?.nodeType !== ParseNodeType.Class) {
            continue;
        }
        const buffer = classBuffers(classNode).get(memberName);
        if (buffer) {
            return buffer;
        }
    }
    return undefined;
}

function classBuffers(classNode: ClassNode): Map<string, ExpressionNode> {
    let buffers = bufferCache.get(classNode);
    if (buffers) {
        return buffers;
    }
    buffers = new Map();
    for (const statement of classNode.d.suite.d.statements) {
        const method = statement;
        if (method.nodeType !== ParseNodeType.Function) {
            continue;
        }
        const selfName = method.d.params[0]?.d.name?.d.value;
        if (selfName) {
            collectBuffers(method.d.suite, selfName, buffers);
        }
    }
    bufferCache.set(classNode, buffers);
    return buffers;
}

function collectBuffers(node: ParseNode, selfName: string, buffers: Map<string, ExpressionNode>) {
    // Nested functions and classes have their own `self`.
    if (node.nodeType === ParseNodeType.Function || node.nodeType === ParseNodeType.Class || node.nodeType === ParseNodeType.Lambda) {
        return;
    }
    if (node.nodeType === ParseNodeType.Call) {
        const callee = node.d.leftExpr;
        if (
            callee.nodeType === ParseNodeType.MemberAccess &&
            callee.d.member.d.value === 'register_buffer' &&
            callee.d.leftExpr.nodeType === ParseNodeType.Name &&
            callee.d.leftExpr.d.value === selfName
        ) {
            const args = getArgs(node.d.args);
            const nameArg = args && getArg(args, 0, 'name');
            const tensorArg = args && getArg(args, 1, 'tensor');
            if (
                nameArg?.nodeType === ParseNodeType.StringList &&
                nameArg.d.strings.length === 1 &&
                nameArg.d.strings[0].nodeType === ParseNodeType.String &&
                tensorArg &&
                !buffers.has(nameArg.d.strings[0].d.value)
            ) {
                buffers.set(nameArg.d.strings[0].d.value, tensorArg);
            }
        }
    }
    for (const child of getChildNodes(node)) {
        if (child) {
            collectBuffers(child, selfName, buffers);
        }
    }
}

export interface LayerArg {
    name?: string | undefined;
    valueExpression?: ExpressionNode | undefined;
}

export function getTorchLayerSignature(
    classType: ClassType,
    argList: LayerArg[],
    context: ShapeInferenceContext
): string | undefined {
    const forwardClass = definingClass(classType, 'forward');
    if (!forwardClass || !isTorchNnClass(forwardClass)) {
        return undefined;
    }
    const layer = forwardClass.shared.name;
    if (keepShapeLayers.has(layer)) {
        return '([...]) -> [...]';
    }
    if (layer !== 'Linear' && layer !== 'Embedding') {
        return undefined;
    }
    if (definingClass(classType, '__init__') !== forwardClass) {
        return undefined;
    }
    const args: Args = { positional: [], keywords: new Map() };
    for (const arg of argList) {
        if (!arg.valueExpression) {
            return undefined;
        }
        if (arg.name) {
            args.keywords.set(arg.name, arg.valueExpression);
        } else {
            args.positional.push(arg.valueExpression);
        }
    }
    const inference = new ShapeInference(context);
    const size = (index: number, name: string) => {
        const node = getArg(args, index, name);
        return node ? inference.sizeText(node) : undefined;
    };
    if (layer === 'Linear') {
        const inSize = size(0, 'in_features');
        const outSize = size(1, 'out_features');
        return inSize && outSize ? `([..., ${inSize}]) -> [..., ${outSize}]` : undefined;
    }
    const dim = size(1, 'embedding_dim');
    return dim ? `([...]) -> [..., ${dim}]` : undefined;
}

// A layer's parameters' shapes, from the same arguments: nn.Linear(in, out) has weight [out, in]
// and bias [out], nn.Embedding(num, dim) weight [num, dim], nn.LayerNorm(n) and nn.RMSNorm(n)
// weight [n] (and LayerNorm's bias). `self.fc_in.weight` is then Tensor[M, D]. Only for the torch
// class itself or a subclass that keeps its __init__ (ResidualProj(nn.Linear)).
const paramLayers: Record<string, { args: [number, string][]; params: Record<string, number[]> }> = {
    Linear: { args: [[0, 'in_features'], [1, 'out_features']], params: { weight: [1, 0], bias: [1] } },
    Embedding: { args: [[0, 'num_embeddings'], [1, 'embedding_dim']], params: { weight: [0, 1] } },
    LayerNorm: { args: [[0, 'normalized_shape']], params: { weight: [0], bias: [0] } },
    RMSNorm: { args: [[0, 'normalized_shape']], params: { weight: [0] } },
};

export function getTorchLayerParams(
    classType: ClassType,
    argList: LayerArg[],
    context: ShapeInferenceContext
): Map<string, string> | undefined {
    const initClass = definingClass(classType, '__init__');
    if (!initClass || !isTorchNnClass(initClass) || !(initClass.shared.name in paramLayers)) {
        return undefined;
    }
    const layer = paramLayers[initClass.shared.name];
    const args: Args = { positional: [], keywords: new Map() };
    for (const arg of argList) {
        if (!arg.valueExpression) {
            return undefined;
        }
        if (arg.name) {
            args.keywords.set(arg.name, arg.valueExpression);
        } else {
            args.positional.push(arg.valueExpression);
        }
    }
    const inference = new ShapeInference(context);
    const sizes = layer.args.map(([index, name]) => {
        const node = getArg(args, index, name);
        return node ? inference.sizeText(node) : undefined;
    });
    if (sizes.some((size) => size === undefined)) {
        return undefined;
    }
    const params = new Map<string, string>();
    Object.entries(layer.params).forEach(([name, dims]) => params.set(name, dims.map((dim) => sizes[dim]).join(', ')));
    return params;
}

// The type of `layer.weight` (or another parameter) when the layer knows its shape.
export function getLayerParamType(layerType: Type, memberName: string, memberType: Type): Type {
    if (!isClassInstance(layerType) || !layerType.priv.tensorParams) {
        return memberType;
    }
    const shape = layerType.priv.tensorParams.get(memberName);
    if (shape === undefined) {
        return memberType;
    }
    return mapSubtypes(memberType, (subtype) =>
        isClassInstance(subtype) && ClassType.isShapedArray(subtype) && subtype.priv.tensorShape === undefined
            ? ClassType.cloneForTensorShape(subtype, shape)
            : subtype
    );
}

// ---------------------------------------------------------------------------------------
// Signature comments: `self.lm_head = nn.Linear(E, V)  # ([..., E]) -> [..., V]`. A call
// lines each argument's shape up with its input: `...` takes any number of dims (the ones
// the other dims don't), a name takes whatever dim is there (the argument's own name for
// it: `E` against `n_embed` is just another name), and a number or an expression must be
// the same size. The outputs are then written with what the names and `...` took; a name
// that no input has (`V`) stays as written.

interface DimBindings {
    names: Map<string, string>;
    rest: string[] | undefined;
}

const dimNameRegEx = /^[A-Za-z_][A-Za-z0-9_]*$/;

function matchInput(pattern: Shape, actual: Shape, bindings: DimBindings): boolean {
    const ellipsis = pattern.dims.indexOf('...');
    if (ellipsis !== pattern.dims.lastIndexOf('...')) {
        return false;
    }
    const fixed = pattern.dims.length - (ellipsis < 0 ? 0 : 1);
    if (ellipsis < 0 ? actual.dims.length !== fixed : actual.dims.length < fixed) {
        return false;
    }
    const restCount = actual.dims.length - fixed;
    const pairs: [string, string][] = [];
    pattern.dims.forEach((dim, index) => {
        if (ellipsis >= 0 && index > ellipsis) {
            pairs.push([dim, actual.dims[index - 1 + restCount]]);
        } else if (index !== ellipsis) {
            pairs.push([dim, actual.dims[index]]);
        }
    });
    if (ellipsis >= 0) {
        const rest = actual.dims.slice(ellipsis, ellipsis + restCount);
        if (bindings.rest && !sameShape({ dims: bindings.rest, sep: undefined }, { dims: rest, sep: undefined })) {
            return false;
        }
        bindings.rest = rest;
    }
    for (const [dim, value] of pairs) {
        if (dimNameRegEx.test(dim)) {
            const bound = bindings.names.get(dim);
            if (bound !== undefined && !sameDim(bound, value)) {
                return false;
            }
            bindings.names.set(dim, value);
        } else if (/^\d+$/.test(dim) && /^\d+$/.test(value) && dim !== value) {
            // Two different numbers can't be the same size; a name may be any size.
            return false;
        }
    }
    return true;
}

// An output dim with the inputs' names put in: `E` that took `n_embed` is `n_embed`, `3*E` is `3*n_embed`.
function writeOutputDim(dim: string, bindings: DimBindings): string {
    if (dimNameRegEx.test(dim)) {
        return bindings.names.get(dim) ?? dim;
    }
    return dim.replace(/[A-Za-z_][A-Za-z0-9_]*/g, (name) => {
        const bound = bindings.names.get(name);
        return bound === undefined ? name : /^[A-Za-z0-9_.]+$/.test(bound) ? bound : `(${bound})`;
    });
}

function writeOutput(pattern: Shape, bindings: DimBindings, sep: string | undefined): Shape | undefined {
    const dims: string[] = [];
    for (const dim of pattern.dims) {
        if (dim === '...') {
            if (!bindings.rest) {
                return undefined;
            }
            dims.push(...bindings.rest);
        } else {
            dims.push(writeOutputDim(dim, bindings));
        }
    }
    return { dims, sep: sep ?? pattern.sep };
}

// The call's result with the callee's signature applied, or undefined when the callee has none
// or the arguments don't line up with it (then the other rules have their go).
function applySignatureAtCall(node: CallNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    const calleeType = context.getType(node.d.leftExpr);
    const signature = isClassInstance(calleeType) ? calleeType.priv.tensorSignature : undefined;
    if (signature === undefined) {
        return undefined;
    }
    const args = getArgs(node.d.args);
    if (!args || args.keywords.size > 0) {
        return undefined;
    }
    return applySignatureToShapes(
        signature!,
        args.positional.map((arg) => {
            const type = context.getType(arg);
            return isClassInstance(type) ? type.priv.tensorShape : undefined;
        }),
        resultType
    );
}

// The result of a call with arguments of these shapes to a callable with this signature, or
// undefined when they don't line up with its inputs.
export function applySignatureToShapes(
    signature: string,
    argShapes: (string | undefined)[],
    resultType: Type
): Type | undefined {
    const parsed = ShapeComment.parse(signature)?.signature;
    if (!parsed || argShapes.length !== parsed.inputs.length) {
        return undefined;
    }
    const bindings: DimBindings = { names: new Map(), rest: undefined };
    let sep: string | undefined;
    for (let index = 0; index < argShapes.length; index++) {
        const pattern = parseShape(parsed.inputs[index]);
        const argShape = argShapes[index];
        const actual = argShape !== undefined ? parseShape(argShape) : undefined;
        if (!pattern || !actual || !matchInput(pattern, actual, bindings)) {
            return undefined;
        }
        sep ??= actual.sep;
    }
    const outputs: string[] = [];
    for (const output of parsed.outputs) {
        const pattern = parseShape(output);
        const shape = pattern ? writeOutput(pattern, bindings, sep) : undefined;
        const text = shape ? formatShape(shape) : undefined;
        if (text === undefined) {
            return undefined;
        }
        outputs.push(text);
    }
    if (outputs.length === 1) {
        return isClassInstance(resultType) && ClassType.isShapedArray(resultType)
            ? ClassType.cloneForTensorShape(resultType, outputs[0])
            : undefined;
    }
    const shaped = applyShapeComment(resultType, {
        specs: outputs.map((shape) => ({ kind: 'tensor', shape })),
        shape: outputs[0],
        closeBracketOffset: -1,
    });
    return shaped !== resultType ? shaped : undefined;
}

// A call to a function in the user's code whose return type is worked out from its body, or
// declared with the body's shapes put in (`-> tuple[Tensor, Tensor]`, like a dict annotation
// bounds a dict's keys). Each call in the body already went through these rules, so the
// shapes are real: `return x.to(device), y.to(device)` gives tuple[Tensor[B, T], Tensor[B, T]].
// A declared type with TypeVars (`-> T`) passes its argument's type through, not its shape.
function returnsInferredType(node: CallNode, context: ShapeInferenceContext): boolean {
    const calleeType = context.getType(node.d.leftExpr);
    // A union of callees (`self.attn` from a factory: FlashAttention | TorchMHA) keeps the result
    // when each of them would: the union of their results is the call's type.
    if (isUnion(calleeType)) {
        return calleeType.priv.subtypes.every((subtype) => returnsInferredTypeFor(node, subtype, context));
    }
    return returnsInferredTypeFor(node, calleeType, context);
}

function returnsInferredTypeFor(node: CallNode, type: Type, context: ShapeInferenceContext): boolean {
    let calleeType = type;
    // An nn.Sequential that remembers its modules passes the shapes through them.
    if (isClassInstance(calleeType) && ClassType.isTorchSequential(calleeType) && calleeType.priv.torchSequentialModules) {
        return true;
    }
    // A module called through nn.Module.__call__ runs its own forward (block(x)).
    if (isClassInstance(calleeType)) {
        const forward = context.getTorchModuleForward?.(node.d.leftExpr, calleeType);
        if (!forward) {
            return false;
        }
        calleeType = forward;
    }
    if (
        !isFunction(calleeType) ||
        FunctionType.isStubDefinition(calleeType) ||
        FunctionType.isPyTypedDefinition(calleeType)
    ) {
        return false;
    }
    const declared = calleeType.shared.declaredReturnType;
    if (declared === undefined || !requiresSpecialization(declared)) {
        return true;
    }
    // A decorator that gives the function back as Callable[P, R] (@cache): R is already the
    // decorated function's own return type, with its body's shapes, before this call.
    const solved = calleeType.priv.specializedTypes?.returnType;
    return !!solved && !requiresSpecialization(solved) && shapeTextsOf(solved).length > 0;
}

// A function's return shape in the call's terms: val_rows(B, T=T) returns long[n, T+1] in
// val_rows's own names, and long[B, T+1] at this call; val_rows(2, T=6) gives long[2, 7].
// An int parameter's name becomes the size passed for it (a name, a number or simple
// arithmetic); one left to its default, or passed something else, keeps its name.
// What a call's parameters were bound to, for the hover's call line (`# B=2, n=batch`): every
// binding, also the numbers that aren't put into the result.
const callBindings = new WeakMap<CallNode, string[]>();

// The names a call's result keeps from the callee that no argument bound (encode's `out: long[1, T]`
// called with a str: T), so they can be any size: the shape checks don't hold a number against them.
const callFreeNames = new WeakMap<CallNode, Set<string>>();

// The names of a call's result that its arguments give a number for (B = 2, SIZE = 32), kept in
// the result or not: the shape checks take a written name and its number as the same.
const callNumbers = new WeakMap<ExpressionNode, Map<string, string>>();

export function getCallBindings(node: CallNode): string[] | undefined {
    return callBindings.get(node);
}

// What's passed wins: a size that's a name (B, ≤batch, T+1) replaces the callee's name in the
// result, since it means more where the call is, and so does a number (32 for SIZE). But a number
// doesn't replace a name of the dims legend (listedDims), which says more than 2, nor `_` any
// name: the result keeps it, and the call line shows what it was bound to.
function isNamedSize(size: string): boolean {
    return /[A-Za-z]/.test(size) && !hasUnknownDim(size);
}

// Joins the dims `...` took in the sizes map (a dim has no `;` in it).
const restSeparator = ';';

// A parameter's dims lined up with the argument's: a pair for each written dim, and the dims a
// `...` took. Undefined when they don't line up.
function alignDims(param: string[], arg: string[]): { pairs: [string, string][]; rest?: string[] } | undefined {
    const at = param.indexOf('...');
    if (at < 0) {
        return param.length === arg.length ? { pairs: param.map((dim, i) => [dim, arg[i]]) } : undefined;
    }
    const restCount = arg.length - (param.length - 1);
    if (restCount < 0 || at !== param.lastIndexOf('...')) {
        return undefined;
    }
    const pairs = param.flatMap((dim, i): [string, string][] =>
        i === at ? [] : [[dim, arg[i < at ? i : i - 1 + restCount]]]
    );
    // The argument's own `...` can only be part of this one, not a single dim.
    return pairs.some(([, size]) => size === '...') ? undefined : { pairs, rest: arg.slice(at, at + restCount) };
}

function withCallSizes(node: CallNode, resultType: Type, context: ShapeInferenceContext): Type {
    callBindings.delete(node);
    callFreeNames.delete(node);
    callNumbers.delete(node);
    const callee = context.getType(node.d.leftExpr);
    // A module's call runs its forward (gpt(tokens) binds forward's idx: long[B, T]).
    let calleeType: FunctionType | undefined = isFunction(callee) ? callee : undefined;
    if (!calleeType && isClassInstance(callee) && !ClassType.isShapedArray(callee)) {
        const forward = context.getTorchModuleForward?.(node.d.leftExpr, callee);
        calleeType = forward && isFunction(forward) ? forward : undefined;
    }
    if (!calleeType) {
        return resultType;
    }
    const params = calleeType.shared.parameters;
    const inference = new ShapeInference(context);
    const sizes = new Map<string, string>();
    // A name two arguments give different sizes for keeps its name.
    const conflicting = new Set<string>();
    const bind = (name: string, size: string) => {
        size = size.replace(/\s+/g, '');
        if (size === name) {
            return;
        }
        const bound = sizes.get(name);
        if (bound !== undefined && bound !== size) {
            conflicting.add(name);
        }
        sizes.set(name, size);
    };
    let restText: string | undefined;
    let positional = 0;
    for (const arg of node.d.args) {
        if (arg.d.argCategory !== ArgCategory.Simple) {
            return resultType;
        }
        const index = arg.d.name
            ? params.findIndex((param) => param.name === arg.d.name!.d.value)
            : positional++;
        const param = index >= 0 ? params[index] : undefined;
        if (!param?.name || param.category !== ParamCategory.Simple) {
            continue;
        }
        // A tensor binds its parameter's dims: idx: long[B, T] called with long[≤batch, T] is
        // B = ≤batch.
        const paramType = FunctionType.getParamType(calleeType, index);
        const argType = context.getType(arg.d.valueExpr);
        if (isClassInstance(paramType) && ClassType.isShapedArray(paramType) && paramType.priv.tensorShape !== undefined) {
            const paramShape = parseShape(paramType.priv.tensorShape);
            const argShape =
                isClassInstance(argType) && ClassType.isShapedArray(argType) && argType.priv.tensorShape !== undefined
                    ? parseShape(argType.priv.tensorShape)
                    : undefined;
            const aligned = paramShape && argShape ? alignDims(paramShape.dims, argShape.dims) : undefined;
            aligned?.pairs.forEach(([dim, size]) => {
                if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(dim) && dim !== unknownDim) {
                    bind(dim, size);
                }
            });
            // `...` takes the dims the others leave: resid: [..., D] called with [B, T, D] is
            // ... = [B, T].
            if (aligned?.rest) {
                bind('...', aligned.rest.join(restSeparator));
                restText = formatShape({ dims: aligned.rest, sep: argShape!.sep });
            }
            continue;
        }
        // An int names a size: val_rows(B, T=T).
        const size = inference.sizeText(arg.d.valueExpr);
        if (size !== undefined && /^[A-Za-z0-9_.+\-* ]+$/.test(size)) {
            bind(param.name, size);
        }
    }
    conflicting.forEach((name) => sizes.delete(name));
    // Shown: the bindings of names the result's shapes use (an int parameter the result doesn't
    // mention, batch_size=n, says nothing about it).
    const used = new Set(
        shapeTextsOf(resultType).flatMap((text) => text.match(/[A-Za-z_][A-Za-z0-9_]*|\.\.\./g) ?? [])
    );
    const free = [...used].filter((name) => name !== '...' && !sizes.has(name));
    if (free.length > 0) {
        callFreeNames.set(node, new Set(free));
    }
    // The signature decides: `model(x, t)` with x: [B, D] called with [B, D] and t: [B] with [1]
    // makes B 1, so both `# [B, D]` and `# [1, D]` hold.
    const numbers = [...sizes].filter(([name, size]) => used.has(name) && isNumberDim(size));
    if (numbers.length > 0) {
        callNumbers.set(node, new Map(numbers));
    }
    const shown = [...sizes.entries()].filter(([name, size]) => used.has(name) && !hasUnknownDim(size));
    if (shown.length > 0) {
        // Like keyword arguments, the callee's name first: B=2, n=batch, ...=[B, T].
        callBindings.set(
            node,
            shown.map(([name, size]) => (name === '...' ? `...=[${restText}]` : `${name}=${size}`))
        );
    }
    const isListed = listedDims(node);
    for (const [name, size] of [...sizes.entries()]) {
        // `...` is no name to keep: what it took always says more, also numbers.
        if (name !== '...' && !isNamedSize(size) && (hasUnknownDim(size) || isListed(name))) {
            sizes.delete(name);
        }
    }
    if (sizes.size === 0) {
        return resultType;
    }
    const reshaped = withDimSizes(resultType, sizes);
    // A class the function says it returns (`-> Cache`) is taken as written in the function's
    // names: its fields' shapes read with these sizes (cache.logits is [≤batch, T, V]).
    const declared = calleeType.shared.declaredReturnType;
    return mapSubtypes(reshaped, (subtype) =>
        isClassInstance(subtype) &&
        !ClassType.isShapedArray(subtype) &&
        !isTupleClass(subtype) &&
        declared &&
        isClass(declared) &&
        ClassType.isSameGenericClass(subtype, declared)
            ? ClassType.cloneForTensorDimSizes(subtype, sizes)
            : subtype
    );
}

// The shapes in a type: a tensor's, and those in tuples, lists, dicts.
function shapeTextsOf(type: Type, depth = 0): string[] {
    if (depth > 4) {
        return [];
    }
    const texts: string[] = [];
    doForEachSubtype(type, (subtype) => {
        if (!isClassInstance(subtype)) {
            return;
        }
        if (subtype.priv.tensorFields) {
            subtype.priv.tensorFields.forEach((field) => texts.push(...shapeTextsOf(field, depth + 1)));
        } else if (ClassType.isShapedArray(subtype) || isTorchSize(subtype)) {
            if (subtype.priv.tensorShape !== undefined) {
                texts.push(subtype.priv.tensorShape);
            }
        } else if (isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
            subtype.priv.tupleTypeArgs.forEach((arg) => texts.push(...shapeTextsOf(arg.type, depth + 1)));
        } else {
            subtype.priv.typeArgs?.forEach((arg) => texts.push(...shapeTextsOf(arg, depth + 1)));
        }
    });
    return texts;
}

// The type with its shapes' names swapped for sizes: tensors, and those in tuples, lists, dicts.
function withDimSizes(type: Type, sizes: Map<string, string>, depth = 0): Type {
    if (depth > 4) {
        return type;
    }
    return mapSubtypes(type, (subtype) => {
        if (!isClassInstance(subtype)) {
            return subtype;
        }
        if (subtype.priv.tensorFields) {
            const fields = [...subtype.priv.tensorFields].map(([name, field]): [string, Type] => [
                name,
                withDimSizes(field, sizes, depth + 1),
            ]);
            return ClassType.cloneForTensorFields(subtype, new Map(fields));
        }
        if (ClassType.isShapedArray(subtype) || isTorchSize(subtype)) {
            if (subtype.priv.tensorShape === undefined) {
                return subtype;
            }
            const shape = parseShape(subtype.priv.tensorShape);
            if (!shape) {
                return subtype;
            }
            const dims = shape.dims.flatMap((dim) => {
                const rest = dim === '...' ? sizes.get(dim) : undefined;
                return rest === undefined ? [substituteSizes(dim, sizes)] : rest.split(restSeparator).filter((d) => d);
            });
            const text = formatShape({ dims, sep: shape.sep });
            return text === undefined ? subtype : ClassType.cloneForTensorShape(subtype, text);
        }
        if (isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
            const args = subtype.priv.tupleTypeArgs.map((arg) => ({ ...arg, type: withDimSizes(arg.type, sizes, depth + 1) }));
            return specializeTupleClass(subtype, args);
        }
        if (subtype.priv.typeArgs && subtype.priv.typeArgs.length > 0 && !subtype.priv.knownEntries) {
            const args = subtype.priv.typeArgs.map((arg) => withDimSizes(arg, sizes, depth + 1));
            return args.every((arg, index) => arg === subtype.priv.typeArgs![index])
                ? subtype
                : ClassType.specialize(subtype, args);
        }
        return subtype;
    });
}

// A field read off a class instance a call gave with sizes (cache.logits of
// run_with_cache(model, x)): the field's shape with those sizes.
function withFieldDimSizes(node: ExpressionNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    if (node.nodeType !== ParseNodeType.MemberAccess) {
        return undefined;
    }
    const owner = context.getType(node.d.leftExpr);
    if (!isClassInstance(owner) || !owner.priv.tensorDimSizes) {
        return undefined;
    }
    return withDimSizes(resultType, owner.priv.tensorDimSizes);
}

// A dim with names swapped for sizes, worked out where it's a sum: T+1 with T = 6 is 7.
function substituteSizes(dim: string, sizes: Map<string, string>): string {
    const whole = sizes.get(dim);
    if (whole !== undefined) {
        return /[*/]/.test(whole) ? whole : addDims([whole]);
    }
    const replaceNames = (text: string) =>
        text.replace(/[A-Za-z_][A-Za-z0-9_.]*/g, (name) => {
            const size = sizes.get(name);
            return size === undefined ? name : /^[A-Za-z0-9_.]+$/.test(size) ? size : `(${size})`;
        });
    if (/[*/≤()]/.test(dim)) {
        return replaceNames(dim);
    }
    const sum = parseDimSum(dim);
    const terms: string[] = [String(sum.constant)];
    sum.atoms.forEach((count, atom) => {
        const size = sizes.get(atom);
        if (size === undefined || /[*/]/.test(size)) {
            const text = size === undefined ? atom : `(${size})`;
            terms.push(count === 1 ? text : count === -1 ? `-${text}` : `${count}*${text}`);
            return;
        }
        const inner = parseDimSum(size);
        inner.atoms.forEach((innerCount, innerAtom) => terms.push(`${innerCount * count}*${innerAtom}`));
        terms.push(String(inner.constant * count));
    });
    return addDims(terms);
}

function removeTensorShapesInTuple(type: Type): Type {
    return mapSubtypes(type, (subtype) => {
        if (isClassInstance(subtype) && isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
            if (
                !subtype.priv.tupleTypeArgs.some(
                    (arg) => isClassInstance(arg.type) && arg.type.priv.tensorShape !== undefined
                )
            ) {
                return subtype;
            }
            return specializeTupleClass(
                subtype,
                subtype.priv.tupleTypeArgs.map((arg) => ({ ...arg, type: removeTensorShapes(arg.type) }))
            );
        }
        return removeTensorShapes(subtype);
    });
}

function inferShape(node: ExpressionNode, inference: ShapeInference): Shape | undefined {
    switch (node.nodeType) {
        case ParseNodeType.UnaryOperation: {
            return inference.shapeOf(node.d.expr);
        }

        case ParseNodeType.BinaryOperation:
        case ParseNodeType.AugmentedAssignment: {
            return binaryShape(node.d.operator, node.d.leftExpr, node.d.rightExpr, inference);
        }

        case ParseNodeType.Index: {
            const shape = inference.shapeOf(node.d.leftExpr);
            return shape ? inference.index(shape, node) : undefined;
        }

        case ParseNodeType.MemberAccess: {
            const shape = inference.shapeOf(node.d.leftExpr);
            if (!shape) {
                return undefined;
            }
            switch (node.d.member.d.value) {
                case 'data':
                case 'grad':
                    return shape;
                case 'T':
                    return { dims: [...shape.dims].reverse(), sep: shape.sep };
                case 'mT':
                    return shape.dims.length < 2
                        ? undefined
                        : {
                              dims: [
                                  ...shape.dims.slice(0, -2),
                                  shape.dims[shape.dims.length - 1],
                                  shape.dims[shape.dims.length - 2],
                              ],
                              sep: shape.sep,
                          };
            }
            return undefined;
        }

        case ParseNodeType.Call: {
            return callShape(node, inference);
        }
    }
    return undefined;
}

function binaryShape(
    operator: OperatorType,
    left: ExpressionNode,
    right: ExpressionNode,
    inference: ShapeInference
): Shape | undefined {
    if (operator === OperatorType.MatrixMultiply || operator === OperatorType.MatrixMultiplyEqual) {
        const leftShape = inference.shapeOf(left);
        const rightShape = inference.shapeOf(right);
        return leftShape && rightShape ? matmulShapes(leftShape, rightShape) : undefined;
    }
    if (
        [
            OperatorType.And,
            OperatorType.Or,
            OperatorType.Is,
            OperatorType.IsNot,
            OperatorType.In,
            OperatorType.NotIn,
        ].includes(operator)
    ) {
        return undefined;
    }
    const leftShape = inference.shapeOf(left);
    if (leftShape) {
        return inference.broadcastWith(leftShape, right);
    }
    const rightShape = inference.shapeOf(right);
    return rightShape ? inference.broadcastWith(rightShape, left) : undefined;
}

// Calls that take their sizes one by one, so also as `*x.shape`.
const starSizeCalls = new Set([
    'zeros', 'ones', 'empty', 'rand', 'randn', 'view', 'reshape', 'expand', 'new_empty', 'new_zeros', 'new_ones',
]);

// Methods that make a tensor of the sizes given, whatever the source's shape.
const newSizeMethods = new Set(['new_empty', 'new_zeros', 'new_ones', 'new_full']);

function callShape(node: CallNode, inference: ShapeInference): Shape | undefined {
    const callee = node.d.leftExpr;

    // A method of a tensor: x.sum(-1).
    if (callee.nodeType === ParseNodeType.MemberAccess && inference.isTensor(callee.d.leftExpr)) {
        const shape = inference.shapeOf(callee.d.leftExpr);
        const member = callee.d.member.d.value;
        const args = getArgs(node.d.args, 0, starSizeCalls.has(member));
        if (inference.isNumpyArray(callee.d.leftExpr)) {
            return args && numpyMethodShape(shape, member, args, inference);
        }
        if (!shape && args && (member === 'view' || member === 'reshape' || newSizeMethods.has(member))) {
            // All sizes given: the source's shape isn't needed (x.view(nwin, T)).
            return inference.method({ dims: [], sep: ', ' }, member, args);
        }
        return shape && args ? inference.method(shape, member, args) : undefined;
    }

    // einops: rearrange(x, "b t (nh hs) -> b nh t hs", nh=n_head).
    if (getCalleeFullName(node, inference) === 'einops.einops.rearrange') {
        const args = getArgs(node.d.args);
        const tensor = args ? getArg(args, 0, 'tensor') : undefined;
        const pattern = args ? inference.strOf(getArg(args, 1, 'pattern')) : undefined;
        const shape = tensor ? inference.shapeOf(tensor) : undefined;
        return args && pattern !== undefined && shape ? rearrangeShape(shape, pattern, args, inference, derivedDims(node)) : undefined;
    }

    // einops: einsum(q, k, "b nh t dh, b nh s dh -> b nh t s"), the pattern last.
    if (getCalleeFullName(node, inference) === 'einops.einops.einsum') {
        const args = getArgs(node.d.args);
        if (!args || args.keywords.size > 0 || args.positional.length < 2) {
            return undefined;
        }
        const pattern = inference.strOf(args.positional[args.positional.length - 1]);
        const shapes = args.positional.slice(0, -1).map((tensor) => inference.shapeOf(tensor));
        return pattern !== undefined ? einsumShape(shapes, pattern) : undefined;
    }

    const numpyCallee = getNumpyCallee(node, inference);
    if (numpyCallee) {
        return numpyCallShape(node, numpyCallee, inference);
    }

    // A torch function: torch.exp(x), F.softmax(x, -1), torch.cat([...]).
    const name = getTorchFunctionName(node, inference);
    if (!name) {
        return undefined;
    }
    const args = getArgs(node.d.args, 0, starSizeCalls.has(name));
    if (!args) {
        return undefined;
    }

    if (creationFunctions.has(name)) {
        return creationShape(name, args, inference);
    }
    if (name === 'cat' || name === 'concat' || name === 'concatenate' || name === 'stack') {
        return inference.joinShapes(name === 'stack' ? 'stack' : 'cat', args);
    }
    if (name === 'from_numpy') {
        // The array's shape: torch.from_numpy(rows).
        const array = getArg(args, 0, 'ndarray');
        return array ? inference.shapeOf(array) : undefined;
    }
    if (name === 'tensor' || name === 'as_tensor') {
        const data = getArg(args, 0, 'data');
        if (data && inference.isNumpyArray(data)) {
            return inference.shapeOf(data);
        }
        return data ? inference.literalDataShape(data, undefined) : undefined;
    }
    if (name === 'where') {
        const shapes = [0, 1, 2].map((index) => {
            const arg = getArg(args, index, ['condition', 'input', 'other'][index]);
            return arg && inference.isNumber(arg)
                ? { dims: [], sep: undefined }
                : arg
                ? inference.shapeOf(arg)
                : undefined;
        });
        return shapes.every((shape) => shape) ? broadcastShapes(shapes as Shape[]) : undefined;
    }

    const first = getArg(args, 0, 'input');
    const firstShape = first ? inference.shapeOf(first) : undefined;
    if (!firstShape) {
        return undefined;
    }
    if (likeFunctions.has(name)) {
        return firstShape;
    }
    if (name === 'scaled_dot_product_attention') {
        // [..., L, E] queries, [..., S, Ev] values: [..., L, Ev].
        const value = getArg(args, 2, 'value');
        const valueShape = value ? inference.shapeOf(value) : undefined;
        if (!valueShape || valueShape.dims.length === 0 || firstShape.dims.length === 0) {
            return firstShape;
        }
        return {
            dims: [...firstShape.dims.slice(0, -1), valueShape.dims[valueShape.dims.length - 1]],
            sep: firstShape.sep,
        };
    }
    if (elementwiseLosses.has(name) || classLosses.has(name)) {
        const reduction = args.keywords.get('reduction');
        const value = reduction ? inference.strOf(reduction) : 'mean';
        if (value === 'none') {
            return elementwiseLosses.has(name) ? firstShape : undefined;
        }
        return value === 'mean' || value === 'sum' ? { dims: [], sep: firstShape.sep } : undefined;
    }
    if (methodLikeFunctions.has(name)) {
        const rest = getArgs(node.d.args, 1);
        if (!rest) {
            return undefined;
        }
        if (first !== args.positional[0]) {
            // The tensor was passed by keyword (input=x): the rest are as written.
            rest.positional = args.positional;
        }
        return inference.method(firstShape, name, rest);
    }
    return undefined;
}

function getCalleeFullName(node: CallNode, inference: ShapeInference): string | undefined {
    const calleeType = inference.context.getType(node.d.leftExpr);
    const fn = isFunction(calleeType)
        ? calleeType
        : isOverloaded(calleeType)
        ? OverloadedType.getOverloads(calleeType)[0]
        : undefined;
    return fn?.shared.fullName;
}

// ---------------------------------------------------------------------------------------
// einops.rearrange. The pattern's names on the left take the input's dims, whatever their case
// (`b t e` on [B, T, E] is b = B); a group takes a dim that's the product of its parts, so one
// part not given as a keyword size is worked out from the others (`(three e)` on 3*E with three=3
// is E; `(nh hs)` on E with nh=n_head is E/nh). The right side is then written with those, a
// group as a product (nh*(E/nh) is E again).

type PatternItem = { kind: 'name'; name: string } | { kind: 'group'; parts: string[] } | { kind: 'ellipsis' };

function parsePatternSide(text: string): PatternItem[] | undefined {
    const items: PatternItem[] = [];
    const tokens = text.match(/\.\.\.|\(|\)|[A-Za-z_][A-Za-z0-9_]*|\d+|\S/g) ?? [];
    let group: string[] | undefined;
    for (const token of tokens) {
        if (token === '(') {
            if (group) {
                return undefined;
            }
            group = [];
        } else if (token === ')') {
            if (!group) {
                return undefined;
            }
            items.push({ kind: 'group', parts: group });
            group = undefined;
        } else if (token === '...') {
            if (group) {
                return undefined;
            }
            items.push({ kind: 'ellipsis' });
        } else if (/^([A-Za-z_][A-Za-z0-9_]*|\d+)$/.test(token)) {
            if (group) {
                group.push(token);
            } else {
                items.push(/^\d+$/.test(token) ? { kind: 'group', parts: [token] } : { kind: 'name', name: token });
            }
        } else {
            return undefined;
        }
    }
    return group ? undefined : items;
}

// The dim size divided by the product of the given sizes: factors cancel ([3*E] / 3 is E), or it's
// written as a division (E/nh).
function divideDim(dim: string, divisors: string[]): string {
    if (hasUnknownDim(dim) || divisors.some(hasUnknownDim)) {
        return unknownDim;
    }
    // Cancel the factors both have (3*E over 3 and nh leaves E over nh), then divide by the rest.
    const left = dimFactors(dim);
    const rest: string[] = [];
    for (const divisor of divisors.flatMap(dimFactors)) {
        const index = left.findIndex((factor) => sameDim(factor, divisor));
        if (index >= 0) {
            left.splice(index, 1);
        } else {
            rest.push(divisor);
        }
    }
    const numerator = productDim(left);
    if (rest.length === 0) {
        return numerator;
    }
    const wrap = (text: string) => (/^[A-Za-z0-9_.]+$/.test(text) ? text : `(${text})`);
    return `${wrap(numerator)}/${wrap(productDim(rest))}`;
}

// A product of sizes with divisions cancelled: nh and E/nh is E (and nh and hs, with hs = E/nh).
function multiplyDims(dims: string[], derived = new Map<string, string>()): string {
    if (dims.some(hasUnknownDim)) {
        return unknownDim;
    }
    const factors = dims.flatMap(dimFactors).map((factor) => derived.get(factor) ?? factor);
    for (let i = 0; i < factors.length; i++) {
        const parts = splitTopLevel(factors[i], (char) => char === '/');
        if (parts.length !== 2) {
            continue;
        }
        const [numerator, denominator] = parts.map((part) => (isOneGroup(part) ? part.slice(1, -1) : part));
        const others = factors.filter((_, index) => index !== i);
        const remaining = remainingDim(others, [denominator]);
        if (remaining !== undefined) {
            const left = remaining === '1' ? [] : [remaining];
            return multiplyDims([...left, numerator], derived);
        }
    }
    // Numbers fold into one, in front: 2*2*C is 4*C.
    const numbers = factors.filter((factor) => /^\d+$/.test(factor));
    if (numbers.length > 1) {
        const product = numbers.reduce((total, factor) => total * Number(factor), 1);
        return productDim([String(product), ...factors.filter((factor) => !/^\d+$/.test(factor))]);
    }
    return productDim(factors);
}

function rearrangeShape(
    shape: Shape,
    pattern: string,
    args: Args,
    inference: ShapeInference,
    derived: Map<string, string>
): Shape | undefined {
    const sides = pattern.split('->');
    if (sides.length !== 2) {
        return undefined;
    }
    const left = parsePatternSide(sides[0]);
    const right = parsePatternSide(sides[1]);
    if (!left || !right) {
        return undefined;
    }
    const given = new Map<string, string>();
    for (const [name, node] of args.keywords) {
        if (name === 'tensor' || name === 'pattern') {
            continue;
        }
        const size = inference.sizeText(node);
        if (size === undefined) {
            return undefined;
        }
        given.set(name, size);
    }

    const ellipsisCount = left.filter((item) => item.kind === 'ellipsis').length;
    if (ellipsisCount > 1 || left.length - ellipsisCount > shape.dims.length) {
        return undefined;
    }
    if (ellipsisCount === 0 && left.length !== shape.dims.length) {
        return undefined;
    }
    const bound = new Map<string, string>(given);
    let rest: string[] = [];
    let position = 0;
    for (const item of left) {
        if (item.kind === 'ellipsis') {
            const count = shape.dims.length - (left.length - 1);
            rest = shape.dims.slice(position, position + count);
            position += count;
            continue;
        }
        const dim = shape.dims[position++];
        if (item.kind === 'name') {
            bound.set(item.name, dim);
            continue;
        }
        const sizeOf = (part: string) => (/^\d+$/.test(part) ? part : bound.get(part));
        const unknown = item.parts.filter((part) => sizeOf(part) === undefined);
        if (unknown.length > 1) {
            return undefined;
        }
        if (unknown.length === 1) {
            const known = item.parts.filter((part) => part !== unknown[0]).map((part) => sizeOf(part)!);
            bound.set(unknown[0], known.length === 0 ? dim : nameDerivedDim(divideDim(dim, known), derived));
        }
    }

    const dims: string[] = [];
    for (const item of right) {
        if (item.kind === 'ellipsis') {
            if (ellipsisCount === 0) {
                return undefined;
            }
            dims.push(...rest);
        } else if (item.kind === 'name') {
            const dim = bound.get(item.name);
            if (dim === undefined) {
                return undefined;
            }
            dims.push(dim);
        } else {
            const sizes = item.parts.map((part) => (/^\d+$/.test(part) ? part : bound.get(part)));
            if (sizes.some((size) => size === undefined)) {
                return undefined;
            }
            dims.push(sizes.length === 0 ? '1' : nameDerivedDim(multiplyDims(sizes as string[], derived), derived));
        }
    }
    return { dims, sep: shape.sep };
}

// einops.einsum. Each input's names take its dims by position, whatever they're called
// (`b nh t dh` on [B, nh, T, dh]); a name in several inputs gets the dims together the way
// broadcasting does (1 or `_` against B is B), or the first input's dim when they disagree
// (E against n_embed is the same size written two ways). `...` is the inputs' leftover dims
// broadcast together. einops itself refuses groups, so they give no shape here either. An
// input without a shape binds nothing, so the result has one only if the others bind all its names.
function einsumShape(shapes: (Shape | undefined)[], pattern: string): Shape | undefined {
    const sides = pattern.split('->');
    if (sides.length !== 2) {
        return undefined;
    }
    const inputs = sides[0].split(',').map(parsePatternSide);
    const output = parsePatternSide(sides[1]);
    if (!output || inputs.length !== shapes.length || inputs.some((items) => !items)) {
        return undefined;
    }
    if ([...inputs, output].some((items) => items!.some((item) => item.kind === 'group'))) {
        return undefined;
    }

    const bound = new Map<string, string>();
    const rests: Shape[] = [];
    let ellipsis = false;
    for (let i = 0; i < shapes.length; i++) {
        const items = inputs[i]!;
        const shape = shapes[i];
        const ellipsisCount = items.filter((item) => item.kind === 'ellipsis').length;
        ellipsis ||= ellipsisCount > 0;
        if (!shape) {
            continue;
        }
        const named = items.length - ellipsisCount;
        if (ellipsisCount > 1 || (ellipsisCount === 0 ? named !== shape.dims.length : named > shape.dims.length)) {
            return undefined;
        }
        let position = 0;
        for (const item of items) {
            if (item.kind === 'ellipsis') {
                const count = shape.dims.length - named;
                rests.push({ dims: shape.dims.slice(position, position + count), sep: shape.sep });
                position += count;
            } else if (item.kind === 'name') {
                const dim = shape.dims[position++];
                const seen = bound.get(item.name);
                const joined = seen === undefined ? dim : broadcastShapes([{ dims: [seen], sep: undefined }, { dims: [dim], sep: undefined }])?.dims[0];
                bound.set(item.name, joined ?? seen!);
            }
        }
    }

    const dims: string[] = [];
    for (const item of output) {
        if (item.kind === 'ellipsis') {
            const rest = ellipsis && rests.length > 0 ? broadcastShapes(rests) : undefined;
            if (!rest) {
                return undefined;
            }
            dims.push(...rest.dims);
        } else if (item.kind === 'name') {
            const dim = bound.get(item.name);
            if (dim === undefined) {
                return undefined;
            }
            dims.push(dim);
        }
    }
    return { dims, sep: shapes.find((shape) => shape?.sep)?.sep ?? ', ' };
}

// The function's name when the callee is a function from torch (torch.exp, F.softmax).
function getTorchFunctionName(node: CallNode, inference: ShapeInference): string | undefined {
    const fullName = getCalleeFullName(node, inference);
    if (!fullName || !fullName.startsWith('torch.')) {
        return undefined;
    }
    return fullName.slice(fullName.lastIndexOf('.') + 1);
}

// ---------------------------------------------------------------------------------------
// numpy. Its functions and methods have torch's names but not always torch's rules: transpose
// takes a whole order, cumsum and repeat flatten without an axis, sizes come as one argument
// (np.zeros((n, T)), rng.normal(size=(n, T))). So they have their own tables here, and share
// only what works the same.

// A numpy scalar of this kind: 'generic' (any), 'integer'.
function isNumpyScalar(type: ClassType, kind: 'generic' | 'integer'): boolean {
    const names = kind === 'generic' ? ['numpy.generic'] : ['numpy.integer', 'numpy.signedinteger', 'numpy.unsignedinteger'];
    return type.shared.mro.some((mroClass) => isClass(mroClass) && names.includes(mroClass.shared.fullName));
}

interface NumpyCallee {
    module: 'numpy' | 'linalg' | 'random';
    name: string;
}

// np.zeros, np.linalg.norm, np.random.randn, rng.normal. Many aren't functions in numpy's stubs
// (np.exp is a ufunc object, np.zeros a protocol's instance), so the module they're read from counts.
function getNumpyCallee(node: CallNode, inference: ShapeInference): NumpyCallee | undefined {
    const callee = node.d.leftExpr;
    if (callee.nodeType === ParseNodeType.MemberAccess) {
        const name = callee.d.member.d.value;
        const owner = inference.context.getType(callee.d.leftExpr);
        if (isModule(owner)) {
            const module = owner.priv.moduleName;
            if (module === 'numpy') {
                return { module: 'numpy', name };
            }
            if (module === 'numpy.linalg') {
                return { module: 'linalg', name };
            }
            return module === 'numpy.random' ? { module: 'random', name } : undefined;
        }
        if (isClassInstance(owner) && owner.shared.fullName.startsWith('numpy.random.')) {
            return ['Generator', 'RandomState'].includes(owner.shared.name) ? { module: 'random', name } : undefined;
        }
        return undefined;
    }
    if (callee.nodeType !== ParseNodeType.Name) {
        return undefined;
    }
    // from numpy import zeros, exp
    const type = inference.context.getType(callee);
    const fullName = isClassInstance(type) ? type.shared.fullName : getCalleeFullName(node, inference);
    if (!fullName?.startsWith('numpy.') || (isClassInstance(type) && ClassType.isNumpyArray(type))) {
        return undefined;
    }
    const module = fullName.startsWith('numpy.linalg.')
        ? 'linalg'
        : fullName.startsWith('numpy.random.')
        ? 'random'
        : 'numpy';
    return { module, name: isClassInstance(type) ? callee.d.value : fullName.slice(fullName.lastIndexOf('.') + 1) };
}

// Element by element, on one array.
const numpyKeepShape = new Set([
    'abs', 'absolute', 'angle', 'arccos', 'arccosh', 'arcsin', 'arcsinh', 'arctan', 'arctanh', 'acos', 'acosh', 'asin',
    'asinh', 'atan', 'atanh', 'around', 'astype', 'bitwise_not', 'bitwise_invert', 'byteswap', 'cbrt', 'ceil', 'clip',
    'conj', 'conjugate', 'copy', 'cos', 'cosh', 'deg2rad', 'degrees', 'exp', 'exp2', 'expm1', 'fabs', 'fix', 'flip',
    'fliplr', 'flipud', 'floor', 'imag', 'invert', 'isfinite', 'isinf', 'isnan', 'isneginf', 'isposinf', 'isreal', 'log',
    'log10', 'log1p', 'log2', 'logical_not', 'nan_to_num', 'negative', 'positive', 'rad2deg', 'radians', 'real',
    'reciprocal', 'rint', 'roll', 'round', 'sign', 'signbit', 'sin', 'sinc', 'sinh', 'sqrt', 'square', 'tan', 'tanh',
    'tril', 'triu', 'trunc', 'ascontiguousarray', 'asfortranarray', 'isin', 'digitize', 'interp',
]);

// Element by element, on two arrays or numbers that broadcast.
const numpyBroadcast = new Set([
    'add', 'arctan2', 'atan2', 'bitwise_and', 'bitwise_or', 'bitwise_xor', 'copysign', 'divide', 'equal', 'float_power',
    'floor_divide', 'fmax', 'fmin', 'fmod', 'greater', 'greater_equal', 'heaviside', 'hypot', 'isclose', 'left_shift',
    'less', 'less_equal', 'logaddexp', 'logaddexp2', 'logical_and', 'logical_or', 'logical_xor', 'maximum', 'minimum',
    'mod', 'multiply', 'nextafter', 'not_equal', 'pow', 'power', 'remainder', 'right_shift', 'subtract', 'true_divide',
]);

// Reductions along axis, over everything without one.
const numpyReduce = new Set([
    'all', 'amax', 'amin', 'any', 'argmax', 'argmin', 'average', 'count_nonzero', 'max', 'mean', 'median', 'min',
    'nanargmax', 'nanargmin', 'nanmax', 'nanmean', 'nanmedian', 'nanmin', 'nanprod', 'nanstd', 'nansum', 'nanvar', 'prod',
    'ptp', 'std', 'sum', 'var',
]);

// Where `size` comes among the positional arguments of a random function.
const numpyRandomSizeIndex: Record<string, number | undefined> = {
    random: 0, random_sample: 0, ranf: 0, sample: 0, standard_normal: 0, standard_cauchy: 0, standard_exponential: 0,
    choice: 1, exponential: 1, poisson: 1, geometric: 1, rayleigh: 1, chisquare: 1, weibull: 1, pareto: 1, power: 1,
    standard_gamma: 1, standard_t: 1,
    normal: 2, uniform: 2, integers: 2, randint: 2, binomial: 2, beta: 2, gamma: 2, lognormal: 2, laplace: 2, gumbel: 2,
    logistic: 2, vonmises: 2, wald: 2, f: 2, negative_binomial: 2,
    triangular: 3, hypergeometric: 3,
};

// numpy's one size argument: an int or several, np.zeros(n) and np.zeros((n, T)).
function numpySizeShape(size: ExpressionNode | undefined, inference: ShapeInference): Shape | undefined {
    if (!size || inference.isNone(size)) {
        return undefined;
    }
    return inference.sizeDims(inference.sizesOf(size) ?? [size]);
}

function flattened(shape: Shape): Shape {
    return { dims: [multiplyDims(shape.dims)], sep: shape.sep };
}

// The arguments after the first, for np.f(a, ...) read as a.f(...).
function numpyRestArgs(args: Args, first: ExpressionNode): Args {
    return { ...args, positional: first === args.positional[0] ? args.positional.slice(1) : args.positional };
}

// a.method(...), or np.method(a, ...). `known`: undefined when the array's shape isn't.
function numpyMethodShape(
    known: Shape | undefined,
    name: string,
    args: Args,
    inference: ShapeInference
): Shape | undefined {
    if (name === 'reshape') {
        // All sizes given: the array's own shape isn't needed.
        return inference.method(known ?? { dims: [], sep: ', ' }, name, args);
    }
    if (!known) {
        return undefined;
    }
    const shape = known;
    const rank = shape.dims.length;
    const axisAt = (index: number, size = rank): number | undefined => {
        const axis = inference.intOf(getArg(args, index, 'axis'));
        return axis === undefined ? undefined : normalizeAxis(axis, size);
    };
    const hasAxis = (index: number) => {
        const axis = getArg(args, index, 'axis');
        return !!axis && !inference.isNone(axis);
    };

    if (numpyKeepShape.has(name)) {
        return shape;
    }
    if (numpyReduce.has(name)) {
        // The third positional on is `out` or `keepdims`, by function: not told apart.
        return args.positional.length > 2
            ? undefined
            : inference.reduce(shape, getArg(args, 0, 'axis'), inference.boolOf(args.keywords.get('keepdims'), false));
    }

    switch (name) {
        case 'flatten':
        case 'ravel':
            return flattened(shape);

        case 'cumsum':
        case 'cumprod':
        case 'nancumsum':
        case 'nancumprod':
            return hasAxis(0) ? shape : flattened(shape);

        case 'sort':
        case 'argsort':
        case 'partition':
        case 'argpartition': {
            // The last axis by default; axis=None flattens.
            const axis = getArg(args, name.endsWith('sort') ? 0 : 1, 'axis');
            return axis && inference.isNone(axis) ? flattened(shape) : shape;
        }

        case 'transpose':
        case 'permute_dims': {
            // a.transpose() reverses; a.transpose(2, 0, 1), a.transpose((2, 0, 1)) give the order.
            const axes = args.keywords.get('axes');
            const order = axes ? [axes] : args.positional;
            if (order.length === 0 || (order.length === 1 && inference.isNone(order[0]))) {
                return { dims: [...shape.dims].reverse(), sep: shape.sep };
            }
            return inference.method(shape, 'permute', { positional: order, keywords: new Map() });
        }

        case 'matrix_transpose':
        case 'swapaxes': {
            const a = name === 'swapaxes' ? inference.intOf(getArg(args, 0, 'axis1')) : -1;
            const b = name === 'swapaxes' ? inference.intOf(getArg(args, 1, 'axis2')) : -2;
            const from = normalizeAxis(a ?? NaN, rank);
            const to = normalizeAxis(b ?? NaN, rank);
            if (from === undefined || to === undefined) {
                return undefined;
            }
            const dims = [...shape.dims];
            [dims[from], dims[to]] = [dims[to], dims[from]];
            return { dims, sep: shape.sep };
        }

        case 'moveaxis': {
            const from = normalizeAxis(inference.intOf(getArg(args, 0, 'source')) ?? NaN, rank);
            const to = normalizeAxis(inference.intOf(getArg(args, 1, 'destination')) ?? NaN, rank);
            if (from === undefined || to === undefined) {
                return undefined;
            }
            const dims = [...shape.dims];
            dims.splice(to, 0, ...dims.splice(from, 1));
            return { dims, sep: shape.sep };
        }

        case 'expand_dims': {
            const axes = inference.intsOf(getArg(args, 0, 'axis'));
            const size = rank + (axes?.length ?? 0);
            const at = axes?.map((axis) => normalizeAxis(axis, size));
            if (!at || at.some((axis) => axis === undefined) || new Set(at).size !== at.length) {
                return undefined;
            }
            const rest = [...shape.dims];
            return {
                dims: Array.from({ length: size }, (_, i) => (at.includes(i) ? '1' : rest.shift()!)),
                sep: shape.sep,
            };
        }

        case 'squeeze': {
            const axis = getArg(args, 0, 'axis');
            const given = axis && !inference.isNone(axis) ? [axis] : [];
            return inference.method(shape, 'squeeze', { positional: given, keywords: new Map() });
        }

        case 'diagonal':
        case 'trace': {
            const keywords = new Map<string, ExpressionNode>();
            for (const [from, to] of [['offset', 'offset'], ['axis1', 'dim1'], ['axis2', 'dim2']]) {
                const arg = args.keywords.get(from);
                if (arg) {
                    keywords.set(to, arg);
                }
            }
            const diagonal = inference.method(shape, 'diagonal', { positional: args.positional.slice(0, 3), keywords });
            return name === 'trace' && diagonal ? { ...diagonal, dims: diagonal.dims.slice(0, -1) } : diagonal;
        }

        case 'repeat': {
            // Each item so many times: along an axis, or of the flattened array.
            const repeats = getArg(args, 0, 'repeats');
            const count = (repeats && inference.sizeText(repeats)) ?? unknownDim;
            if (!hasAxis(1)) {
                return { dims: [multiplyDims([count, ...shape.dims])], sep: shape.sep };
            }
            const axis = axisAt(1);
            return axis === undefined
                ? undefined
                : { dims: shape.dims.map((dim, i) => (i === axis ? multiplyDims([count, dim]) : dim)), sep: shape.sep };
        }

        case 'take': {
            const indices = getArg(args, 0, 'indices');
            const taken = indices && inference.dataShape(indices);
            if (!taken || !hasAxis(1)) {
                return taken;
            }
            const axis = axisAt(1);
            return axis === undefined
                ? undefined
                : { dims: [...shape.dims.slice(0, axis), ...taken.dims, ...shape.dims.slice(axis + 1)], sep: shape.sep };
        }

        case 'dot':
        case 'matmul': {
            const other = getArg(args, 0, 'b', 'x2');
            const otherShape = other && inference.shapeOf(other);
            // dot of more than 2 dims doesn't line up the batches as @ does.
            if (!otherShape || (name === 'dot' && otherShape.dims.length > 2)) {
                return undefined;
            }
            return matmulShapes(shape, otherShape);
        }

        case 'searchsorted': {
            const values = getArg(args, 0, 'v');
            return values && inference.dataShape(values);
        }
    }
    return undefined;
}

function numpyCreationShape(name: string, args: Args, inference: ShapeInference): Shape | undefined {
    switch (name) {
        case 'zeros':
        case 'ones':
        case 'empty':
        case 'full':
            return numpySizeShape(getArg(args, 0, 'shape'), inference);

        case 'linspace':
        case 'logspace':
        case 'geomspace': {
            const num = getArg(args, 2, 'num');
            const starts = [getArg(args, 0, 'start'), getArg(args, 1, 'stop')];
            if (starts.some((start) => !start || !inference.isNumber(start))) {
                return undefined;
            }
            return num ? inference.sizeDims([num]) : { dims: ['50'], sep: undefined };
        }

        case 'eye':
        case 'identity': {
            const n = getArg(args, 0, name === 'eye' ? 'N' : 'n');
            const m = name === 'eye' ? getArg(args, 1, 'M') : undefined;
            return n ? inference.sizeDims([n, m && !inference.isNone(m) ? m : n]) : undefined;
        }

        case 'arange': {
            // arange(stop), arange(start, stop[, step]); the dtype may be a fourth.
            const [first, second, third] = args.positional;
            const stop = second ?? args.keywords.get('stop') ?? first;
            const start = stop === first ? args.keywords.get('start') : first ?? args.keywords.get('start');
            const step = third ?? args.keywords.get('step');
            if (!stop) {
                return undefined;
            }
            if (step) {
                const numbers = [start ? inference.intOf(start) : 0, inference.intOf(stop), inference.intOf(step)];
                if (numbers.some((number) => number === undefined) || numbers[2] === 0) {
                    return undefined;
                }
                const [from, to, by] = numbers as number[];
                return { dims: [String(Math.max(0, Math.ceil((to - from) / by)))], sep: undefined };
            }
            const end = inference.sizeText(stop);
            const from = start ? inference.sizeText(start) : '0';
            if (end === undefined || from === undefined) {
                return undefined;
            }
            return { dims: [from === '0' ? end : subtractDim(end, from)], sep: undefined };
        }
    }
    return undefined;
}

const numpyCreation = new Set([
    'zeros', 'ones', 'empty', 'full', 'linspace', 'logspace', 'geomspace', 'eye', 'identity', 'arange',
]);

function numpyRandomShape(name: string, node: CallNode, inference: ShapeInference): Shape | undefined {
    if (name === 'rand' || name === 'randn') {
        // Sizes one by one: np.random.randn(n, T).
        const args = getArgs(node.d.args, 0, /* takeUnpacked */ true);
        return args && args.positional.length > 0 ? inference.sizeDims(inference.sizeArgs(args)) : undefined;
    }
    const args = getArgs(node.d.args);
    if (!args) {
        return undefined;
    }
    const first = getArg(args, 0, 'x', 'a');
    if (name === 'permutation' || name === 'permuted') {
        // Of an int: that many indices. Of an array: its rows, shuffled.
        return first && (inference.shapeOf(first) ?? inference.sizeDims([first]));
    }
    const index = Object.prototype.hasOwnProperty.call(numpyRandomSizeIndex, name)
        ? numpyRandomSizeIndex[name]
        : undefined;
    if (index === undefined) {
        return undefined;
    }
    const drawn = numpySizeShape(getArg(args, index, 'size'), inference);
    const rows = name === 'choice' && first ? inference.shapeOf(first) : undefined;
    if (!drawn || !rows || rows.dims.length <= 1) {
        return drawn;
    }
    // Rows of an array: [k] of [n, T] is [k, T].
    return args.keywords.has('axis') ? undefined : { dims: [...drawn.dims, ...rows.dims.slice(1)], sep: rows.sep };
}

function numpyCallShape(node: CallNode, callee: NumpyCallee, inference: ShapeInference): Shape | undefined {
    const { module, name } = callee;
    if (module === 'random') {
        return numpyRandomShape(name, node, inference);
    }
    const args = getArgs(node.d.args);
    if (!args) {
        return undefined;
    }

    if (module === 'linalg') {
        const matrix = getArg(args, 0, 'x', 'a');
        const shape = matrix && inference.shapeOf(matrix);
        if (!shape) {
            return undefined;
        }
        switch (name) {
            case 'norm':
                return inference.reduce(
                    shape,
                    getArg(args, 2, 'axis'),
                    inference.boolOf(getArg(args, 3, 'keepdims'), false)
                );
            case 'inv':
                return shape;
            case 'det':
                return { dims: shape.dims.slice(0, -2), sep: shape.sep };
        }
        return undefined;
    }

    if (numpyCreation.has(name)) {
        return numpyCreationShape(name, args, inference);
    }
    if (['array', 'asarray', 'asanyarray'].includes(name)) {
        const data = getArg(args, 0, 'object', 'a');
        return data && !args.keywords.has('ndmin') ? inference.dataShape(data) : undefined;
    }
    if (['concatenate', 'concat', 'stack', 'vstack', 'hstack', 'dstack', 'column_stack'].includes(name)) {
        return numpyJoinShape(name, args, inference);
    }
    if (name === 'where' || numpyBroadcast.has(name)) {
        const count = name === 'where' ? 3 : 2;
        const operands = args.positional.slice(0, count);
        const shapes = operands.map((operand) => inference.dataShape(operand));
        return operands.length === count && shapes.every((shape) => shape)
            ? broadcastShapes(shapes as Shape[])
            : undefined;
    }
    if (name === 'einsum') {
        // 'ij,jk->ik': one letter a dim, where einops has names with spaces.
        const pattern = args.positional.length > 1 ? inference.strOf(args.positional[0]) : undefined;
        const spaced = pattern?.replace(/\s+/g, '').replace(/\.\.\.|->|,|[A-Za-z]/g, (part) => ` ${part} `);
        return spaced === undefined
            ? undefined
            : einsumShape(args.positional.slice(1).map((operand) => inference.shapeOf(operand)), spaced);
    }

    const first = getArg(args, 0, 'a', 'x', 'x1', 'arr', 'array', 'm', 'ary', 'A', 'v', 'element', 'prototype');
    const shape = first && inference.shapeOf(first);
    if (!first) {
        return undefined;
    }
    const rest = numpyRestArgs(args, first);
    const rank = shape?.dims.length ?? 0;

    switch (name) {
        case 'zeros_like':
        case 'ones_like':
        case 'empty_like':
        case 'full_like': {
            const size = args.keywords.get('shape');
            return size && !inference.isNone(size) ? numpySizeShape(size, inference) : inference.dataShape(first);
        }

        case 'broadcast_to':
            return numpySizeShape(getArg(rest, 0, 'shape'), inference);

        case 'tile': {
            // The whole array so many times along each axis, lined up from the right.
            const reps = getArg(rest, 0, 'reps');
            const counts = reps && (inference.sizesOf(reps) ?? [reps]).map((count) => inference.sizeText(count));
            if (!shape || !counts || counts.some((count) => count === undefined)) {
                return undefined;
            }
            const size = Math.max(rank, counts.length);
            return {
                dims: Array.from({ length: size }, (_, i) =>
                    multiplyDims([counts[i - size + counts.length] ?? '1', shape.dims[i - size + rank] ?? '1'])
                ),
                sep: shape.sep,
            };
        }

        case 'unique':
            // With return_index and the like it's a tuple, which takes no shape.
            return args.keywords.has('axis') || !shape ? undefined : { dims: [unknownDim], sep: shape.sep };

        case 'flatnonzero':
            return { dims: [unknownDim], sep: shape?.sep };

        case 'argwhere':
            return shape && { dims: [unknownDim, String(rank)], sep: shape.sep };
    }
    if (!shape) {
        return numpyMethodShape(undefined, name, rest, inference);
    }

    switch (name) {
        case 'diff': {
            const nArg = getArg(rest, 0, 'n');
            const axisArg = getArg(rest, 1, 'axis');
            const n = nArg ? inference.intOf(nArg) : 1;
            const axis = normalizeAxis(axisArg ? inference.intOf(axisArg) ?? NaN : -1, rank);
            if (n === undefined || axis === undefined || rest.keywords.has('prepend') || rest.keywords.has('append')) {
                return undefined;
            }
            return {
                dims: shape.dims.map((dim, i) => (i === axis ? subtractDim(dim, String(n)) : dim)),
                sep: shape.sep,
            };
        }

        case 'pad': {
            const widths = numpyPadWidths(getArg(rest, 0, 'pad_width'), rank, inference);
            return widths && { dims: shape.dims.map((dim, i) => addDims([dim, String(widths[i])])), sep: shape.sep };
        }

        case 'diag': {
            if (rest.positional.length > 0 || rest.keywords.size > 0) {
                return undefined;
            }
            return rank === 1
                ? { dims: [shape.dims[0], shape.dims[0]], sep: shape.sep }
                : rank === 2
                ? inference.method(shape, 'diagonal', { positional: [], keywords: new Map() })
                : undefined;
        }

        case 'outer': {
            const other = getArg(rest, 0, 'b');
            const otherShape = other && inference.shapeOf(other);
            return otherShape && { dims: [flattened(shape).dims[0], flattened(otherShape).dims[0]], sep: shape.sep };
        }

        case 'take_along_axis': {
            const indices = getArg(rest, 0, 'indices');
            return indices && inference.shapeOf(indices);
        }

        case 'percentile':
        case 'quantile':
        case 'nanpercentile':
        case 'nanquantile': {
            // One q: a reduction. Several put their own dim first.
            const q = getArg(rest, 0, 'q');
            const drawn = q && inference.dataShape(q);
            const left = inference.reduce(
                shape,
                getArg(rest, 1, 'axis'),
                inference.boolOf(rest.keywords.get('keepdims'), false)
            );
            return drawn && left && { dims: [...drawn.dims, ...left.dims], sep: shape.sep };
        }

        // These flatten nothing and take no axis of their own as methods: only a.f() has them.
        case 'flatten':
            return undefined;
    }
    return numpyMethodShape(shape, name, rest, inference);
}

// np.pad's total padding per axis, from numbers: 1, (before, after), ((b, a), (b, a)).
function numpyPadWidths(
    node: ExpressionNode | undefined,
    rank: number,
    inference: ShapeInference
): number[] | undefined {
    const ints = inference.intsOf(node);
    if (ints) {
        const total = ints.length === 1 ? 2 * ints[0] : ints.length === 2 ? ints[0] + ints[1] : undefined;
        return total === undefined ? undefined : Array.from({ length: rank }, () => total);
    }
    if (!node || !isSizeDisplay(node)) {
        return undefined;
    }
    const pairs = node.d.items.map((item) => (isSizeDisplay(item) ? inference.intsOf(item) : undefined));
    if (pairs.length !== rank || pairs.some((pair) => pair?.length !== 2)) {
        return undefined;
    }
    return pairs.map((pair) => pair![0] + pair![1]);
}

function numpyJoinShape(name: string, args: Args, inference: ShapeInference): Shape | undefined {
    if (name === 'stack') {
        return inference.joinShapes('stack', args);
    }
    if (name === 'concatenate' || name === 'concat') {
        return inference.joinShapes('cat', args);
    }
    // vstack and friends: the axis depends on how many dims the parts have.
    const rank = inference.joinedRank(getArg(args, 0, 'tup'));
    if (rank === undefined || rank === 0) {
        return undefined;
    }
    switch (name) {
        case 'vstack':
            return inference.joinShapes(rank === 1 ? 'stack' : 'cat', { ...args, joinAxis: 0 });
        case 'hstack':
            return inference.joinShapes('cat', { ...args, joinAxis: rank === 1 ? 0 : 1 });
        case 'column_stack':
            return inference.joinShapes(rank === 1 ? 'stack' : 'cat', { ...args, joinAxis: 1 });
        case 'dstack':
            return rank < 2 ? undefined : inference.joinShapes(rank === 2 ? 'stack' : 'cat', { ...args, joinAxis: 2 });
    }
    return undefined;
}

// What numpy's stubs type too loosely when the shape says more: a.shape's sizes are ints, and
// a[0], np.matmul, np.dot and np.einsum (Any) are arrays when dims are left. Undefined: nothing
// to add.
function numpyResultType(node: ExpressionNode, resultType: Type, context: ShapeInferenceContext): Type | undefined {
    if (node.nodeType === ParseNodeType.MemberAccess) {
        if (
            node.d.member.d.value !== 'shape' ||
            !isClassInstance(resultType) ||
            !isTupleClass(resultType) ||
            !resultType.priv.tupleTypeArgs?.some((arg) => isAnyOrUnknown(arg.type))
        ) {
            return undefined;
        }
        const array = context.getType(node.d.leftExpr);
        const int = context.getIntType?.();
        if (!int || !isClassInstance(array) || !ClassType.isNumpyArray(array) || array.priv.tensorShape === undefined) {
            return undefined;
        }
        return specializeTupleClass(resultType, [{ type: int, isUnbounded: true }]);
    }

    const inference = new ShapeInference(context);
    if (node.nodeType === ParseNodeType.Call && isClassInstance(resultType) && ClassType.isBuiltIn(resultType, 'list')) {
        return numpyListType(node, resultType, inference);
    }
    if (!isAnyOrUnknown(resultType)) {
        return undefined;
    }
    // a == 0, a != b: Any in numpy's stubs (for object's sake), where a > 0 is an array of bools.
    if (
        node.nodeType === ParseNodeType.BinaryOperation &&
        (node.d.operator === OperatorType.Equals || node.d.operator === OperatorType.NotEquals) &&
        inference.isNumpyArray(node.d.leftExpr)
    ) {
        const compared = context.getOrderedComparisonType?.(node.d.leftExpr, node.d.rightExpr);
        if (!compared || !isClassInstance(compared) || !ClassType.isNumpyArray(compared)) {
            return undefined;
        }
        const shape = inferShape(node, inference);
        return ClassType.cloneForTensorShape(compared, shape && formatShape(shape));
    }
    let operands: ExpressionNode[];
    if (node.nodeType === ParseNodeType.Index) {
        operands = [node.d.leftExpr];
    } else if (node.nodeType === ParseNodeType.Call) {
        const callee = getNumpyCallee(node, inference);
        const isDotMethod =
            !callee &&
            node.d.leftExpr.nodeType === ParseNodeType.MemberAccess &&
            node.d.leftExpr.d.member.d.value === 'dot';
        if (!isDotMethod && !(callee?.module === 'numpy' && ['matmul', 'dot', 'einsum'].includes(callee.name))) {
            return undefined;
        }
        operands = node.d.args.map((arg) => arg.d.valueExpr);
        if (isDotMethod && node.d.leftExpr.nodeType === ParseNodeType.MemberAccess) {
            operands.unshift(node.d.leftExpr.d.leftExpr);
        }
        operands = operands.filter((operand) => inference.strOf(operand) === undefined);
    } else {
        return undefined;
    }
    const arrays = operands.map((operand) => context.getType(operand));
    const source = arrays[0];
    if (!source || !isClassInstance(source) || source.shared.fullName !== 'numpy.ndarray') {
        return undefined;
    }
    if (arrays.some((array) => !isClassInstance(array) || !ClassType.isNumpyArray(array))) {
        return undefined;
    }
    // Different dtypes: which one comes out isn't worked out.
    const dtype = ClassType.numpyDtypeName(source);
    const isSameDtype = arrays.every((array) => ClassType.numpyDtypeName(array as ClassType) === dtype);
    let shape: Shape | undefined;
    try {
        shape = inferShape(node, inference);
    } catch {
        shape = undefined;
    }
    // No dims left: a number, not an array.
    const text = shape && shape.dims.length > 0 && !shape.dims.includes('...') ? formatShape(shape) : undefined;
    return text === undefined ? undefined : numpyArrayOf(source, text, isSameDtype);
}

// A numpy function's list of arrays: np.split(a, 2) gives halves, [n, T] is [n/2, T]. The others'
// arrays have no shape (a generic one's would be its argument's).
function numpyListType(node: CallNode, resultType: ClassType, inference: ShapeInference): Type | undefined {
    const element = resultType.priv.typeArgs?.[0];
    if (!element || !isClassInstance(element) || !ClassType.isNumpyArray(element)) {
        return undefined;
    }
    const callee = getNumpyCallee(node, inference);
    if (!callee) {
        return undefined;
    }
    const args = getArgs(node.d.args);
    const array = args && getArg(args, 0, 'ary');
    const shape = array && inference.shapeOf(array);
    const count = args && inference.intOf(getArg(args, 1, 'indices_or_sections'));
    const axisArg = args && getArg(args, 2, 'axis');
    const axis = shape && normalizeAxis(axisArg ? inference.intOf(axisArg) ?? NaN : 0, shape.dims.length);
    let part: string | undefined;
    if (callee.name === 'split' && shape && count && count > 0 && axis !== undefined) {
        const size = splitDim(shape.dims[axis], String(count));
        const dims = shape.dims.map((dim, i) => (i === axis ? size : dim));
        part = size === undefined ? undefined : formatShape({ dims: dims as string[], sep: shape.sep });
    }
    return ClassType.specialize(
        resultType,
        [ClassType.cloneForTensorShape(element, part)],
        /* isTypeArgExplicit */ true
    );
}

// An array with another shape, of this one's dtype (or of one that isn't known).
function numpyArrayOf(source: ClassType, shape: string, keepsDtype = true): ClassType {
    const [sizes, dtype] = source.priv.typeArgs ?? [];
    let result = source;
    if (sizes && dtype && isClassInstance(sizes) && isTupleClass(sizes)) {
        const anySizes = specializeTupleClass(sizes, [{ type: AnyType.create(), isUnbounded: true }]);
        result = ClassType.specialize(
            source,
            [anySizes, keepsDtype ? dtype : AnyType.create()],
            /* isTypeArgExplicit */ true
        );
    }
    // A dtype a comment gave comes along with the type arguments' one.
    return ClassType.cloneForTensorDtype(
        ClassType.cloneForTensorShape(result, shape),
        keepsDtype ? source.priv.tensorDtype : undefined
    );
}

// What iterating a numpy array with a shape gives: [n, T] gives arrays of [T] (numpy's stubs say
// Any). Undefined for one dim, whose items are numbers.
export function getNumpyIteratedType(type: Type): Type | undefined {
    if (!isClassInstance(type) || type.shared.fullName !== 'numpy.ndarray' || type.priv.tensorShape === undefined) {
        return undefined;
    }
    const dims = parseShape(type.priv.tensorShape)?.dims;
    const row = getIteratedTensorShape(type.priv.tensorShape);
    if (!dims || dims.length < 2 || dims.includes('...') || row === undefined) {
        return undefined;
    }
    return numpyArrayOf(type, row);
}

// The shape markers (`x = ...  # [?]`) of a file, each with the text the editor shows in
// place of the `?` (at `offset`): the shape of what's assigned (`B, T, 1`), `?` where it
// isn't known, or one shape per name of a tuple target (`B, T], [B, T, 1`; once when
// they're all the same).
export interface ShapeMarker {
    offset: number;
    text: string;

    // Shown before the `[` and after the `]`: `L * [` and `]` for `L * [[B, T]]`, `(` and `)`
    // for a tuple, a dtype before a tensor's bracket.
    prefix?: string;
    suffix?: string;
}

// A tensor's shape with its dtype, as a comment writes them: `[B, T]`, `bool[T, T]`, `np.uint8[B, T]`.
interface TensorText {
    shape: string;
    dtype?: string | undefined;
    numpy?: boolean | undefined;
}

// While markers are written, the project's shape style, so a marker shows what the hover shows.
let markerSeparator: ShapeSeparator | undefined;

function tensorTextOf(type: Type | undefined): TensorText | undefined {
    if (!type || !isClassInstance(type) || type.priv.tensorShape === undefined) {
        return undefined;
    }
    const shape = markerSeparator ? restyleShape(type.priv.tensorShape, markerSeparator) : type.priv.tensorShape;
    const dtype = ClassType.arrayDtype(type);
    // One a comment can't write (str, datetime64) is left out.
    return ClassType.isNumpyArray(type)
        ? { shape, dtype: dtype! in numpyToTorchDtype ? dtype : undefined, numpy: true }
        : { shape, dtype };
}

function writeTensorText(text: TensorText | undefined): string {
    return text ? ShapeComment.write({ kind: 'tensor', ...text }) : '[?]';
}

const dictClassNames = ['dict', 'Mapping', 'MutableMapping', 'defaultdict', 'OrderedDict'];

// A value's type as a comment would write it: `[B, T]` a tensor, `[[B, T]]` a list (`L * [[B, T]]`
// with a count), `{str: [B, T]}` a dict; a tuple at the top (depth 0) `[B], [T]` or `each [B, T]`
// (also one of any length), inside another spec `([B], [T])`. Undefined when there are no shapes
// in it.
function specTextOf(type: Type | undefined, depth = 0): string | undefined {
    if (!type || depth > 6 || !isClassInstance(type)) {
        return undefined;
    }
    if (ClassType.isShapedArray(type)) {
        const text = tensorTextOf(type);
        return text ? writeTensorText(text) : undefined;
    }
    if (isTupleClass(type) && type.priv.tupleTypeArgs) {
        const args = type.priv.tupleTypeArgs;
        if (args.length === 1 && args[0].isUnbounded) {
            const element = specTextOf(args[0].type, depth + 1);
            return element && depth === 0 ? `each ${element}` : undefined;
        }
        if (args.length === 0 || args.some((arg) => arg.isUnbounded)) {
            return undefined;
        }
        const items = args.map((arg) => specTextOf(arg.type, depth + 1));
        if (items.some((item) => item === undefined)) {
            return undefined;
        }
        if (items.length === 1) {
            return `(${items[0]},)`;
        }
        if (depth > 0) {
            return `(${items.join(', ')})`;
        }
        return items.every((item) => item === items[0]) ? `each ${items[0]}` : items.join(', ');
    }
    const typeArgs = type.priv.typeArgs;
    if (!typeArgs || typeArgs.length === 0) {
        return undefined;
    }
    if (dictClassNames.some((name) => ClassType.isBuiltIn(type, name)) && typeArgs.length >= 2) {
        const value = specTextOf(typeArgs[1], depth + 1);
        const key = isClassInstance(typeArgs[0]) ? typeArgs[0].shared.name : 'str';
        return value && `{${key}: ${value}}`;
    }
    const element = specTextOf(typeArgs[0], depth + 1);
    if (!element) {
        return undefined;
    }
    const count = type.priv.torchModuleListLength;
    return count !== undefined ? `${count} * [${element}]` : `[${element}]`;
}

// A marker for these values (one per name, or one): the text between the marker's brackets
// and what goes around them. [B, T] is `B, T`; [[B, T]] is `[B, T]`; L * [[B, T]] is `[B, T]`
// after `L * [`... and `]`. Names that share a value's spec take it once.
function markerFor(offset: number, texts: (string | undefined)[]): ShapeMarker {
    if (texts.length === 0 || texts.every((text) => text === undefined)) {
        return { offset, text: '?' };
    }
    const same = texts.length > 1 && texts[0] !== undefined && texts.every((text) => text === texts[0]);
    const written = same ? `each ${texts[0]}` : texts.map((text) => text ?? '[?]').join(', ');
    const open = written.indexOf('[');
    const close = written.lastIndexOf(']');
    const prefix = written.slice(0, open);
    const suffix = written.slice(close + 1);
    return {
        offset,
        text: written.slice(open + 1, close),
        ...(prefix ? { prefix } : {}),
        ...(suffix ? { suffix } : {}),
    };
}

// The texts for a value: one per element of a tuple written out (`return x, y`), else one.
function valueTexts(expr: ExpressionNode, type: Type | undefined): (string | undefined)[] {
    if (expr.nodeType === ParseNodeType.Tuple && type && isClassInstance(type) && isTupleClass(type) && type.priv.tupleTypeArgs) {
        return type.priv.tupleTypeArgs.map((arg) => specTextOf(arg.type, 1));
    }
    return [specTextOf(type)];
}

// In the project's shape style (`shapeSeparator`); without one, no markers.
export function getShapeMarkers(
    parseTree: ModuleNode,
    getType: (node: ExpressionNode) => Type | undefined,
    separator: ShapeSeparator | undefined
): ShapeMarker[] {
    if (!separator) {
        return [];
    }
    markerSeparator = separator;
    try {
        return getShapeMarkersInStyle(parseTree, getType);
    } finally {
        markerSeparator = undefined;
    }
}

function getShapeMarkersInStyle(parseTree: ModuleNode, getType: (node: ExpressionNode) => Type | undefined): ShapeMarker[] {
    const markers: ShapeMarker[] = [];

    const visit = (node: ParseNode) => {
        // `# out: [?]` or `) -> Tensor:  # [?]`: the shapes the function's returns give.
        let returnMarkerOffset: number | undefined;
        if (node.nodeType === ParseNodeType.Function && node.d.returnShapeComment) {
            if (isShapeMarker(node.d.returnShapeComment)) {
                returnMarkerOffset = node.d.returnShapeComment.closeBracketOffset - 1;
            }
        } else if (node.nodeType === ParseNodeType.Function && node.d.outLine) {
            const outLine = node.d.outLine;
            const index = outLine.text.search(/\[\s*\?\s*\]/);
            // Names may come first, as in a written `out: x, y [B, T]`: `out: x, y [?]`.
            if (index >= 0 && !/[\[\]]/.test(outLine.text.slice(0, index))) {
                returnMarkerOffset = outLine.shapeStart + outLine.text.indexOf('?', index);
            }
        }
        if (node.nodeType === ParseNodeType.Function && returnMarkerOffset !== undefined) {
            const shapes = getReturnShapes(node, getType);
            if (!shapes || shapes.some((shape) => shape === undefined)) {
                markers.push({ offset: returnMarkerOffset, text: '?' });
            } else {
                markers.push(markerFor(returnMarkerOffset, shapes.map((shape) => writeTensorText(shape))));
            }
        }
        // `return x  # [?]`: the returned value's shape, one per element of a returned tuple.
        if (node.nodeType === ParseNodeType.Return && node.d.expr && node.d.shapeComment && isShapeMarker(node.d.shapeComment)) {
            const offset = node.d.shapeComment.closeBracketOffset - 1;
            markers.push(markerFor(offset, valueTexts(node.d.expr, getType(node.d.expr))));
        }
        // `stack=torch.stack(parts),  # [?]`: the argument's shape (or a dict entry's).
        if (isCommentedValue(node) && node.d.shapeComment && isShapeMarker(node.d.shapeComment)) {
            const offset = node.d.shapeComment.closeBracketOffset - 1;
            markers.push(markerFor(offset, [specTextOf(getType(node.d.valueExpr))]));
        }
        if (node.nodeType === ParseNodeType.Assignment && node.d.shapeComment && isShapeMarker(node.d.shapeComment)) {
            const targets: ExpressionNode[] = [];
            collectTargets(node.d.leftExpr, targets);
            const texts = targets.map((target) => specTextOf(getType(target), targets.length > 1 ? 1 : 0));
            const offset = node.d.shapeComment.closeBracketOffset - 1;
            markers.push(markerFor(offset, texts));
        }
        getChildNodes(node).forEach((child) => child && visit(child));
    };
    visit(parseTree);

    return markers;
}

// A trailing shape comment the fork would have worked out anyway: what the right side gives
// without it has the same dims (spaces or commas aside), for each name of the target. A tuple
// target is compared name by name when the right side is a tuple of the same length.
export interface RedundantShapeComment {
    start: number;
    end: number;

    // The comment as written: `[B, T]`, `[[B, T]]` or `[B, T+1], [B, T]`.
    shape: string;
}

// Whether a written spec says no more than the worked-out value's (given as its text).
function specAgrees(written: ShapeSpec, inferredText: string | undefined): boolean {
    const parsed = inferredText !== undefined ? ShapeComment.parse(inferredText) : undefined;
    const inferred = parsed && !parsed.each ? parsed.specs : undefined;
    return !!inferred && inferred.length === 1 && specsAgree(written, inferred[0]);
}

function specsAgree(written: ShapeSpec, inferred: ShapeSpec): boolean {
    switch (written.kind) {
        case 'tensor':
            return inferred.kind === 'tensor' && writtenAgrees(written, inferred);
        case 'list':
            return (
                inferred.kind === 'list' &&
                (written.count === undefined || written.count === inferred.count) &&
                specsAgree(written.element, inferred.element)
            );
        case 'dict':
            return inferred.kind === 'dict' && specsAgree(written.value, inferred.value);
        case 'tuple':
            if (inferred.kind !== 'tuple') {
                return false;
            }
            return (
                written.items.length === inferred.items.length &&
                written.items.every((item, index) => specsAgree(item, inferred.items[index]))
            );
        case 'signature':
            return false;
    }
}

// A written shape comment and what the fork works out, without it, for each value it describes:
// the specs one per value (`each` spread), the worked-out values as comment text (undefined where
// nothing is known). The redundant check and the shape checks (getShapeCommentChecks) share it.
interface CommentPair {
    // The comment's `#` (an `out:` line's start) and the end of its last bracket.
    start: number;
    end: number;

    // Where the written specs start, when known without the file's text (an `out:` line).
    shapeStart?: number | undefined;

    comment: { specs: ShapeSpec[]; each?: boolean | undefined };
    written: ShapeSpec[];
    inferred: (string | undefined)[];

    // Names in the inferred shapes that a call left free (see callFreeNames).
    freeNames?: Set<string> | undefined;

    // Names in the inferred shapes that a call gave a number for (see callNumbers).
    numbers?: Map<string, string> | undefined;
}

function pairAgrees(pair: CommentPair | undefined): pair is CommentPair {
    return !!pair && pair.written.every((spec, index) => specAgrees(spec, pair.inferred[index]));
}

function redundantFromPair(pair: CommentPair | undefined): RedundantShapeComment | undefined {
    return pairAgrees(pair) ? { start: pair.start, end: pair.end, shape: ShapeComment.writeSpecs(pair.comment) } : undefined;
}

export function getRedundantShapeComment(
    node: AssignmentNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment | undefined {
    return redundantFromPair(assignmentPair(node, getType));
}

function assignmentPair(
    node: AssignmentNode,
    getType: (node: ExpressionNode) => Type | undefined
): CommentPair | undefined {
    const comment = node.d.shapeComment;
    if (
        !comment ||
        comment.signature ||
        isShapeMarker(comment) ||
        comment.commentStart === undefined ||
        comment.commentEnd === undefined
    ) {
        return undefined;
    }
    // `acts: dict[str, Tensor] = {}  # {str: [B, T, E]}`: a display's type comes from the
    // declared type, which has the comment in it, so it can't show the comment is redundant.
    const displays = [
        ParseNodeType.List,
        ParseNodeType.Dictionary,
        ParseNodeType.Set,
        ParseNodeType.Comprehension,
    ];
    if (node.d.leftExpr.nodeType === ParseNodeType.TypeAnnotation && displays.includes(node.d.rightExpr.nodeType)) {
        return undefined;
    }
    const targets: ExpressionNode[] = [];
    collectTargets(node.d.leftExpr, targets);

    let inferred: (string | undefined)[];
    if (targets.length === 1) {
        if (comment.specs.length !== 1 || comment.each) {
            return undefined;
        }
        inferred = [specTextOf(getType(node.d.rightExpr))];
    } else {
        const right = node.d.rightExpr;
        const left = unwrapTarget(node.d.leftExpr);
        if (left.nodeType !== ParseNodeType.Tuple || left.d.items.length !== targets.length) {
            return undefined;
        }
        if (!comment.each && comment.specs.length !== targets.length) {
            return undefined;
        }
        if (right.nodeType === ParseNodeType.Tuple) {
            if (right.d.items.length !== targets.length) {
                return undefined;
            }
            inferred = right.d.items.map((item) => specTextOf(getType(item), 1));
        } else {
            // Unpacking something else (a generator, a tensor, a tuple-typed value): its elements.
            const texts = elementTexts(getType(right), targets.length);
            if (!texts) {
                return undefined;
            }
            inferred = texts;
        }
    }
    const written = comment.each ? inferred.map(() => comment.specs[0]) : comment.specs;
    const right = node.d.rightExpr;
    const freeNames = right.nodeType === ParseNodeType.Call ? callFreeNames.get(right) : undefined;
    const numbers = callNumbers.get(right);
    return { start: comment.commentStart, end: comment.commentEnd, comment, written, inferred, freeNames, numbers };
}

// A return's trailing shape comment the fork works out anyway (`return self.lm_head(h)  # [B, T, V]`).
// The comment applies only to the function's return type, so the expression's own type is the
// worked-out one; `return x, y  # [S1], [S2]` (or `each [S]`) compares element by element.
export function getRedundantReturnComment(
    node: ReturnNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment | undefined {
    return redundantFromPair(returnPair(node, getType));
}

function returnPair(node: ReturnNode, getType: (node: ExpressionNode) => Type | undefined): CommentPair | undefined {
    const comment = node.d.shapeComment;
    const expr = node.d.expr;
    if (
        !expr ||
        !comment ||
        comment.signature ||
        isShapeMarker(comment) ||
        comment.commentStart === undefined ||
        comment.commentEnd === undefined
    ) {
        return undefined;
    }
    let inferred: (string | undefined)[];
    if (comment.specs.length === 1 && !comment.each) {
        inferred = [specTextOf(getType(expr))];
    } else if (expr.nodeType === ParseNodeType.Tuple) {
        if (!comment.each && comment.specs.length !== expr.d.items.length) {
            return undefined;
        }
        inferred = expr.d.items.map((item) => specTextOf(getType(item), 1));
    } else {
        return undefined;
    }
    const written = comment.each ? inferred.map(() => comment.specs[0]) : comment.specs;
    return { start: comment.commentStart, end: comment.commentEnd, comment, written, inferred, numbers: callNumbers.get(expr) };
}

// A written shape the inferred one makes redundant: the same dims (spaces or commas aside), and
// the written dtype, if any, the inferred one (`float` isn't: no dtype may be one not known).
function writtenAgrees(written: TensorText, inferred: TensorText | undefined): boolean {
    const inferredShape = inferred ? parseShape(inferred.shape) : undefined;
    const writtenShape = parseShape(written.shape);
    if (!inferredShape || !writtenShape || !sameShape(inferredShape, writtenShape) || !written.numpy !== !inferred!.numpy) {
        return false;
    }
    return written.dtype === undefined || written.dtype === inferred!.dtype;
}

// The texts of the `count` values unpacking a value of this type gives: a tuple's elements, the
// rows of a shaped tensor, or the element of a generator or another iterable.
function elementTexts(type: Type | undefined, count: number): (string | undefined)[] | undefined {
    if (type && isClassInstance(type) && type.priv.tensorFields) {
        type = getSpecializedTupleType(type);
    }
    if (!type || !isClass(type)) {
        return undefined;
    }
    if (isTupleClass(type) && type.priv.tupleTypeArgs) {
        const args = type.priv.tupleTypeArgs;
        if (args.length === 1 && args[0].isUnbounded) {
            return Array(count).fill(specTextOf(args[0].type, 1));
        }
        return args.length === count && !args.some((arg) => arg.isUnbounded)
            ? args.map((arg) => specTextOf(arg.type, 1))
            : undefined;
    }
    if (ClassType.isShapedArray(type)) {
        const row = type.priv.tensorShape !== undefined ? getIteratedTensorShape(type.priv.tensorShape) : undefined;
        return Array(count).fill(row !== undefined ? writeTensorText({ ...tensorTextOf(type), shape: row }) : undefined);
    }
    const element = type.priv.typeArgs?.[0];
    return element ? Array(count).fill(specTextOf(element, 1)) : undefined;
}

// The shapes a function's return statements give: one for a tensor, one per element for a tuple
// of tensors (undefined where an element has none). Undefined when the returns disagree, or
// there are none.
export function getReturnShapes(
    functionNode: FunctionNode,
    getType: (node: ExpressionNode) => Type | undefined
): (TensorText | undefined)[] | undefined {
    const returns: ReturnNode[] = [];
    const visit = (node: ParseNode) => {
        if (node.nodeType === ParseNodeType.Return) {
            if (node.d.expr) {
                returns.push(node);
            }
            return;
        }
        if (
            node !== functionNode &&
            (node.nodeType === ParseNodeType.Function ||
                node.nodeType === ParseNodeType.Lambda ||
                node.nodeType === ParseNodeType.Class)
        ) {
            return;
        }
        getChildNodes(node).forEach((child) => child && visit(child));
    };
    visit(functionNode.d.suite);
    let result: (TensorText | undefined)[] | undefined;
    for (const returnNode of returns) {
        const exprType = getType(returnNode.d.expr!);
        const comment = returnNode.d.shapeComment;
        const type =
            exprType && comment && !isShapeMarker(comment)
                ? applyShapeComment(exprType, comment, returnNode.d.expr)
                : exprType;
        if (!type || !isClassInstance(type)) {
            return undefined;
        }
        let shapes: (TensorText | undefined)[];
        if (isTupleClass(type) && type.priv.tupleTypeArgs && !type.priv.tupleTypeArgs.some((arg) => arg.isUnbounded)) {
            shapes = type.priv.tupleTypeArgs.map((arg) => tensorTextOf(arg.type));
        } else if (ClassType.isShapedArray(type)) {
            shapes = [tensorTextOf(type)];
        } else {
            return undefined;
        }
        if (!result) {
            result = shapes;
        } else if (
            result.length !== shapes.length ||
            result.some((shape, index) => {
                const other = shapes[index];
                if (shape === undefined || other === undefined) {
                    return shape !== other;
                }
                const a = parseShape(shape.shape);
                const b = parseShape(other.shape);
                return !a || !b || !sameShape(a, b);
            })
        ) {
            return undefined;
        }
        // Returns that agree on the shape but not the dtype: the dtype isn't known.
        result = result.map((shape, index) =>
            shape && shape.dtype !== shapes[index]?.dtype ? { shape: shape.shape } : shape
        );
    }
    return result;
}

// A function's `out:` line that its returns give anyway.
export function getRedundantReturnShape(
    functionNode: FunctionNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment | undefined {
    const pair = outPair(functionNode, getType);
    if (!pair) {
        return undefined;
    }
    // Every written shape agrees with a known one.
    const agrees = pair.written.every((spec, index) => {
        const inferred = pair.inferred[index] !== undefined ? ShapeComment.parse(pair.inferred[index]!) : undefined;
        const inferredSpec = inferred?.specs[0];
        return (
            spec.kind === 'tensor' &&
            inferredSpec?.kind === 'tensor' &&
            writtenAgrees(spec, inferredSpec)
        );
    });
    return agrees ? { start: pair.start, end: pair.end, shape: ShapeComment.writeSpecs(pair.comment) } : undefined;
}

// A function's `out:` line or `) -> T:  # [..]` comment, with what its returns give.
function outPair(functionNode: FunctionNode, getType: (node: ExpressionNode) => Type | undefined): CommentPair | undefined {
    const returnComment = functionNode.d.returnShapeComment;
    const outLine = functionNode.d.outLine;
    let parsed: { specs: ShapeSpec[]; each?: boolean | undefined; signature?: unknown } | undefined;
    let start: number;
    let end: number;
    let shapeStart: number | undefined;
    if (returnComment) {
        if (returnComment.commentStart === undefined || returnComment.commentEnd === undefined) {
            return undefined;
        }
        parsed = returnComment;
        start = returnComment.commentStart;
        end = returnComment.commentEnd;
    } else if (outLine) {
        const index = ShapeComment.search(outLine.text);
        const fromLine = index >= 0 ? ShapeComment.parse(outLine.text.slice(index)) : undefined;
        if (!fromLine) {
            return undefined;
        }
        parsed = fromLine;
        start = outLine.start;
        shapeStart = outLine.shapeStart + index;
        end = outLine.shapeStart + index + fromLine.length;
    } else {
        return undefined;
    }
    if (parsed.signature || parsed.specs.some((spec) => spec.kind !== 'tensor') || (parsed.specs[0] as { shape: string }).shape === '?') {
        return undefined;
    }
    const inferred = getReturnShapes(functionNode, getType);
    if (!inferred) {
        return undefined;
    }
    const written = parsed.each ? inferred.map(() => parsed!.specs[0]) : parsed.specs;
    if (written.length !== inferred.length) {
        return undefined;
    }
    return {
        start,
        end,
        shapeStart,
        comment: parsed,
        written,
        inferred: inferred.map((shape) => (shape ? writeTensorText(shape) : undefined)),
    };
}

export function getRedundantShapeComments(
    parseTree: ModuleNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment[] {
    const found: RedundantShapeComment[] = [];
    const visit = (node: ParseNode) => {
        if (node.nodeType === ParseNodeType.Assignment) {
            const redundant = getRedundantShapeComment(node, getType);
            if (redundant) {
                found.push(redundant);
            }
        }
        if (isCommentedValue(node)) {
            const redundant = getRedundantArgShapeComment(node, getType);
            if (redundant) {
                found.push(redundant);
            }
        }
        if (node.nodeType === ParseNodeType.Return) {
            const redundant = getRedundantReturnComment(node, getType);
            if (redundant) {
                found.push(redundant);
            }
        }
        if (node.nodeType === ParseNodeType.Function) {
            const redundant = getRedundantReturnShape(node, getType);
            if (redundant) {
                found.push(redundant);
            }
        }
        getChildNodes(node).forEach((child) => child && visit(child));
    };
    visit(parseTree);
    return found;
}

// ---------------------------------------------------------------------------------------
// Shape checks: every written shape comment against what the fork works out without it, dim by
// dim. A dim is `confirmed` (the fork works out the same), `unverified` (the fork doesn't know it:
// no shape, `_`, an at-most `≤T`, a number other than 1 against a name, a long name against another
// name) or `mismatch` (a different number, a different short name like V for E, a name against a
// 1, another rank, dtype or kind of value). The editor shows confirmed dims in italics, like a
// filled-in marker; mismatches are reportShapeMismatch errors; the CLI's `--shapes` lists them all.

export type ShapeDimStatus = 'confirmed' | 'unverified' | 'mismatch';
export type ShapeCheckStatus = 'confirmed' | 'partial' | 'unverified' | 'mismatch';

export interface ShapeCommentCheck {
    // The written shape text (after the `#` and its spaces; after `out:` and the names).
    start: number;
    end: number;
    written: string;

    // What the fork works out, written as the comment would be, in the project's style: the
    // quick fix's replacement. Undefined when part of it isn't known.
    inferred: string | undefined;

    status: ShapeCheckStatus;

    // One range per dim, per dtype (`np` or its `np.` has its own) and per bracket (whose status is its tensor's as a whole).
    // `inferred`: the dim or dtype the fork works out in its place, when the ranks agree.
    ranges: {
        start: number;
        end: number;
        status: ShapeDimStatus;
        kind: 'dim' | 'dtype' | 'bracket';
        inferred?: string | undefined;
    }[];

    // An `out:` line or a `) -> T:  # [..]` comment: what a function promises, not what a line gives.
    isPromise?: boolean | undefined;

    // What disagrees, for the message: `V` vs `E` at dim 3, rank 3 vs 4.
    detail?: string | undefined;
}

function hasLongName(dim: string): boolean {
    return /[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_]|[A-Za-z_][A-Za-z0-9_]{3,}/.test(dim);
}

function isNumberDim(dim: string): boolean {
    return /^\d+$/.test(dim.trim());
}

// The free names of the pair being checked (checkPair sets them around its checks).
let checkFreeNames: Set<string> | undefined;

// The numbers a call gave the pair's names, likewise.
let checkNumbers: Map<string, string> | undefined;

// The number a dim is with those: SIZE is 32, SIZE+1 is 33. Undefined when it has none.
function numberOfDim(dim: string): string | undefined {
    if (!checkNumbers || isNumberDim(dim) || hasUnknownDim(dim)) {
        return undefined;
    }
    const size = substituteSizes(dim, checkNumbers);
    return isNumberDim(size) ? size : undefined;
}

function dimNames(dim: string): string[] {
    return dim.match(/[A-Za-z_][A-Za-z0-9_]*/g) ?? [];
}

function isBareName(dim: string): boolean {
    return /^[A-Za-z_][A-Za-z0-9_]*$/.test(dim);
}

function dimStatus(written: string, inferred: string): ShapeDimStatus {
    // `(B*T)` is `B*T`: the parentheses only group it.
    const ungroup = (dim: string) => {
        dim = dim.trim();
        while (isOneGroup(dim)) {
            dim = dim.slice(1, -1).trim();
        }
        return dim;
    };
    written = ungroup(written);
    inferred = ungroup(inferred);
    if (sameDim(written, inferred)) {
        return 'confirmed';
    }
    if (hasUnknownDim(inferred) || hasUnknownDim(written) || inferred.startsWith('≤')) {
        return 'unverified';
    }
    // A written at-most dim holds for the exact size it bounds.
    const bound = atMostBound(written);
    if (bound !== undefined) {
        return sameDim(bound, inferred) ? 'confirmed' : 'unverified';
    }
    // `[B, 3, 32, 32]` on a call's [B, 3, SIZE, SIZE] whose argument made SIZE 32.
    const number = isNumberDim(written) ? numberOfDim(inferred) : undefined;
    if (number !== undefined) {
        return sameDim(written, number) ? 'confirmed' : 'mismatch';
    }
    // And the name on the 32 it was replaced by: `[B, 3, SIZE, SIZE]` on [B, 3, 32, 32].
    const writtenNumber = isNumberDim(inferred) ? numberOfDim(written) : undefined;
    if (writtenNumber !== undefined && sameDim(writtenNumber, inferred)) {
        return 'confirmed';
    }
    // A name may stand for a number (`torch.randn(2, 6)  # [B, T]`), but not for the 1 that
    // keepdim or unsqueeze leaves: `[B, T, D]` on a `[B, T, 1]` is a slip.
    if (isNumberDim(written) !== isNumberDim(inferred)) {
        // A name the call left free can be any size, 1 too (`encode(tok, '')  # long[1, 1]`).
        if (isNumberDim(written) && checkFreeNames?.has(inferred)) {
            return 'unverified';
        }
        return written.trim() === '1' || inferred.trim() === '1' ? 'mismatch' : 'unverified';
    }
    // New names for a size worked out from others (`[B, L, H, T, T]` or `T+1` on 2*N+1) are an
    // alias; sides sharing a name (T vs T+1, Dh vs Dh/2) are a slip, and so are two different
    // single names (V vs D).
    const writtenNames = dimNames(written);
    const inferredNames = dimNames(inferred);
    if (
        !(isBareName(written) && isBareName(inferred)) &&
        writtenNames.length > 0 &&
        inferredNames.length > 0 &&
        !writtenNames.some((name) => inferredNames.includes(name))
    ) {
        return 'unverified';
    }
    // A long name (a variable: `batch_size`, `cfg.n_embd`) the dims legend doesn't print as a
    // letter may be what the other side calls B or E.
    if (hasLongName(written) || hasLongName(inferred)) {
        return 'unverified';
    }
    return 'mismatch';
}

// One written tensor's result: a status per dim, for its dtype, and for its brackets as a whole.
interface TensorCheck {
    dims: ShapeDimStatus[];

    // The `np` of a numpy array's comment: confirmed when the value is an array.
    numpy?: ShapeDimStatus | undefined;
    dtype?: ShapeDimStatus | undefined;
    whole: ShapeDimStatus;
    detail?: string | undefined;
    inferredDims?: string[] | undefined;
    inferredDtype?: string | undefined;
}

function checkTensor(written: TensorText, inferred: ShapeSpec | undefined | 'conflict'): TensorCheck {
    const writtenShape = parseShape(written.shape);
    const count = writtenShape?.dims.length ?? 0;
    const all = (status: ShapeDimStatus, detail?: string): TensorCheck => ({
        dims: Array(count).fill(status),
        numpy: written.numpy ? status : undefined,
        dtype: written.dtype !== undefined ? status : undefined,
        whole: status,
        detail,
    });
    if (inferred === undefined) {
        return all('unverified');
    }
    if (inferred === 'conflict' || inferred.kind !== 'tensor') {
        return all('mismatch', inferred === 'conflict' ? undefined : `${ShapeComment.write(inferred)} is not one tensor`);
    }
    // A numpy array where the comment says a tensor, or the other way around.
    if (!written.numpy !== !inferred.numpy) {
        return all('mismatch', inferred.numpy ? 'a numpy array: write np' : 'a tensor, not a numpy array');
    }
    const inferredShape = parseShape(inferred.shape);
    if (!writtenShape || !inferredShape) {
        return all('unverified');
    }
    const hasEllipsis = (shape: Shape) => shape.dims.some((dim) => dim.includes('...'));
    if (hasEllipsis(writtenShape) || hasEllipsis(inferredShape)) {
        return all('unverified');
    }
    if (writtenShape.dims.length !== inferredShape.dims.length) {
        return all('mismatch', `${writtenShape.dims.length} dims vs ${inferredShape.dims.length}`);
    }
    const dims = writtenShape.dims.map((dim, index) => dimStatus(dim, inferredShape.dims[index]));
    const wrong = writtenShape.dims.findIndex((_, index) => dims[index] === 'mismatch');
    let dtype: ShapeDimStatus | undefined;
    let detail: string | undefined;
    if (wrong >= 0) {
        const number = isNumberDim(writtenShape.dims[wrong]) ? numberOfDim(inferredShape.dims[wrong]) : undefined;
        detail = `${writtenShape.dims[wrong]} vs ${inferredShape.dims[wrong]}${number !== undefined ? `=${number}` : ''}`;
    }
    if (written.dtype !== undefined) {
        const writtenDtype = ShapeComment.normalizeDtype(written.dtype);
        const inferredDtype = ShapeComment.normalizeDtype(inferred.dtype);
        dtype = inferredDtype === undefined ? 'unverified' : writtenDtype === inferredDtype ? 'confirmed' : 'mismatch';
        if (dtype === 'mismatch') {
            detail = detail ?? `${written.dtype} vs ${inferred.dtype}`;
        }
    }
    const statuses = dtype ? [...dims, dtype] : dims;
    const whole = statuses.includes('mismatch')
        ? 'mismatch'
        : statuses.every((status) => status === 'confirmed')
        ? 'confirmed'
        : 'unverified';
    const numpy = written.numpy ? 'confirmed' : undefined;
    return { dims, numpy, dtype, whole, detail, inferredDims: inferredShape.dims, inferredDtype: inferred.dtype };
}

// The tensors of a written spec, left to right as the text writes them, each checked against the
// part of the worked-out spec in its place.
function checkSpec(written: ShapeSpec, inferred: ShapeSpec | undefined | 'conflict', out: TensorCheck[]) {
    const part = (kind: ShapeSpec['kind']): ShapeSpec | undefined | 'conflict' =>
        inferred === undefined || inferred === 'conflict' ? inferred : inferred.kind === kind ? inferred : 'conflict';
    switch (written.kind) {
        case 'tensor':
            out.push(checkTensor(written, inferred));
            return;
        case 'list': {
            const list = part('list');
            checkSpec(written.element, typeof list === 'object' && list.kind === 'list' ? list.element : list, out);
            return;
        }
        case 'dict': {
            const dict = part('dict');
            checkSpec(written.value, typeof dict === 'object' && dict.kind === 'dict' ? dict.value : dict, out);
            return;
        }
        case 'tuple': {
            let tuple = part('tuple');
            if (typeof tuple === 'object' && tuple.kind === 'tuple' && tuple.items.length !== written.items.length) {
                tuple = 'conflict';
            }
            written.items.forEach((item, index) =>
                checkSpec(item, typeof tuple === 'object' && tuple.kind === 'tuple' ? tuple.items[index] : tuple, out)
            );
            return;
        }
        case 'signature':
            return;
    }
}

function inferredSpec(text: string | undefined): ShapeSpec | undefined {
    const parsed = text !== undefined ? ShapeComment.parse(text) : undefined;
    return parsed && !parsed.each && parsed.specs.length === 1 ? parsed.specs[0] : undefined;
}

// Where each dim of a shape's text starts and ends (the text between its brackets), split the way
// parseShape splits it.
function dimRanges(text: string): { start: number; end: number }[] {
    const ranges: { start: number; end: number }[] = [];
    if (text.trim() === '') {
        return ranges;
    }
    const trimmedRange = (start: number, part: string) => {
        const lead = part.length - part.trimStart().length;
        return { start: start + lead, end: start + part.trimEnd().length };
    };
    const commaParts = splitTopLevel(text, (char) => char === ',');
    if (commaParts.length > 1) {
        let offset = 0;
        for (const part of commaParts) {
            ranges.push(trimmedRange(offset, part));
            offset += part.length + 1;
        }
        return ranges;
    }
    // Space-separated: tokens, an operator joining its neighbours into one dim.
    const tokens: { start: number; end: number; text: string }[] = [];
    let depth = 0;
    let start = -1;
    for (let index = 0; index <= text.length; index++) {
        const char = text[index];
        if (char === '(' || char === '[' || char === '{') {
            depth++;
        } else if (char === ')' || char === ']' || char === '}') {
            depth--;
        }
        const isSpace = char === undefined || (depth === 0 && /\s/.test(char));
        if (isSpace && start >= 0) {
            tokens.push({ start, end: index, text: text.slice(start, index) });
            start = -1;
        } else if (!isSpace && start < 0) {
            start = index;
        }
    }
    const isOperator = (char: string) => '+-*/'.includes(char);
    let last: { start: number; end: number; text: string } | undefined;
    for (const token of tokens) {
        if (last && (isOperator(token.text[0]) || isOperator(last.text.slice(-1)))) {
            last.end = token.end;
            last.text += token.text;
        } else {
            last = { ...token };
            ranges.push(last);
        }
    }
    return ranges.map(({ start, end }) => ({ start, end }));
}

// Without the file's text (the checker), the check spans the whole comment and has no ranges.
function checkPair(pair: CommentPair, text: string | undefined): ShapeCommentCheck | undefined {
    let shapeStart = pair.shapeStart ?? pair.start;
    if (pair.shapeStart === undefined && text !== undefined) {
        const hash = text.slice(pair.start, pair.end).match(/^#[ \t]*/);
        if (!hash) {
            return undefined;
        }
        shapeStart = pair.start + hash[0].length;
    }
    const written = text !== undefined ? text.slice(shapeStart, pair.end) : ShapeComment.writeSpecs(pair.comment);

    // The tensors as the comment writes them (an `each` spec once), each against every value it
    // describes: a dim confirmed by all, a mismatch if any disagrees.
    checkFreeNames = pair.freeNames;
    checkNumbers = pair.numbers;
    const perValue = pair.written.map((spec, index) => {
        const out: TensorCheck[] = [];
        checkSpec(spec, inferredSpec(pair.inferred[index]), out);
        return out;
    });
    checkFreeNames = undefined;
    checkNumbers = undefined;
    const textTensors: TensorCheck[] = [];
    if (pair.comment.each) {
        perValue[0]?.forEach((first, tensorIndex) => {
            const all = perValue.map((checks) => checks[tensorIndex]);
            const merge = (statuses: ShapeDimStatus[]): ShapeDimStatus =>
                statuses.includes('mismatch') ? 'mismatch' : statuses.every((s) => s === 'confirmed') ? 'confirmed' : 'unverified';
            textTensors.push({
                dims: first.dims.map((_, dimIndex) => merge(all.map((check) => check.dims[dimIndex]))),
                numpy: first.numpy !== undefined ? merge(all.map((check) => check.numpy!)) : undefined,
                dtype: first.dtype !== undefined ? merge(all.map((check) => check.dtype!)) : undefined,
                whole: merge(all.map((check) => check.whole)),
                detail: all.find((check) => check.detail)?.detail,
                // What every value has.
                inferredDims: all.every((check) => check.inferredDims?.join() === first.inferredDims?.join())
                    ? first.inferredDims
                    : undefined,
                inferredDtype: all.every((check) => check.inferredDtype === first.inferredDtype)
                    ? first.inferredDtype
                    : undefined,
            });
        });
    } else {
        perValue.forEach((checks) => textTensors.push(...checks));
    }
    if (textTensors.length === 0) {
        return undefined;
    }

    const statuses = textTensors.flatMap((check) => [
        ...check.dims,
        ...(check.numpy ? [check.numpy] : []),
        ...(check.dtype ? [check.dtype] : []),
        check.whole,
    ]);
    const status: ShapeCheckStatus = statuses.includes('mismatch')
        ? 'mismatch'
        : statuses.every((s) => s === 'confirmed')
        ? 'confirmed'
        : statuses.every((s) => s === 'unverified')
        ? 'unverified'
        : 'partial';

    // The ranges: each tensor's innermost brackets in the text, in order.
    const ranges: ShapeCommentCheck['ranges'] = [];
    const groups = [...written.matchAll(/((?:\bnp\b\.?)?)((?:[A-Za-z][A-Za-z0-9]*_?)?)\[([^\[\]]*)\]/g)];
    if (text !== undefined && groups.length === textTensors.length) {
        groups.forEach((group, index) => {
            const check = textTensors[index];
            const dtypeStart = shapeStart! + group.index! + group[1].length;
            const open = dtypeStart + group[2].length;
            const dims = dimRanges(group[3]);
            if (check.numpy && group[1]) {
                ranges.push({ start: dtypeStart - group[1].length, end: dtypeStart, status: check.numpy, kind: 'dtype' });
            }
            if (check.dtype && group[2]) {
                ranges.push({
                    start: dtypeStart,
                    end: open,
                    status: check.dtype,
                    kind: 'dtype',
                    inferred: check.inferredDtype,
                });
            }
            if (dims.length === check.dims.length) {
                dims.forEach((range, dimIndex) =>
                    ranges.push({
                        start: open + 1 + range.start,
                        end: open + 1 + range.end,
                        status: check.dims[dimIndex],
                        kind: 'dim',
                        inferred: check.inferredDims?.[dimIndex],
                    })
                );
            }
            const bracketStatus = check.whole;
            ranges.push({ start: open, end: open + 1, status: bracketStatus, kind: 'bracket' });
            ranges.push({
                start: open + 1 + group[3].length,
                end: open + 2 + group[3].length,
                status: bracketStatus,
                kind: 'bracket',
            });
        });
        ranges.sort((a, b) => a.start - b.start);
    }

    const known = pair.inferred.every((value) => value !== undefined);
    let inferred: string | undefined;
    if (known) {
        const texts = pair.inferred as string[];
        const same = texts.length > 1 && texts.every((t) => t === texts[0]);
        inferred = texts.length === 1 ? texts[0] : same ? `each ${texts[0]}` : texts.join(', ');
    }
    return {
        start: shapeStart,
        end: pair.end,
        written,
        inferred,
        status,
        ranges,
        detail: textTensors.find((check) => check.detail)?.detail,
    };
}

// Every written shape comment of a file, checked: trailing comments on assignments, arguments and
// returns, `out:` lines and `) -> T:  # [..]` comments. Inferred texts in the project's style.
export function getShapeCommentChecks(
    parseTree: ParseNode,
    getType: (node: ExpressionNode) => Type | undefined,
    text: string | undefined,
    separator: ShapeSeparator | undefined
): ShapeCommentCheck[] {
    if (!separator) {
        return [];
    }
    markerSeparator = separator;
    try {
        const checks: ShapeCommentCheck[] = [];
        const add = (pair: CommentPair | undefined, isPromise = false) => {
            const check = pair ? checkPair(pair, text) : undefined;
            if (check) {
                checks.push({ ...check, isPromise });
            }
        };
        const visit = (node: ParseNode) => {
            if (node.nodeType === ParseNodeType.Assignment) {
                add(assignmentPair(node, getType));
            } else if (isCommentedValue(node)) {
                add(argPair(node, getType));
            } else if (node.nodeType === ParseNodeType.Return) {
                add(returnPair(node, getType));
            } else if (node.nodeType === ParseNodeType.Function) {
                add(outPair(node, getType), /* isPromise */ true);
            }
            getChildNodes(node).forEach((child) => child && visit(child));
        };
        visit(parseTree);
        return checks.sort((a, b) => a.start - b.start);
    } finally {
        markerSeparator = undefined;
    }
}

// The edits that fill a file's `[?]` markers the fork works out: the whole `[?]` replaced by what
// the editor would show in its place (`[B, T, 1]`, `L * [[B, T]]`, `each [B, T]`). Markers the
// fork can't work out stay.
export interface ShapeFill {
    start: number;
    end: number;
    text: string;
}

export function getShapeFills(
    parseTree: ModuleNode,
    getType: (node: ExpressionNode) => Type | undefined,
    separator: ShapeSeparator | undefined,
    text: string
): ShapeFill[] {
    return getShapeMarkers(parseTree, getType, separator)
        .filter((marker) => marker.text !== '?' && text.slice(marker.offset - 1, marker.offset + 2) === '[?]')
        .map((marker) => ({
            start: marker.offset - 1,
            end: marker.offset + 2,
            text: `${marker.prefix ?? ''}[${marker.text}]${marker.suffix ?? ''}`,
        }));
}

// The texts with edits applied (edits that don't overlap, any order).
export function applyShapeEdits(text: string, edits: ShapeFill[]): string {
    return [...edits]
        .sort((a, b) => b.start - a.start)
        .reduce((result, edit) => result.slice(0, edit.start) + edit.text + result.slice(edit.end), text);
}

// The nodes whose value takes a shape comment at the end of its line: an argument
// (`stack=torch.stack(parts),  # [..]`) and a dict entry (`'x': saved['x'],  # [..]`).
type CommentedValueNode = ArgumentNode | DictionaryKeyEntryNode;

function isCommentedValue(node: ParseNode | undefined): node is CommentedValueNode {
    return node?.nodeType === ParseNodeType.Argument || node?.nodeType === ParseNodeType.DictionaryKeyEntry;
}

// An argument's (or dict entry's) type before its shape comment was applied, which the
// redundant check compares the comment with.
const unshapedArgTypes = new WeakMap<CommentedValueNode, Type>();

export function recordUnshapedArgType(node: CommentedValueNode, type: Type) {
    unshapedArgTypes.set(node, type);
}

// What an expression works out to before a comment on it: an argument's value with a trailing
// comment (`stack=torch.stack(parts),  # [C, B, T, E]`) has the comment's shape as its type, but a
// hover on the call asks what the call itself gives (Tensor[_, B, T, E]).
export function getTypeBeforeComment(node: ExpressionNode, getType: (node: ExpressionNode) => Type | undefined) {
    const type = getType(node);
    const parent = node.parent;
    if (isCommentedValue(parent) && parent.d.valueExpr === node && parent.d.shapeComment) {
        return unshapedArgTypes.get(parent) ?? type;
    }
    return type;
}

// An argument's trailing shape comment the fork works out anyway.
export function getRedundantArgShapeComment(
    node: CommentedValueNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment | undefined {
    return redundantFromPair(argPair(node, getType));
}

function argPair(node: CommentedValueNode, getType: (node: ExpressionNode) => Type | undefined): CommentPair | undefined {
    const comment = node.d.shapeComment;
    if (
        !comment ||
        comment.signature ||
        comment.specs.length !== 1 ||
        comment.each ||
        isShapeMarker(comment) ||
        comment.commentStart === undefined ||
        comment.commentEnd === undefined
    ) {
        return undefined;
    }
    // Evaluating the argument records its type from before the comment.
    getType(node.d.valueExpr);
    const unshaped = unshapedArgTypes.get(node);
    return {
        start: comment.commentStart,
        end: comment.commentEnd,
        comment,
        written: comment.specs,
        inferred: [unshaped ? specTextOf(unshaped) : undefined],
        numbers: callNumbers.get(node.d.valueExpr),
    };
}

function collectTargets(node: ExpressionNode, targets: ExpressionNode[]) {
    if (node.nodeType === ParseNodeType.TypeAnnotation) {
        collectTargets(node.d.valueExpr, targets);
    } else if (node.nodeType === ParseNodeType.Tuple || node.nodeType === ParseNodeType.List) {
        node.d.items.forEach((item) => collectTargets(item, targets));
    } else if (node.nodeType === ParseNodeType.Unpack) {
        collectTargets(node.d.expr, targets);
    } else {
        targets.push(node);
    }
}

// ---------------------------------------------------------------------------------------
// Shape comments written in the other style than the project's (`shapeSeparator`): `[B, T]` in
// a "space" project, `[B T]` in a "comma" project. Every kind of shape comment: trailing ones
// (assignments, annotations, arguments, parameters, returns, a def's return), and the shape
// lines at the top of a function (`x: [B, T]`, `out: [B, T]` in its docstring or comments).
// A shape of 0 or 1 dims has no style.

export interface ShapeStyleMismatch {
    start: number;
    end: number;

    // The comment as written.
    shape: string;
}

function specShapes(spec: ShapeSpec): string[] {
    switch (spec.kind) {
        case 'tensor':
            return [spec.shape];
        case 'list':
            return specShapes(spec.element);
        case 'dict':
            return specShapes(spec.value);
        case 'tuple':
            return spec.items.flatMap(specShapes);
        case 'signature':
            return [...spec.inputs, ...spec.outputs];
    }
}

function isOtherStyle(shapes: string[], separator: ShapeSeparator): boolean {
    const other = separator === 'space' ? ', ' : ' ';
    return shapes.some((shape) => parseShape(shape)?.sep === other);
}

export function getShapeStyleMismatches(parseTree: ModuleNode, separator: ShapeSeparator): ShapeStyleMismatch[] {
    const found: ShapeStyleMismatch[] = [];
    const seen = new Set<number>();
    const add = (start: number, end: number, shape: string) => {
        if (!seen.has(start)) {
            seen.add(start);
            found.push({ start, end, shape });
        }
    };

    const visit = (node: ParseNode) => {
        const comment =
            node.nodeType === ParseNodeType.Assignment ||
            node.nodeType === ParseNodeType.TypeAnnotation ||
            isCommentedValue(node) ||
            node.nodeType === ParseNodeType.Return ||
            node.nodeType === ParseNodeType.Parameter
                ? node.d.shapeComment
                : node.nodeType === ParseNodeType.Function
                ? node.d.returnShapeComment
                : undefined;
        if (
            comment &&
            !isShapeMarker(comment) &&
            comment.commentStart !== undefined &&
            comment.commentEnd !== undefined &&
            isOtherStyle(comment.specs.flatMap(specShapes), separator)
        ) {
            add(comment.commentStart, comment.commentEnd, ShapeComment.writeSpecs(comment));
        }
        if (node.nodeType === ParseNodeType.Function && node.d.leadingRegion) {
            let offset = node.d.leadingRegion.start;
            for (const line of node.d.leadingRegion.text.split(/(?<=\n)/)) {
                // `x: [B, T]`, `x, y: [B, T]`, `out: x, y [B, T]`, `# x: long[B, T]`.
                const match = line.match(
                    /^(\s*(?:#\s*)?[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*\s*:\s*)([^\r\n]*)/
                );
                const rest = match?.[2] ?? '';
                const index = match ? ShapeComment.search(rest) : -1;
                if (match && index >= 0 && !/[\[\]]/.test(rest.slice(0, index))) {
                    const parsed = ShapeComment.parse(rest.slice(index));
                    if (parsed && parsed.shape !== '?' && isOtherStyle(parsed.specs.flatMap(specShapes), separator)) {
                        const start = offset + match[1].length + index;
                        add(start, start + parsed.length, rest.slice(index, index + parsed.length));
                    }
                }
                offset += line.length;
            }
        }
        getChildNodes(node).forEach((child) => child && visit(child));
    };
    visit(parseTree);
    return found;
}
