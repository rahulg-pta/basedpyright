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
    ExpressionNode,
    FunctionNode,
    IndexNode,
    ModuleNode,
    ParameterNode,
    ParseNode,
    ParseNodeType,
    ShapeComment,
    SliceNode,
} from '../parser/parseNodes';
import { KeywordType, OperatorType } from '../parser/tokenizerTypes';
import { getDocString, printExpression } from './parseTreeUtils';
import { getChildNodes } from './parseTreeWalker';
import { ClassType, FunctionType, OverloadedType, Type, isClassInstance, isFunction, isOverloaded } from './types';
import { isTupleClass, mapSubtypes, requiresSpecialization, specializeTupleClass } from './typeUtils';

// `# [?]`: no shape of its own, it asks the editor to show the worked-out one there.
// (`# []` is a 0-d tensor: an editor types the closing bracket for you, so an empty pair
// doesn't say anything was asked for.)
export function isShapeMarker(comment: ShapeComment): boolean {
    return comment.shape === '?';
}

// Gives the tensors in a type the shape: the type itself, the subtypes of a union, with
// `each`, every element of a tuple (`x, y = a, b  # each [B T]`), and with one shape per
// element, each its own (`x, y = a, b  # [B, T+1], [B, T]`; a count that doesn't match
// the tuple's leaves it alone).
// With an assignment's target, the shapes follow its names, nested tuples included
// (`r, (s, t) = ...  # [R], [S], [T]`).
export function applyShapeComment(type: Type, comment: ShapeComment, target?: ExpressionNode): Type {
    const shapes = comment.shapes;
    if (shapes) {
        if (target) {
            const targets: ExpressionNode[] = [];
            collectTargets(target, targets);
            if (targets.length !== shapes.length) {
                return type;
            }
        }
        const next = { index: 0 };
        const shaped = applyShapesByPosition(type, shapes, target, next);
        return shaped && next.index === shapes.length ? shaped : type;
    }
    if (comment.each) {
        return mapSubtypes(type, (subtype) => {
            if (isClassInstance(subtype) && isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
                return specializeTupleClass(
                    subtype,
                    subtype.priv.tupleTypeArgs.map((arg) => ({
                        ...arg,
                        type: applyTensorShape(arg.type, comment.shape),
                    }))
                );
            }
            return subtype;
        });
    }
    return applyTensorShape(type, comment.shape);
}

// The type with shapes[next.index...] put on its tensors, element by element of a tuple
// (along the target's tuples, when there is a target), or undefined when they don't line up.
function applyShapesByPosition(
    type: Type,
    shapes: string[],
    target: ExpressionNode | undefined,
    next: { index: number }
): Type | undefined {
    const items =
        target === undefined
            ? undefined
            : target.nodeType === ParseNodeType.Tuple || target.nodeType === ParseNodeType.List
            ? target.d.items
            : null;
    if (items === null) {
        // One name of the target: its own shape.
        return next.index < shapes.length ? applyTensorShape(type, shapes[next.index++]) : undefined;
    }
    if (!isClassInstance(type) || !isTupleClass(type)) {
        return undefined;
    }
    const args = type.priv.tupleTypeArgs;
    if (!args || args.some((arg) => arg.isUnbounded) || (items && items.length !== args.length)) {
        return undefined;
    }
    if (!items && args.length !== shapes.length) {
        return undefined;
    }
    const newArgs = [];
    for (let index = 0; index < args.length; index++) {
        const item = items ? items[index] : undefined;
        if (item?.nodeType === ParseNodeType.Unpack) {
            return undefined;
        }
        // With no target, each element is one shape.
        const argType = item
            ? applyShapesByPosition(args[index].type, shapes, item, next)
            : next.index < shapes.length
            ? applyTensorShape(args[index].type, shapes[next.index++])
            : undefined;
        if (!argType) {
            return undefined;
        }
        newArgs.push({ ...args[index], type: argType });
    }
    return specializeTupleClass(type, newArgs);
}

export function applyTensorShape(type: Type, shape: string): Type {
    return mapSubtypes(type, (subtype) => {
        if (isClassInstance(subtype) && ClassType.isTorchTensor(subtype)) {
            return ClassType.cloneForTensorShape(subtype, shape);
        }
        return subtype;
    });
}

// The shape comment of the statement a variable's name belongs to: the name is the
// target of an assignment (`x = ...  # [B]`, `x: Tensor = ...  # [B]`) or a variable
// annotation (`x: Tensor  # [B]`). A name inside a tuple target takes an `each` comment,
// or its own shape of a `[..], [..]` comment (by its place among the target's names, nested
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
        return comment.each || comment.shapes ? undefined : comment;
    }
    if (comment.each) {
        return { ...comment, each: false };
    }
    if (comment.shapes) {
        const targets: ExpressionNode[] = [];
        collectTargets(target, targets);
        const index = targets.indexOf(leaf as ExpressionNode);
        if (targets.length !== comment.shapes.length || index < 0) {
            return undefined;
        }
        return { ...comment, shape: comment.shapes[index], shapes: undefined };
    }
    return undefined;
}

// A function's return shape from its docstring: a line `out: [B, T]`, with the tuple forms
// `out: x, y each [B, T]` and `out: x, y [B, T+1], [B, T]` (names before the shapes are for
// the reader). `returns:` and `return:` work too.
const returnShapeCache = new WeakMap<FunctionNode, ShapeComment | null>();
const returnLineRegEx = /^\s*(?:out|returns?)\s*:(.*)$/;

export function getReturnShapeFromDocstring(functionNode: FunctionNode): ShapeComment | undefined {
    const cached = returnShapeCache.get(functionNode);
    if (cached !== undefined) {
        return cached ?? undefined;
    }
    let result: ShapeComment | undefined;
    for (const line of getShapeLines(functionNode)) {
        const match = line.match(returnLineRegEx);
        const start = match ? match[1].search(/(each[ \t]+)?\[/) : -1;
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

// A parameter's shape from its function's docstring or top comments: a line `name: [shape]`.
export function getParamShapeFromDocstring(paramNode: ParameterNode): string | undefined {
    const name = paramNode.d.name?.d.value;
    const functionNode = paramNode.parent;
    if (!name || functionNode?.nodeType !== ParseNodeType.Function) {
        return undefined;
    }
    for (const line of getShapeLines(functionNode as FunctionNode)) {
        // `x: [B, T, C] or [B, T - 1, C]` isn't one shape.
        const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[([^\]]*)\](?!\s*or\b)/);
        if (match && match[1] === name) {
            return match[2].trim();
        }
    }
    return undefined;
}

// The type with its tensors' shapes dropped: what a list, set or dict holds, since one
// can later hold tensors of other shapes (`xs = [a]; xs.append(b)`). Tuples keep them.
export function removeTensorShapes(type: Type): Type {
    return mapSubtypes(type, (subtype) =>
        isClassInstance(subtype) && subtype.priv.tensorShape !== undefined
            ? ClassType.cloneForTensorShape(subtype, undefined)
            : subtype
    );
}

// ---------------------------------------------------------------------------------------
// Working shapes out. A shape's text is split into dims ("C, B, T, V" or "C B T V"); the
// operations below compute the result's dims and print them in the same style. Dim sizes
// add and subtract (T+1 sliced by :-1 is T), anything else is kept as text. Whatever isn't
// handled gives a plain Tensor.

interface Shape {
    dims: string[];
    sep: string | undefined;
}

const maxDims = 12;
const maxDimLength = 40;

function splitTopLevel(text: string, isSplit: (char: string) => boolean): string[] {
    const parts: string[] = [];
    let depth = 0;
    let current = '';
    for (const char of text) {
        if (char === '(' || char === '[' || char === '{') {
            depth++;
        } else if (char === ')' || char === ']' || char === '}') {
            depth--;
        }
        if (depth === 0 && isSplit(char)) {
            parts.push(current);
            current = '';
        } else {
            current += char;
        }
    }
    parts.push(current);
    return parts;
}

function parseShape(text: string): Shape | undefined {
    const trimmed = text.trim();
    if (trimmed === '') {
        return { dims: [], sep: undefined };
    }
    if (splitTopLevel(trimmed, (char) => char === ',').length > 1) {
        const dims = splitTopLevel(trimmed, (char) => char === ',').map((dim) => dim.trim());
        if (dims.some((dim) => dim === '')) {
            return undefined;
        }
        return { dims, sep: ', ' };
    }
    // Space-separated: "C B T V". Operators with spaces around them ("T + 1") stay in one dim.
    const tokens = splitTopLevel(trimmed, (char) => /\s/.test(char)).filter((token) => token !== '');
    const dims: string[] = [];
    const isOperator = (char: string) => '+-*/'.includes(char);
    for (const token of tokens) {
        if (dims.length > 0 && (isOperator(token[0]) || isOperator(dims[dims.length - 1].slice(-1)))) {
            dims[dims.length - 1] += token;
        } else {
            dims.push(token);
        }
    }
    return { dims, sep: dims.length > 1 ? ' ' : undefined };
}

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
        if (/^\d+$/.test(term)) {
            sum.constant += sign * Number(term);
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

function addDims(dims: string[]): string {
    const total: DimSum = { atoms: new Map(), constant: 0 };
    for (const dim of dims) {
        const sum = parseDimSum(dim);
        sum.atoms.forEach((count, atom) => total.atoms.set(atom, (total.atoms.get(atom) ?? 0) + count));
        total.constant += sum.constant;
    }
    return formatDimSum(total);
}

function subtractDim(dim: string, amount: string): string {
    const sum = parseDimSum(amount);
    const negated: DimSum = { atoms: new Map(), constant: -sum.constant };
    sum.atoms.forEach((count, atom) => negated.atoms.set(atom, -count));
    return addDims([dim, formatDimSum(negated)]);
}

// Dims written differently but equal in size ("T+1-1" and "T") are the same.
function canonicalDim(dim: string): string {
    const sum = parseDimSum(dim);
    const atoms = [...sum.atoms.entries()].filter(([, count]) => count !== 0).sort(([a], [b]) => (a < b ? -1 : 1));
    return formatDimSum({ atoms: new Map(atoms), constant: sum.constant });
}

function sameDim(dim1: string, dim2: string): boolean {
    return dim1 === dim2 || canonicalDim(dim1) === canonicalDim(dim2);
}

function productDim(dims: string[]): string {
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
            } else if (other !== '1' && !sameDim(dim, other)) {
                return undefined;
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
}

interface Args {
    positional: ExpressionNode[];
    keywords: Map<string, ExpressionNode>;
}

function getArgs(args: ArgumentNode[], skip = 0): Args | undefined {
    const result: Args = { positional: [], keywords: new Map() };
    for (const arg of args) {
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

class ShapeInference {
    constructor(readonly context: ShapeInferenceContext) {}

    shapeOf(node: ExpressionNode): Shape | undefined {
        return this.shapeOfType(this.context.getType(node));
    }

    shapeOfType(type: Type): Shape | undefined {
        if (isClassInstance(type) && type.priv.tensorShape !== undefined) {
            return parseShape(type.priv.tensorShape);
        }
        return undefined;
    }

    isTensor(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return isClassInstance(type) && ClassType.isTorchTensor(type);
    }

    isNumber(node: ExpressionNode): boolean {
        const type = this.context.getType(node);
        return (
            isClassInstance(type) && ['int', 'float', 'bool', 'complex'].some((name) => ClassType.isBuiltIn(type, name))
        );
    }

    intOf(node: ExpressionNode | undefined): number | undefined {
        if (!node) {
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
    sizeText(node: ExpressionNode): string | undefined {
        const isNumberLiteral =
            node.nodeType === ParseNodeType.Number ||
            (node.nodeType === ParseNodeType.UnaryOperation && node.d.expr.nodeType === ParseNodeType.Number);
        const value = this.intOf(node);
        if (isNumberLiteral && value !== undefined) {
            return String(value);
        }
        const type = this.context.getType(node);
        if (!isClassInstance(type) || !ClassType.isBuiltIn(type, 'int')) {
            return undefined;
        }
        return printExpression(node).replace(/\s+/g, '');
    }

    // Size arguments given one by one or as one tuple: view(B, T, -1), view((B, T, -1)).
    sizeArgs(args: Args): ExpressionNode[] {
        const first = args.positional[0];
        if (args.positional.length === 1 && first.nodeType === ParseNodeType.Tuple) {
            return first.d.items;
        }
        if (args.positional.length === 0) {
            const size = args.keywords.get('size') ?? args.keywords.get('shape');
            if (size?.nodeType === ParseNodeType.Tuple) {
                return size.d.items;
            }
        }
        return args.positional;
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
            return shape;
        }

        if (broadcastMethods.has(name)) {
            return this.broadcastWith(shape, getArg(args, 0, 'other', 'exponent'));
        }

        if (reduceMethods.has(name)) {
            const keepdim = this.boolOf(
                name === 'std' || name === 'var' ? args.keywords.get('keepdim') : getArg(args, 1, 'keepdim'),
                false
            );
            return this.reduce(shape, getArg(args, 0, 'dim', 'axis'), keepdim);
        }

        switch (name) {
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
                    return { dims: [productDim(shape.dims)], sep: shape.sep };
                }
                const texts = sizes.map((size) => (this.intOf(size) === -1 ? undefined : this.sizeText(size)));
                const inferred = texts.filter((text) => text === undefined).length;
                if (inferred > 1 || texts.some((text, i) => text === undefined && this.intOf(sizes[i]) !== -1)) {
                    return undefined;
                }
                if (inferred === 1) {
                    // One -1: what the other sizes leave of the source's dims
                    // ([B, T, V].reshape(B * T, -1) is [B*T, V]).
                    const rest = remainingDim(shape.dims, texts.filter((text): text is string => !!text));
                    if (rest === undefined) {
                        return undefined;
                    }
                    return { dims: texts.map((text) => text ?? rest), sep: shape.sep };
                }
                return { dims: texts as string[], sep: shape.sep };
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
                        productDim(shape.dims.slice(start, end + 1)),
                        ...shape.dims.slice(end + 1),
                    ],
                    sep: shape.sep,
                };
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

            case 'matmul': {
                const other = getArg(args, 0, 'other');
                const otherShape = other ? this.shapeOf(other) : undefined;
                return otherShape ? matmulShapes(shape, otherShape) : undefined;
            }

            case 'new_tensor': {
                const data = getArg(args, 0, 'data');
                return data ? this.literalDataShape(data, shape.sep) : undefined;
            }
        }

        return undefined;
    }

    broadcastWith(shape: Shape, other: ExpressionNode | undefined): Shape | undefined {
        if (!other) {
            return undefined;
        }
        if (this.isNumber(other)) {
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

    // torch.cat / torch.stack of a list or tuple display of tensors.
    joinShapes(name: string, args: Args): Shape | undefined {
        const seq = getArg(args, 0, 'tensors');
        if (!seq || (seq.nodeType !== ParseNodeType.List && seq.nodeType !== ParseNodeType.Tuple)) {
            return undefined;
        }
        const shapes = seq.d.items.map((item) => this.shapeOf(item));
        if (shapes.length === 0 || shapes.some((shape) => !shape)) {
            return undefined;
        }
        const first = shapes.find((shape) => shape!.sep) ?? shapes[0]!;
        const rank = shapes[0]!.dims.length;
        const axisValue = this.intOf(getArg(args, 1, 'dim', 'axis')) ?? (getArg(args, 1, 'dim', 'axis') ? NaN : 0);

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
        const consuming = items.filter((item) => item.nodeType !== ParseNodeType.Ellipsis && !this.isNone(item)).length;
        if (consuming > shape.dims.length) {
            return undefined;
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
                const type = this.context.getType(item);
                if (!isClassInstance(type) || !ClassType.isBuiltIn(type, 'int')) {
                    return undefined;
                }
                position++;
            }
        }
        dims.push(...shape.dims.slice(position));
        return { dims, sep: shape.sep };
    }

    sliceDim(dim: string, slice: SliceNode): string | undefined {
        const { startValue, endValue, stepValue } = slice.d;
        if (stepValue && this.intOf(stepValue) !== 1) {
            return undefined;
        }
        if (!startValue && !endValue) {
            return dim;
        }
        // Positions as sizes: a negative int counts from the end. Only int literals: a name or
        // an expression (x[i : i + bs]) can run past the end, where the slice is shorter.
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

function sameShape(shape1: Shape, shape2: Shape): boolean {
    return (
        shape1.dims.length === shape2.dims.length && shape1.dims.every((dim, index) => sameDim(dim, shape2.dims[index]))
    );
}

// Methods that keep the tensor's shape (dtype, device and element-wise changes).
const keepShapeMethods = new Set([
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
    if (node.nodeType === ParseNodeType.Call && returnsInferredType(node, context)) {
        return resultType;
    }
    if (!isClassInstance(resultType) || !ClassType.isTorchTensor(resultType)) {
        return node.nodeType === ParseNodeType.Call ? removeTensorShapesInTuple(resultType) : resultType;
    }
    let shape: Shape | undefined;
    try {
        shape = inferShape(node, new ShapeInference(context));
    } catch {
        shape = undefined;
    }
    const text = shape ? formatShape(shape) : undefined;
    if (text !== undefined) {
        return ClassType.cloneForTensorShape(resultType, text);
    }
    return node.nodeType === ParseNodeType.Call ? removeTensorShapes(resultType) : resultType;
}

// A call to a function in the user's code whose return type is worked out from its body, or
// declared with the body's shapes put in (`-> tuple[Tensor, Tensor]`, like a dict annotation
// bounds a dict's keys). Each call in the body already went through these rules, so the
// shapes are real: `return x.to(device), y.to(device)` gives tuple[Tensor[B, T], Tensor[B, T]].
// A declared type with TypeVars (`-> T`) passes its argument's type through, not its shape.
function returnsInferredType(node: CallNode, context: ShapeInferenceContext): boolean {
    let calleeType = context.getType(node.d.leftExpr);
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
    return declared === undefined || !requiresSpecialization(declared);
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

function callShape(node: CallNode, inference: ShapeInference): Shape | undefined {
    const callee = node.d.leftExpr;

    // A method of a tensor: x.sum(-1).
    if (callee.nodeType === ParseNodeType.MemberAccess && inference.isTensor(callee.d.leftExpr)) {
        const shape = inference.shapeOf(callee.d.leftExpr);
        const args = getArgs(node.d.args);
        const member = callee.d.member.d.value;
        if (!shape && args && (member === 'view' || member === 'reshape')) {
            // All sizes given: the source's shape isn't needed (x.view(nwin, T)).
            return inference.method({ dims: [], sep: ', ' }, member, args);
        }
        return shape && args ? inference.method(shape, member, args) : undefined;
    }

    // A torch function: torch.exp(x), F.softmax(x, -1), torch.cat([...]).
    const name = getTorchFunctionName(node, inference);
    if (!name) {
        return undefined;
    }
    const args = getArgs(node.d.args);
    if (!args) {
        return undefined;
    }

    if (name === 'cat' || name === 'concat' || name === 'concatenate' || name === 'stack') {
        return inference.joinShapes(name === 'stack' ? 'stack' : 'cat', args);
    }
    if (name === 'tensor' || name === 'as_tensor') {
        const data = getArg(args, 0, 'data');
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

// The function's name when the callee is a function from torch (torch.exp, F.softmax).
function getTorchFunctionName(node: CallNode, inference: ShapeInference): string | undefined {
    const calleeType = inference.context.getType(node.d.leftExpr);
    const fn = isFunction(calleeType)
        ? calleeType
        : isOverloaded(calleeType)
        ? OverloadedType.getOverloads(calleeType)[0]
        : undefined;
    const fullName = fn?.shared.fullName;
    if (!fullName || !fullName.startsWith('torch.')) {
        return undefined;
    }
    return fullName.slice(fullName.lastIndexOf('.') + 1);
}

// The shape markers (`x = ...  # [?]`) of a file, each with the text the editor shows in
// place of the `?` (at `offset`): the shape of what's assigned (`B, T, 1`), `?` where it
// isn't known, or one shape per name of a tuple target (`B, T], [B, T, 1`; once when
// they're all the same).
export interface ShapeMarker {
    offset: number;
    text: string;

    // Shown before the `[`: `each ` when the names of a tuple target share the shape.
    prefix?: string;
}

export function getShapeMarkers(parseTree: ModuleNode, getType: (node: ExpressionNode) => Type | undefined): ShapeMarker[] {
    const markers: ShapeMarker[] = [];

    const visit = (node: ParseNode) => {
        if (node.nodeType === ParseNodeType.Assignment && node.d.shapeComment && isShapeMarker(node.d.shapeComment)) {
            const targets: ExpressionNode[] = [];
            collectTargets(node.d.leftExpr, targets);
            const shapes = targets.map((target) => {
                const type = getType(target);
                return type && isClassInstance(type) && type.priv.tensorShape !== undefined ? type.priv.tensorShape : '?';
            });
            const offset = node.d.shapeComment.closeBracketOffset - 1;
            if (shapes.every((shape) => shape === shapes[0])) {
                const each = shapes.length > 1 && shapes[0] !== '?';
                markers.push({ offset, text: shapes[0] ?? '?', ...(each ? { prefix: 'each ' } : {}) });
            } else {
                markers.push({ offset, text: shapes.join('], [') });
            }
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

    // The comment as written: `[B, T]`, `each [B, T]` or `[B, T+1], [B, T]`.
    shape: string;
}

export function getRedundantShapeComment(
    node: AssignmentNode,
    getType: (node: ExpressionNode) => Type | undefined
): RedundantShapeComment | undefined {
    const comment = node.d.shapeComment;
    if (!comment || isShapeMarker(comment) || comment.commentStart === undefined || comment.commentEnd === undefined) {
        return undefined;
    }
    const targets: ExpressionNode[] = [];
    collectTargets(node.d.leftExpr, targets);

    let written: string[];
    let sources: ExpressionNode[];
    if (targets.length === 1) {
        if (comment.each || comment.shapes) {
            return undefined;
        }
        written = [comment.shape];
        sources = [node.d.rightExpr];
    } else {
        const right = node.d.rightExpr;
        const left = node.d.leftExpr.nodeType === ParseNodeType.TypeAnnotation ? node.d.leftExpr.d.valueExpr : node.d.leftExpr;
        if (
            right.nodeType !== ParseNodeType.Tuple ||
            left.nodeType !== ParseNodeType.Tuple ||
            left.d.items.length !== targets.length ||
            right.d.items.length !== targets.length
        ) {
            return undefined;
        }
        if (comment.each) {
            written = targets.map(() => comment.shape);
        } else if (comment.shapes && comment.shapes.length === targets.length) {
            written = comment.shapes;
        } else {
            return undefined;
        }
        sources = right.d.items;
    }

    for (let index = 0; index < sources.length; index++) {
        const type = getType(sources[index]);
        const inferred = type && isClassInstance(type) ? type.priv.tensorShape : undefined;
        const inferredShape = inferred !== undefined ? parseShape(inferred) : undefined;
        const writtenShape = parseShape(written[index]);
        if (!inferredShape || !writtenShape || !sameShape(inferredShape, writtenShape)) {
            return undefined;
        }
    }
    // The comment as written, spacing aside: `[B, T]`, `each [B, T]`, `[B, T+1], [B, T]`.
    const text = comment.each
        ? `each [${comment.shape}]`
        : `[${(comment.shapes ?? [comment.shape]).join('], [')}]`;
    return { start: comment.commentStart, end: comment.commentEnd, shape: text };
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
        getChildNodes(node).forEach((child) => child && visit(child));
    };
    visit(parseTree);
    return found;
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
