/*
 * simpleNamespaces.ts
 *
 * Special-case logic for types.SimpleNamespace. Its attributes are kept on the
 * instance type as known entries, the way a dict's string keys are (see
 * frozenDicts.ts): SimpleNamespace(host='h', port=1) prints as
 * SimpleNamespace[{host: str, port: int}], and ns.port is int.
 *
 * The attributes come from the constructor's keyword arguments, a mapping with
 * known keys (3.13+), and **unpacked dicts with known keys. Code flow analysis
 * applies the writes and deletions it can follow (ns.x = ..., del ns.x); wherever
 * it can't follow the namespace, it's a plain SimpleNamespace, whose attributes are
 * Any, as today. Reading an attribute the known entries don't have is an error.
 * The shape is never written in annotations: for a declared shape, use a Protocol,
 * which a namespace with matching attributes is assignable to.
 */

import { ArgCategory, CallNode, ExpressionNode, NameNode, ParseNode, ParseNodeType } from '../parser/parseNodes';
import { Declaration, DeclarationType } from './declaration';
import { isNodeContainedWithin } from './parseTreeUtils';
import { ParseTreeWalker } from './parseTreeWalker';
import { getEntriesFromArgs, stripLiteralsInTuples } from './frozenDicts';
import { Arg, TypeEvaluator } from './typeEvaluatorTypes';
import { ClassType, isClassInstance, Type, UnknownType } from './types';
import { getProtocolSymbols, isTupleClass, lookUpObjectMember, mapSubtypes, specializeTupleClass } from './typeUtils';

export function isSimpleNamespaceInstance(type: Type): type is ClassType {
    return isClassInstance(type) && ClassType.isSimpleNamespace(type);
}

// Called with the result of a call to the SimpleNamespace constructor. If every
// attribute name passed to it is known, returns the result with its attributes
// attached as known entries.
export function applySimpleNamespaceEntries(evaluator: TypeEvaluator, argList: Arg[], returnType: Type): Type {
    if (!isSimpleNamespaceInstance(returnType)) {
        return returnType;
    }

    if (argList.length === 0) {
        return ClassType.cloneForKnownEntries(returnType, new Map());
    }

    const objectType = evaluator.getBuiltInObject(argList[0].valueExpression ?? argList[0].node!, 'object');
    const result = getEntriesFromArgs(
        evaluator,
        argList,
        objectType,
        /* allowInexact */ true,
        /* expectedType */ undefined
    );
    if (!result) {
        return returnType;
    }

    return ClassType.cloneForKnownEntries(returnType, result.entries, result.origins);
}

// Applies ns.name = value (assignedType), del ns.name (isDelete), or a write of an
// unknown value (as in "for ns.name in ...") to the known attributes of the
// namespaces in the type. A new attribute's origin (for go-to-definition) is the
// name written.
export function applySimpleNamespaceAttributeWrite(
    type: Type,
    nameNode: NameNode,
    assignedType: Type | undefined,
    isDelete: boolean
): Type {
    const name = nameNode.d.value;
    return mapSubtypes(type, (subtype) => {
        if (!isSimpleNamespaceInstance(subtype) || !subtype.priv.knownEntries) {
            return subtype;
        }

        const entries = new Map(subtype.priv.knownEntries);
        if (isDelete) {
            entries.delete(name);
            return ClassType.cloneForKnownEntries(subtype, entries);
        }

        const origins = new Map(subtype.priv.knownEntryOrigins);
        if (!entries.has(name)) {
            origins.set(name, nameNode);
        }
        entries.set(name, assignedType ?? UnknownType.create());
        return ClassType.cloneForKnownEntries(subtype, entries, origins);
    });
}

export function hasSimpleNamespaceWithKnownEntries(type: Type): boolean {
    let found = false;
    mapSubtypes(type, (subtype) => {
        if (isSimpleNamespaceInstance(subtype) && subtype.priv.knownEntries) {
            found = true;
        }
        return subtype;
    });
    return found;
}

// Called with the result of a call to the builtin vars(). vars(ns) is the
// namespace's __dict__, so it has the namespace's attributes as known entries:
// dict[{'host': str, 'port': int}].
export function applyVarsCall(evaluator: TypeEvaluator, node: CallNode, returnType: Type): Type {
    if (
        node.d.args.length !== 1 ||
        node.d.args[0].d.name ||
        node.d.args[0].d.argCategory !== ArgCategory.Simple ||
        !isClassInstance(returnType) ||
        !ClassType.isBuiltIn(returnType, 'dict')
    ) {
        return returnType;
    }

    const argType = evaluator.getTypeOfExpression(node.d.args[0].d.valueExpr).type;
    if (isSimpleNamespaceInstance(argType) && argType.priv.knownEntries) {
        return ClassType.cloneForKnownEntries(
            returnType,
            new Map(argType.priv.knownEntries),
            argType.priv.knownEntryOrigins
        );
    }

    const protocolEntries = getProtocolDataAttributes(evaluator, argType);
    return protocolEntries ? ClassType.cloneForKnownEntries(returnType, protocolEntries) : returnType;
}

// vars(x) where x is a Protocol: its data attributes (name: type), as the object's
// __dict__ holds them when it is a namespace or a plain instance. Methods, properties
// and ClassVars live on the class, so they aren't entries. An object that satisfies
// the Protocol another way (a property, __slots__) isn't caught, as elsewhere for a
// Protocol; extra attributes the object has are fine, as for any shape.
function getProtocolDataAttributes(evaluator: TypeEvaluator, type: Type): Map<string, Type> | undefined {
    if (!isClassInstance(type) || !ClassType.isProtocolClass(type)) {
        return undefined;
    }

    const entries = new Map<string, Type>();
    getProtocolSymbols(type).forEach((member, name) => {
        const declarations = member.symbol.getDeclarations();
        if (
            member.isClassVar ||
            (name.startsWith('__') && name.endsWith('__')) ||
            declarations.length === 0 ||
            !declarations.every((decl) => decl.type === DeclarationType.Variable)
        ) {
            return;
        }
        const specializedMember = lookUpObjectMember(type, name);
        entries.set(name, specializedMember ? evaluator.getTypeOfMember(specializedMember) : UnknownType.create());
    });

    return entries.size > 0 ? entries : undefined;
}

// Code flow analysis: the type of a namespace after setattr(ns, 'name', value) or
// delattr(ns, 'name'). With a name that isn't a string literal, any attribute may
// have changed, so the known attributes are forgotten.
export function applySimpleNamespaceAttrCall(evaluator: TypeEvaluator, type: Type, node: CallNode): Type {
    const isDelete = node.d.leftExpr.nodeType === ParseNodeType.Name && node.d.leftExpr.d.value === 'delattr';
    const nameArg = node.d.args[1];
    const valueArg = isDelete ? undefined : node.d.args[2];
    const nameExpr = nameArg?.d.valueExpr;
    const name =
        nameArg &&
        !nameArg.d.name &&
        nameArg.d.argCategory === ArgCategory.Simple &&
        nameExpr?.nodeType === ParseNodeType.StringList
            ? nameExpr.d.strings.map((s) => s.d.value).join('')
            : undefined;

    if (
        name === undefined ||
        (!isDelete && (!valueArg || valueArg.d.name || valueArg.d.argCategory !== ArgCategory.Simple))
    ) {
        return mapSubtypes(type, (subtype) =>
            isSimpleNamespaceInstance(subtype) && subtype.priv.knownEntries
                ? ClassType.cloneForKnownEntries(subtype, undefined)
                : subtype
        );
    }

    const assignedType = valueArg
        ? evaluator.useSpeculativeMode(valueArg.d.valueExpr, () => evaluator.getTypeOfExpression(valueArg.d.valueExpr))
              .type
        : undefined;
    return mapSubtypes(type, (subtype) => {
        if (!isSimpleNamespaceInstance(subtype) || !subtype.priv.knownEntries) {
            return subtype;
        }
        const entries = new Map(subtype.priv.knownEntries);
        if (isDelete) {
            entries.delete(name);
        } else {
            entries.set(name, stripLiteralsInTuples(evaluator, assignedType!));
        }
        return ClassType.cloneForKnownEntries(subtype, entries);
    });
}

// A loop over several namespaces, `for v in (a, b): v.name = ...`, gives each of them
// the attribute. These are the items a for loop's iterable lists: a non-empty tuple
// or list literal, or a name bound once, to a tuple literal (`versions = (a, b)`,
// then `for v in versions:`). Not to a list: it may have been emptied since.
// getDeclarations gives a name's declarations.
export function getLoopIterableItems(
    iterable: ExpressionNode,
    getDeclarations: (name: NameNode) => Declaration[] | undefined
): ExpressionNode[] | undefined {
    if (iterable.nodeType === ParseNodeType.Name) {
        const declarations = getDeclarations(iterable);
        if (declarations?.length !== 1 || declarations[0].type !== DeclarationType.Variable) {
            return undefined;
        }
        const declNode = declarations[0].node;
        const assignment = declNode.parent;
        if (assignment?.nodeType !== ParseNodeType.Assignment || assignment.d.leftExpr !== declNode) {
            return undefined;
        }
        if (assignment.d.rightExpr.nodeType !== ParseNodeType.Tuple) {
            return undefined;
        }
        iterable = assignment.d.rightExpr;
    }

    if (iterable.nodeType !== ParseNodeType.Tuple && iterable.nodeType !== ParseNodeType.List) {
        return undefined;
    }
    const items = iterable.d.items;
    const isPlain = items.every(
        (item) => item.nodeType !== ParseNodeType.Unpack && item.nodeType !== ParseNodeType.Comprehension
    );
    return items.length > 0 && isPlain ? items : undefined;
}

// For v in a write to v.name: when v is the target of a for loop around the write,
// over items getLoopIterableItems can list, those items and the loop's iterable
// (`versions` in `for v in versions:`, whose namespaces get the write too, so a later
// loop over it sees the attribute). Undefined elsewhere: when
// the write isn't in the loop's body (or is in a function, lambda or class inside
// it), and when the loop can break or continue, which can skip the write for some
// of its items.
export function getLoopOfTarget(
    nameNode: NameNode,
    getDeclarations: (name: NameNode) => Declaration[] | undefined
): { items: ExpressionNode[]; iterable: ExpressionNode } | undefined {
    let curNode = nameNode.parent;
    while (curNode) {
        if (
            curNode.nodeType === ParseNodeType.Function ||
            curNode.nodeType === ParseNodeType.Lambda ||
            curNode.nodeType === ParseNodeType.Class ||
            curNode.nodeType === ParseNodeType.Module
        ) {
            return undefined;
        }
        if (
            curNode.nodeType === ParseNodeType.For &&
            curNode.d.targetExpr.nodeType === ParseNodeType.Name &&
            curNode.d.targetExpr.d.value === nameNode.d.value
        ) {
            if (!isNodeContainedWithin(nameNode, curNode.d.forSuite) || canSkipWrite(curNode.d.forSuite)) {
                return undefined;
            }
            const items = getLoopIterableItems(curNode.d.iterableExpr, getDeclarations);
            return items ? { items, iterable: curNode.d.iterableExpr } : undefined;
        }
        curNode = curNode.parent;
    }
    return undefined;
}

// Does the suite have a break or continue of its own loop (not of a loop inside it)?
function canSkipWrite(node: ParseNode): boolean {
    let found = false;
    class BreakFinder extends ParseTreeWalker {
        override visitBreak(): boolean {
            found = true;
            return false;
        }
        override visitContinue(): boolean {
            found = true;
            return false;
        }
        override visitFor(): boolean {
            return false;
        }
        override visitWhile(): boolean {
            return false;
        }
        override visitFunction(): boolean {
            return false;
        }
        override visitLambda(): boolean {
            return false;
        }
        override visitClass(): boolean {
            return false;
        }
    }
    new BreakFinder().walk(node);
    return found;
}

// Applies a change (applyChange, a write to the namespaces in a type) to the
// namespaces a tuple holds.
export function applyToContainedNamespaces(type: Type, applyChange: (type: Type) => Type): Type {
    return mapSubtypes(type, (subtype) => {
        if (!isClassInstance(subtype)) {
            return subtype;
        }
        if (isTupleClass(subtype) && subtype.priv.tupleTypeArgs) {
            return specializeTupleClass(
                subtype,
                subtype.priv.tupleTypeArgs.map((arg) => ({ ...arg, type: applyChange(arg.type) }))
            );
        }
        return subtype;
    });
}

// Whether the type is a tuple that holds namespaces.
export function hasContainedNamespaces(type: Type): boolean {
    let found = false;
    applyToContainedNamespaces(type, (elementType) => {
        if (hasSimpleNamespaceWithKnownEntries(elementType)) {
            found = true;
        }
        return elementType;
    });
    return found;
}

// The type without the known attributes of the namespaces a tuple holds.
export function removeContainedNamespaceEntries(type: Type): Type {
    return applyToContainedNamespaces(type, (elementType) =>
        mapSubtypes(elementType, (subtype) =>
            isSimpleNamespaceInstance(subtype) && subtype.priv.knownEntries
                ? ClassType.cloneForKnownEntries(subtype, undefined)
                : subtype
        )
    );
}
