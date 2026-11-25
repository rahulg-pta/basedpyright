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

import { ParseNode, ParseNodeType, ShapeComment, FunctionNode, ParameterNode } from '../parser/parseNodes';
import { getDocString } from './parseTreeUtils';
import { ClassType, Type, isClassInstance } from './types';
import { isTupleClass, mapSubtypes, specializeTupleClass } from './typeUtils';

// Gives the tensors in a type the shape: the type itself, the subtypes of a union, and
// with `each`, every element of a tuple (`x, y = a, b  # each [B T]`).
export function applyShapeComment(type: Type, comment: ShapeComment): Type {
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
// annotation (`x: Tensor  # [B]`). A name inside a tuple target only takes an `each`
// comment, and the caller gets the comment with `each` dropped, for the one name.
export function getShapeCommentForTarget(nameNode: ParseNode): ShapeComment | undefined {
    let node: ParseNode = nameNode;
    let inTuple = false;

    while (node.parent) {
        const parent: ParseNode = node.parent;
        if (parent.nodeType === ParseNodeType.Tuple || parent.nodeType === ParseNodeType.List) {
            inTuple = true;
        } else if (parent.nodeType === ParseNodeType.TypeAnnotation) {
            if (parent.d.valueExpr !== node) {
                return undefined;
            }
            if (parent.d.shapeComment) {
                return pickComment(parent.d.shapeComment, inTuple);
            }
        } else if (parent.nodeType === ParseNodeType.Assignment) {
            if (parent.d.leftExpr !== node) {
                return undefined;
            }
            return parent.d.shapeComment ? pickComment(parent.d.shapeComment, inTuple) : undefined;
        } else if (parent.nodeType !== ParseNodeType.MemberAccess || parent.d.member !== node) {
            return undefined;
        }
        node = parent;
    }

    return undefined;
}

function pickComment(comment: ShapeComment, inTuple: boolean): ShapeComment | undefined {
    if (inTuple) {
        return comment.each ? { shape: comment.shape, each: false } : undefined;
    }
    return comment.each ? undefined : comment;
}

// A parameter's shape from its function's docstring: a line `name: [shape]`.
export function getParamShapeFromDocstring(paramNode: ParameterNode): string | undefined {
    const name = paramNode.d.name?.d.value;
    const functionNode = paramNode.parent;
    if (!name || functionNode?.nodeType !== ParseNodeType.Function) {
        return undefined;
    }
    const docString = getDocString((functionNode as FunctionNode).d.suite.d.statements);
    if (!docString) {
        return undefined;
    }
    for (const line of docString.split(/\r?\n/)) {
        const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[([^\]]*)\]/);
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
