/*
 * variableSource.ts
 *
 * The code that gave a variable its value, for its hover: `block = model.blocks[2]`,
 * `for head in range(8):`. Where several assignments may have (an `if`, a loop), all of them.
 */

import * as AnalyzerNodeInfo from '../analyzer/analyzerNodeInfo';
import {
    FlowAssignment,
    FlowFlags,
    FlowLabel,
    FlowNode,
    FlowPostContextManagerLabel,
    FlowPostFinally,
    createKeyForReference,
} from '../analyzer/codeFlowTypes';
import { Declaration, DeclarationType } from '../analyzer/declaration';
import * as ParseTreeUtils from '../analyzer/parseTreeUtils';
import { getChildNodes } from '../analyzer/parseTreeWalker';
import { TypeEvaluator } from '../analyzer/typeEvaluatorTypes';
import { ProgramView } from '../common/extensibility';
import { TextRange } from '../common/textRange';
import { Uri } from '../common/uri/uri';
import { NameNode, ParseNode, ParseNodeType } from '../parser/parseNodes';

const maxStatements = 3;
const maxLines = 8;
const maxLineLength = 200;

// The statements that bind the variable as seen at `node`, one after another. `declarations` are
// the name's own, `resolvedDecl` the variable an imported name stands for.
export function getVariableSource(
    program: ProgramView,
    evaluator: TypeEvaluator,
    fileUri: Uri,
    node: NameNode,
    declarations: Declaration[],
    resolvedDecl: Declaration
): string | undefined {
    const nodeInfo = AnalyzerNodeInfo.getInfoReader(program);
    let targets: ParseNode[] = [];
    let uri = fileUri;

    const isMember = node.parent?.nodeType === ParseNodeType.MemberAccess && node.parent.d.member === node;
    const isKeyword = node.parent?.nodeType === ParseNodeType.Argument && node.parent.d.name === node;
    if (!isMember && !isKeyword) {
        const symbolId = evaluator.lookUpSymbolRecursive(node, node.d.value, /* honorCodeFlow */ true)?.symbol.id;
        targets = getReachingTargets(AnalyzerNodeInfo.getFlowNode(node, nodeInfo), node.d.value, symbolId);

        // A name of an outer scope (a global in a function, a variable of a notebook cell above)
        // has the value it's left with at the end of that scope.
        const outerDecl = declarations[0];
        if (targets.length === 0 && outerDecl.type === DeclarationType.Variable) {
            const scopeNode = ParseTreeUtils.getExecutionScopeNode(outerDecl.node, nodeInfo);
            if (scopeNode !== ParseTreeUtils.getExecutionScopeNode(node, nodeInfo)) {
                uri = outerDecl.uri;
                targets = getReachingTargets(
                    AnalyzerNodeInfo.getAfterFlowNode(scopeNode, nodeInfo),
                    node.d.value,
                    symbolId
                );
            }
        }
    }

    // An attribute or an imported variable: wherever it's assigned. A parameter that wasn't given
    // another value yet has nothing to show.
    if (resolvedDecl.type !== DeclarationType.Param && !targets.some((target) => getBindingRange(target))) {
        const decls = resolvedDecl === declarations[0] ? declarations : [resolvedDecl];
        uri = resolvedDecl.uri;
        targets = decls
            .filter((decl) => decl.type === DeclarationType.Variable && !decl.isDefinedBySlots && decl.uri.equals(uri))
            .map((decl) => decl.node);
    }

    // A stub only repeats the type.
    if (uri.hasExtension('.pyi')) {
        return undefined;
    }
    const text = program.getParseResults(uri)?.text;
    if (text === undefined) {
        return undefined;
    }

    // One statement can bind the name twice (`x, x = ...`).
    const ranges = new Map<number, BindingRange>();
    for (const target of targets) {
        const range = getBindingRange(target);
        if (range) {
            ranges.set(range.start, range);
        }
    }
    const statements = [...ranges.values()]
        .sort((a, b) => a.start - b.start)
        .map((range) => getStatementText(text, range));
    if (statements.length === 0) {
        return undefined;
    }
    const shown = statements.slice(-maxStatements);
    return (shown.length < statements.length ? ['...', ...shown] : shown).join('\n');
}

// The targets of the assignments to a name whose value may still be there at a point of the code.
function getReachingTargets(start: FlowNode | undefined, name: string, symbolId: number | undefined): ParseNode[] {
    const targets: ParseNode[] = [];
    const seen = new Set<number>();
    const pending = start ? [start] : [];
    while (pending.length > 0) {
        const flowNode = pending.pop()!;
        if (seen.has(flowNode.id)) {
            continue;
        }
        seen.add(flowNode.id);

        if (flowNode.flags & (FlowFlags.Unreachable | FlowFlags.Start)) {
            continue;
        }
        if (flowNode.flags & FlowFlags.Assignment) {
            const assignment = flowNode as FlowAssignment;
            if (assignment.targetSymbolId === symbolId && createKeyForReference(assignment.node) === name) {
                if (flowNode.flags & FlowFlags.Unbind) {
                    continue;
                }
                targets.push(assignment.node);
                // `total += x` and `model = model.cuda()` build on the value before: that one is
                // shown too.
                if (!usesPreviousValue(assignment.node, name)) {
                    continue;
                }
            }
        }
        if (flowNode.flags & (FlowFlags.BranchLabel | FlowFlags.LoopLabel)) {
            // The way out of a `with` that swallows exceptions: hardly any do.
            if (
                flowNode.flags & FlowFlags.PostContextManager &&
                !(flowNode as FlowPostContextManagerLabel).blockIfSwallowsExceptions
            ) {
                continue;
            }
            pending.push(...(flowNode as FlowLabel).antecedents);
            continue;
        }
        if (flowNode.flags & FlowFlags.PostFinally) {
            // After a `finally`, what came before it didn't raise.
            seen.add((flowNode as FlowPostFinally).preFinallyGate.id);
        }
        const antecedent = (flowNode as FlowNode & { antecedent?: FlowNode }).antecedent;
        if (antecedent) {
            pending.push(antecedent);
        }
    }
    return targets;
}

function usesPreviousValue(target: ParseNode, name: string): boolean {
    let node = target.parent;
    while (node?.nodeType === ParseNodeType.Tuple || node?.nodeType === ParseNodeType.TypeAnnotation) {
        node = node.parent;
    }
    if (node?.nodeType === ParseNodeType.AugmentedAssignment) {
        return true;
    }
    return node?.nodeType === ParseNodeType.Assignment && mentionsName(node.d.rightExpr, name);
}

function mentionsName(node: ParseNode, name: string): boolean {
    if (node.nodeType === ParseNodeType.Name) {
        // Not the attribute of `x.name` or the keyword of `f(name=x)`.
        const parent = node.parent;
        return (
            node.d.value === name &&
            !(parent?.nodeType === ParseNodeType.MemberAccess && parent.d.member === node) &&
            !(parent?.nodeType === ParseNodeType.Argument && parent.d.name === node)
        );
    }
    return getChildNodes(node).some((child) => !!child && mentionsName(child, name));
}

interface BindingRange {
    start: number;
    end: number;
    // A block's header (`for x in xs:`), up to its colon.
    isHeader?: boolean;
    // Part of a statement (`for x in xs` of a comprehension): a comment after it isn't about it.
    isPart?: boolean;
}

// What to show for a name (or attribute) being bound, undefined where the hover says it already
// (a parameter, an import, a declaration without a value).
function getBindingRange(target: ParseNode): BindingRange | undefined {
    let child = target;
    let node = target.parent;
    while (node) {
        const { start } = node;
        switch (node.nodeType) {
            case ParseNodeType.Name:
            case ParseNodeType.MemberAccess:
            case ParseNodeType.Tuple:
            case ParseNodeType.List:
            case ParseNodeType.Unpack:
            case ParseNodeType.TypeAnnotation:
            case ParseNodeType.WithItem:
                break;
            case ParseNodeType.Assignment:
                // a = b = value: the outer assignment has it all.
                if (node.parent?.nodeType !== ParseNodeType.Assignment) {
                    return { start, end: TextRange.getEnd(node) };
                }
                break;
            case ParseNodeType.AugmentedAssignment:
                return { start, end: TextRange.getEnd(node) };
            case ParseNodeType.AssignmentExpression:
                return { start: node.d.name.start, end: TextRange.getEnd(node.d.rightExpr), isPart: true };
            case ParseNodeType.ComprehensionFor:
                return { start, end: TextRange.getEnd(node), isPart: true };
            case ParseNodeType.For:
                return child === node.d.targetExpr
                    ? { start, end: TextRange.getEnd(node.d.iterableExpr), isHeader: true }
                    : undefined;
            case ParseNodeType.With:
                return {
                    start,
                    end: TextRange.getEnd(node.d.withItems[node.d.withItems.length - 1]),
                    isHeader: true,
                };
            case ParseNodeType.Except:
                return child === node.d.name ? { start, end: TextRange.getEnd(child), isHeader: true } : undefined;
            case ParseNodeType.PatternAs:
            case ParseNodeType.PatternCapture:
            case ParseNodeType.PatternClass:
            case ParseNodeType.PatternClassArgument:
            case ParseNodeType.PatternMapping:
            case ParseNodeType.PatternMappingExpandEntry:
            case ParseNodeType.PatternMappingKeyEntry:
            case ParseNodeType.PatternSequence:
                break;
            case ParseNodeType.Case:
                return {
                    start,
                    end: TextRange.getEnd(node.d.guardExpr ?? node.d.pattern),
                    isHeader: true,
                };
            default:
                return undefined;
        }
        child = node;
        node = node.parent;
    }
    return undefined;
}

// The statement as written, without its indentation, with the comment at the end of its line.
function getStatementText(text: string, range: BindingRange): string {
    let end = range.end;
    if (!range.isPart) {
        // The parens around a value may not be part of it.
        const rest = text.slice(end);
        const closing = range.isHeader ? /^[\s,)]*:/.exec(rest) : /^(?:\s*\))+/.exec(rest);
        end += closing?.[0].length ?? 0;
    }
    let statement = text.slice(range.start, end);
    if (!range.isPart) {
        const comment = /^[ \t]*;?[ \t]*(#[^\r\n]*)/.exec(text.slice(end));
        if (comment) {
            statement += '  ' + comment[1].trimEnd();
        }
    }

    const lineStart = Math.max(text.lastIndexOf('\n', range.start - 1), text.lastIndexOf('\r', range.start - 1)) + 1;
    const indent = /^[ \t]*/.exec(text.slice(lineStart, range.start))![0];
    const lines = statement
        .split(/\r\n|\r|\n/)
        .map((line, index) => (index > 0 && line.startsWith(indent) ? line.slice(indent.length) : line))
        .map((line) => (line.length > maxLineLength ? line.slice(0, maxLineLength) + '...' : line));
    return (lines.length > maxLines ? [...lines.slice(0, maxLines), '...'] : lines).join('\n');
}
