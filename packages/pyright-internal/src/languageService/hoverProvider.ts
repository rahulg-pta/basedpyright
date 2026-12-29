/*
 * hoverProvider.ts
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 * Author: Eric Traut
 *
 * Logic that maps a position within a Python program file into
 * markdown text that is displayed when the user hovers over that
 * position within a smart editor.
 */

import { CancellationToken, Hover, MarkupKind } from 'vscode-languageserver';

import * as AnalyzerNodeInfo from '../analyzer/analyzerNodeInfo';
import {
    Declaration,
    DeclarationType,
    FunctionDeclaration,
    VariableDeclaration,
    isUnresolvedAliasDeclaration,
} from '../analyzer/declaration';
import { getNameNodeForDeclaration } from '../analyzer/declarationUtils';
import * as ParseTreeUtils from '../analyzer/parseTreeUtils';
import { SourceMapper } from '../analyzer/sourceMapper';
import { SynthesizedTypeInfo } from '../analyzer/symbol';
import { isBuiltInModule } from '../analyzer/typeDocStringUtils';
import { PrintTypeOptions, TypeEvaluator, TypeResult } from '../analyzer/typeEvaluatorTypes';
import { getCallBindings, getDimReadBy, getTypeBeforeComment } from '../analyzer/tensorShapes';
import { forEachDeclaration, getTypeOfOperatorNode } from '../analyzer/typeResultUtils';
import { convertToInstance, doForEachSubtype, isMaybeDescriptorInstance } from '../analyzer/typeUtils';
import {
    ClassType,
    FunctionType,
    Type,
    TypeCategory,
    UnknownType,
    combineTypes,
    getTypeAliasInfo,
    isAnyOrUnknown,
    isClassInstance,
    isFunction,
    isFunctionOrOverloaded,
    isInstantiableClass,
    isModule,
    isOverloaded,
    isParamSpec,
    isTypeVar,
    isUnion,
} from '../analyzer/types';
import { throwIfCancellationRequested } from '../common/cancellationUtils';
import { SignatureDisplayType } from '../common/configOptions';
import { assertNever, fail } from '../common/debug';
import { ProgramView } from '../common/extensibility';
import { convertOffsetToPosition, convertPositionToOffset } from '../common/positionUtils';
import { ServiceProvider } from '../common/serviceProvider';
import { Position, Range, TextRange } from '../common/textRange';
import { Uri } from '../common/uri/uri';
import {
    ArgCategory,
    AugmentedAssignmentNode,
    BinaryOperationNode,
    CallNode,
    ParamCategory,
    ExpressionNode,
    FunctionNode,
    IndexNode,
    NameNode,
    ParseNode,
    ParseNodeType,
    StringNode,
    UnaryOperationNode,
} from '../parser/parseNodes';
import { getArgumentNode, getInfoNode, improveNodeByOffset, isLiteralNode, nodeRange } from '../parser/parseNodeUtils';
import { ParseFileResults } from '../parser/parser';
import { TokenType } from '../parser/tokenizerTypes';
import {
    getClassAndConstructorTypes,
    getConstructorDocInfo,
    getConstructorTooltip,
    getDocumentationPartsForTypeAndDeclWithSource,
    getModuleHoverText,
    getToolTipForType,
    getTypeForToolTip,
    getWrappedFunctionType,
} from './tooltipUtils';
import { VariableSource, confirmedShapesLanguage, getFunctionSource, getVariableSource } from './variableSource';

export interface HoverTextPart {
    python?: boolean;
    // The code block's language, when not plain python.
    language?: string;
    text: string;
}

export interface HoverResults {
    parts: HoverTextPart[];
    range: Range;
}

export function convertHoverResults(hoverResults: HoverResults | null, format: MarkupKind): Hover | null {
    if (!hoverResults) {
        return null;
    }

    const markupString = hoverResults.parts
        .map((part) => {
            if (part.python) {
                if (format === MarkupKind.Markdown) {
                    return '```' + (part.language ?? 'python') + '\n' + part.text + '\n```\n';
                } else if (format === MarkupKind.PlainText) {
                    return part.text + '\n\n';
                } else {
                    fail(`Unsupported markup type: ${format}`);
                }
            }
            return part.text;
        })
        .join('')
        .trimEnd();

    return {
        contents: {
            kind: format,
            value: markupString,
        },
        range: hoverResults.range,
    };
}

function getDocumentationSeparator(previousPart: HoverTextPart): string {
    if (previousPart.python) {
        return '---\n';
    }

    if (previousPart.text.endsWith('\n\n')) {
        return '---\n';
    }

    if (previousPart.text.endsWith('\n')) {
        return '\n---\n';
    }

    return '\n\n---\n';
}

export function addParameterResultsPart(
    serviceProvider: ServiceProvider,
    paramNameNode: NameNode,
    resolvedDecl: Declaration | undefined,
    format: MarkupKind,
    parts: HoverTextPart[]
) {
    // See if we have a docstring for the parent function.
    let docString: string | undefined = undefined;
    const funcNode = ParseTreeUtils.getEnclosingFunction(resolvedDecl?.node || paramNameNode);
    if (funcNode) {
        docString = ParseTreeUtils.getDocString(funcNode?.d.suite?.d.statements ?? []);
        if (docString) {
            // Compute the docstring now.
            docString = serviceProvider
                .docStringService()
                .extractParameterDocumentation(docString, paramNameNode.d.value, format);
        }
    }
    if (!docString) {
        return;
    }

    parts.push({
        python: false,
        text: docString,
    });
}

function addReturnResultsPart(
    serviceProvider: ServiceProvider,
    functionNode: FunctionNode,
    format: MarkupKind,
    parts: HoverTextPart[]
) {
    // See if we have a docstring for the function whose return arrow is being hovered.
    const docString = ParseTreeUtils.getDocString(functionNode.d.suite?.d.statements ?? []);
    if (!docString) {
        return;
    }

    const returnDoc = serviceProvider.docStringService().extractReturnDocumentation(docString, format);
    if (!returnDoc) {
        return;
    }

    parts.push({
        python: false,
        text: returnDoc,
    });
}

// Returns true only when non-empty rendered documentation is appended to parts.
// A source docstring can still return false when rendering produces no content.
export function addDocumentationResultsPart(
    serviceProvider: ServiceProvider,
    docString: string | undefined,
    format: MarkupKind,
    parts: HoverTextPart[],
    resolvedDecl: Declaration | undefined,
    forceLiteralOverride?: boolean,
    sourceFileUri?: Uri
): boolean {
    if (!docString) {
        return false;
    }

    if (format === MarkupKind.Markdown) {
        const documentationUri = resolvedDecl?.uri ?? sourceFileUri;
        const forceLiteral = forceLiteralOverride ?? isBuiltInModule(documentationUri);
        const markDown = serviceProvider
            .docStringService()
            .convertDocStringToMarkdown(docString, forceLiteral, documentationUri);
        if (!markDown.trim()) {
            return false;
        }

        if (parts.length > 0) {
            parts.push({ text: getDocumentationSeparator(parts[parts.length - 1]) });
        }

        parts.push({ text: markDown, python: false });
        return true;
    }

    if (format === MarkupKind.PlainText) {
        const plainText = serviceProvider.docStringService().convertDocStringToPlainText(docString);
        if (!plainText.trim()) {
            return false;
        }

        parts.push({ text: plainText, python: false });
        return true;
    }

    fail(`Unsupported markup type: ${format}`);
}

export function getVariableTypeText(
    evaluator: TypeEvaluator,
    declaration: VariableDeclaration | undefined,
    name: string,
    type: Type,
    typeNode: ExpressionNode,
    functionSignatureDisplay: SignatureDisplayType,
    sourceMapper?: SourceMapper,
    isTypedDictKey: boolean = false
) {
    let label = isTypedDictKey ? 'key' : 'variable';
    if (declaration) {
        label = declaration.isConstant || evaluator.isFinalVariableDeclaration(declaration) ? 'constant' : label;
    }

    let typeVarName: string | undefined;

    if (type.props?.typeAliasInfo && typeNode.nodeType === ParseNodeType.Name) {
        const typeAliasInfo = getTypeAliasInfo(type);
        if (typeAliasInfo?.shared.name === typeNode.d.value) {
            if (isTypeVar(type)) {
                label = isParamSpec(type) ? 'param spec' : 'type variable';
                typeVarName = type.shared.name;
            } else {
                // Handle type aliases specially.
                const typeText = evaluator.printType(convertToInstance(getTypeForToolTip(evaluator, typeNode)), {
                    expandTypeAlias: true,
                    multilineKnownEntries: true,
                });

                return `(type) ${name} = ` + typeText;
            }
        }
    }

    // An nn.Module shows its class with what calling it does, in a call or not:
    // `lm_head: Linear(input: Tensor[..., E]) -> Tensor[B, T, V]`.
    if (isClassInstance(type) || isUnion(type)) {
        const callNode = typeNode.nodeType === ParseNodeType.Name ? ParseTreeUtils.getCallForName(typeNode) : undefined;
        const moduleText = getModuleHoverText(evaluator, type, typeNode, callNode);
        if (moduleText) {
            return `(${label}) ${name}: ${moduleText}`;
        }
    }

    // Something called shows the call's signature: a name (`model(x)`) or an attribute
    // (`self.attn(x)`: forward's signature, with its shapes).
    const isCalled =
        typeNode.parent?.nodeType === ParseNodeType.Call ||
        (typeNode.nodeType === ParseNodeType.Name && !!ParseTreeUtils.getCallForName(typeNode));
    if (type.category === TypeCategory.Function || type.category === TypeCategory.Overloaded || isCalled) {
        return getToolTipForType(
            type,
            label,
            name,
            evaluator,
            /* isProperty */ false,
            functionSignatureDisplay,
            typeNode,
            sourceMapper,
            /* multilineKnownEntries */ true
        );
    }

    const typeText =
        typeVarName ??
        name + ': ' + evaluator.printType(getTypeForToolTip(evaluator, typeNode), { multilineKnownEntries: true });

    return `(${label}) ` + typeText;
}

export class HoverProvider {
    private readonly _parseResults: ParseFileResults | undefined;
    private readonly _sourceMapper: SourceMapper;

    constructor(
        private readonly _program: ProgramView,
        private readonly _fileUri: Uri,
        private readonly _position: Position,
        private readonly _format: MarkupKind,
        private readonly _token: CancellationToken,
        private readonly _showConfirmedShapes = false
    ) {
        this._parseResults = this._program.getParseResults(this._fileUri);
        this._sourceMapper = this._program.getSourceMapper(this._fileUri, this._token, /* mapCompiled */ true);
    }

    getHover(): Hover | null {
        return convertHoverResults(this._getHoverResult(), this._format);
    }

    static getPrimaryDeclaration(declarations: Declaration[]) {
        // In most cases, it's best to treat the first declaration as the
        // "primary". This works well for properties that have setters
        // which often have doc strings on the getter but not the setter.
        // The one case where using the first declaration doesn't work as
        // well is the case where an import statement within an __init__.py
        // file uses the form "from .A import A". In this case, if we use
        // the first declaration, it will show up as a module rather than
        // the imported symbol type.
        const primaryDeclaration = declarations[0];
        if (primaryDeclaration.type === DeclarationType.Alias && declarations.length > 1) {
            return declarations[1];
        } else if (
            primaryDeclaration.type === DeclarationType.Variable &&
            declarations.length > 1 &&
            primaryDeclaration.isDefinedBySlots
        ) {
            // Slots cannot have docstrings, so pick the secondary.
            return declarations[1];
        }

        return primaryDeclaration;
    }

    private get _evaluator(): TypeEvaluator {
        return this._program.evaluator!;
    }

    private get _functionSignatureDisplay() {
        return this._program.configOptions.functionSignatureDisplay;
    }

    private _getHoverResult(): HoverResults | null {
        throwIfCancellationRequested(this._token);

        if (!this._parseResults) {
            return null;
        }

        const offset = convertPositionToOffset(this._position, this._parseResults.tokenizerOutput.lines);
        if (offset === undefined) {
            return null;
        }

        const baseNode = ParseTreeUtils.findNodeByOffset(
            this._parseResults.parserOutput.parseTree,
            offset,
            AnalyzerNodeInfo.getInfoReader(this._program)
        );
        if (baseNode === undefined) {
            return null;
        }
        // A subscript's bracket or an operator gives its index or operation, though the bracket's
        // offset is also the end of the name or number before it.
        const operationNode = this._getOperationAtToken(baseNode, offset);
        const isBaseLiteral = !operationNode && isLiteralNode(baseNode);
        const argumentNode = getArgumentNode(baseNode);

        // Go up the parse tree until we find a node that we can determine a hover message for.
        let currentNode: ParseNode | undefined = operationNode ?? improveNodeByOffset(baseNode, offset);
        // When hovering over the key of a `TypedDict` item access, use the argument for highlighting.
        let rangeOverride: ParseNode | undefined = undefined;
        while (currentNode) {
            const infoNode = getInfoNode(currentNode);

            const parts: HoverTextPart[] = [];

            switch (infoNode.nodeType) {
                case ParseNodeType.Name: {
                    const declInfo = this._evaluator.getDeclInfoForNameNode(infoNode);
                    const declarations = declInfo?.decls;

                    if (declarations && declarations.length > 0) {
                        const primaryDeclaration = HoverProvider.getPrimaryDeclaration(declarations);
                        this._addResultsForDeclaration(
                            parts,
                            primaryDeclaration,
                            infoNode,
                            /* isTypedDictKey */ false,
                            declarations
                        );
                    } else if (declInfo && declInfo.synthesizedTypes.length > 0) {
                        const nameNode = infoNode;
                        declInfo?.synthesizedTypes.forEach((type) => {
                            this._addResultsForSynthesizedType(parts, type, nameNode);
                        });
                        const documentationAdded = this._addDocumentationPart(
                            parts,
                            infoNode,
                            /* resolvedDecl */ undefined
                        );
                        if (!documentationAdded) {
                            this._addDocumentationForSynthesizedTypes(parts, declInfo.synthesizedTypes);
                        }
                    } else if (!infoNode.parent || infoNode.parent.nodeType !== ParseNodeType.ModuleName) {
                        // If we had no declaration, see if we can provide a minimal tooltip. We'll skip
                        // this if it's part of a module name, since a module name part with no declaration
                        // is a directory (a namespace package), and we don't want to provide any hover
                        // information in that case.
                        const keywordEntryType = this._getSimpleNamespaceKeywordEntryType(infoNode);
                        if (parts.length === 0 && keywordEntryType) {
                            // A keyword of a call that builds a SimpleNamespace names one of its
                            // attributes: show that attribute's type, not the **kwargs parameter's.
                            this._addResultsPart(
                                parts,
                                `(variable) ${infoNode.d.value}: ${this._evaluator.printType(keywordEntryType, {
                                    multilineKnownEntries: true,
                                })}`,
                                /* python */ true
                            );
                        } else if (parts.length === 0) {
                            const type = this._getType(infoNode);
                            let typeText: string;
                            if (isModule(type)) {
                                // Handle modules specially because submodules aren't associated with
                                // declarations, but we want them to be presented in the same way as
                                // the top-level module, which does have a declaration.
                                typeText = '(module) ' + infoNode.d.value;
                            } else {
                                let label = 'function';
                                let isProperty = false;

                                if (this._isSimpleNamespaceAttribute(infoNode)) {
                                    // A SimpleNamespace's attribute has no declaration: label it
                                    // as an instance attribute is labelled.
                                    label = 'variable';
                                } else if (isMaybeDescriptorInstance(type, /* requireSetter */ false)) {
                                    isProperty = true;
                                    label = 'property';
                                }

                                typeText = getToolTipForType(
                                    type,
                                    label,
                                    infoNode.d.value,
                                    this._evaluator,
                                    isProperty,
                                    this._functionSignatureDisplay,
                                    /* typeNode */ undefined,
                                    /* sourceMapper */ undefined,
                                    /* multilineKnownEntries */ true
                                );
                            }

                            this._addResultsPart(parts, typeText, /* python */ true);
                            this._addDocumentationPart(parts, infoNode, /* resolvedDecl */ undefined);
                        }
                    }
                    this._prependCallLine(parts, infoNode);
                    break;
                }
                case ParseNodeType.String: {
                    const type = this._evaluator.getExpectedType(infoNode)?.type;
                    if (type !== undefined) {
                        this._tryAddPartsForTypedDictKey(infoNode, type, parts);
                    }
                    break;
                }
                case ParseNodeType.UnaryOperation:
                case ParseNodeType.BinaryOperation:
                case ParseNodeType.AugmentedAssignment:
                case ParseNodeType.Index: {
                    const { isTypedDictItem } = this._addResultsForTypeResult(
                        parts,
                        getTypeOfOperatorNode(this._evaluator, infoNode),
                        argumentNode !== undefined
                    );
                    // A tensor or numpy array: what the expression gives, in place of the dunder
                    // method it calls (whose declared return wouldn't show a worked-out shape).
                    if (!isBaseLiteral && !isTypedDictItem && this._isShapedArrayResult(infoNode)) {
                        parts.length = 0;
                        this._addResultLineForOperation(parts, infoNode);
                    }
                    if (isBaseLiteral && !isTypedDictItem) {
                        // no hover message for literals unless they reference TypedDict keys,
                        // or the known keys of a frozendict
                        if (
                            infoNode.nodeType !== ParseNodeType.Index ||
                            !this._tryAddPartsForFrozenDictKey(infoNode, parts)
                        ) {
                            return null;
                        }
                        rangeOverride = argumentNode;
                    }
                    if (isTypedDictItem) {
                        rangeOverride = argumentNode;
                    }
                    break;
                }
                case ParseNodeType.Call: {
                    if (isBaseLiteral) {
                        // no hover message for literals
                        return null;
                    }
                    const result = this._evaluator.getTypeResult(infoNode);
                    if (result) this._addResultsForTypeResult(parts, result, argumentNode !== undefined);
                    break;
                }
                case ParseNodeType.Function: {
                    // Hovering over the `->` return-type arrow shows the function's return documentation.
                    const token = ParseTreeUtils.getTokenOverlapping(this._parseResults.tokenizerOutput.tokens, offset);
                    if (token?.type === TokenType.Arrow) {
                        addReturnResultsPart(this._program.serviceProvider, infoNode, this._format, parts);
                    }
                }
            }

            if (parts.length > 0) {
                // Extend the range highlighted when hovering, including the whole assignment (`__setitem__`)
                // or the whole `del` statement (`__delitem__` with a single target).
                // Without this, the hover message is shown when hovering over the entire assignment
                // or single-target `del` statement (unless blocked), but only the subscription is highlighted.
                let rangeNode = infoNode;
                if (
                    infoNode.nodeType === ParseNodeType.Index &&
                    ((infoNode.parent?.nodeType === ParseNodeType.Assignment &&
                        infoNode.parent.d.leftExpr === infoNode) ||
                        (infoNode.parent?.nodeType === ParseNodeType.Del && infoNode.parent.d.targets.length === 1))
                ) {
                    rangeNode = infoNode.parent;
                }

                const range = nodeRange(rangeOverride ?? rangeNode);
                return {
                    parts,
                    range: {
                        start: convertOffsetToPosition(range.start, this._parseResults.tokenizerOutput.lines),
                        end: convertOffsetToPosition(TextRange.getEnd(range), this._parseResults.tokenizerOutput.lines),
                    },
                };
            }

            // In an assignment, the parents represent sub-assignments, i.e. for an assignment `a = b = 2`,
            // if `currentNode` represents the assignment to `a`, its parent represents the assignment to `b`.
            // Therefore, going to the parent to determine a hover message is not sensible for assignments.
            if (currentNode.nodeType === ParseNodeType.Assignment) {
                break;
            }
            currentNode = currentNode.parent;
        }

        return null;
    }

    // The SimpleNamespace a call builds, given its callee (SimpleNamespace or types.SimpleNamespace),
    // when the result has known attributes.
    private _getSimpleNamespaceCallResultType(node: NameNode): ClassType | undefined {
        let callee: ExpressionNode = node;
        if (node.parent?.nodeType === ParseNodeType.MemberAccess && node.parent.d.member === node) {
            callee = node.parent;
        }
        const call = callee.parent;
        if (call?.nodeType !== ParseNodeType.Call || call.d.leftExpr !== callee) {
            return undefined;
        }
        const resultType = this._evaluator.getType(call);
        if (
            resultType &&
            isClassInstance(resultType) &&
            ClassType.isSimpleNamespace(resultType) &&
            resultType.priv.knownEntries
        ) {
            return resultType;
        }
        return undefined;
    }

    // The type of the attribute a keyword names in a call that builds a SimpleNamespace:
    // wife in SimpleNamespace(wife=SimpleNamespace(name='x')).
    private _getSimpleNamespaceKeywordEntryType(node: NameNode): Type | undefined {
        const argument = node.parent;
        if (argument?.nodeType !== ParseNodeType.Argument || argument.d.name !== node) {
            return undefined;
        }
        const call = argument.parent;
        if (call?.nodeType !== ParseNodeType.Call) {
            return undefined;
        }
        const resultType = this._evaluator.getType(call);
        if (resultType && isClassInstance(resultType) && ClassType.isSimpleNamespace(resultType)) {
            return resultType.priv.knownEntries?.get(node.d.value);
        }
        return undefined;
    }

    // Whether the name is the member of x.name where x is a SimpleNamespace.
    private _isSimpleNamespaceAttribute(node: NameNode): boolean {
        const parent = node.parent;
        if (parent?.nodeType !== ParseNodeType.MemberAccess || parent.d.member !== node) {
            return false;
        }
        const leftType = this._evaluator.getType(parent.d.leftExpr);
        let isNamespace = false;
        if (leftType) {
            doForEachSubtype(leftType, (subtype) => {
                if (isClassInstance(subtype) && ClassType.isSimpleNamespace(subtype)) {
                    isNamespace = true;
                }
            });
        }
        return isNamespace;
    }

    private _addResultsForDeclaration(
        parts: HoverTextPart[],
        declaration: Declaration,
        node: NameNode,
        isTypedDictKey: boolean = false,
        declarations: Declaration[] = [declaration]
    ): void {
        const resolvedDecl =
            declaration.type === DeclarationType.Alias
                ? this._evaluator.resolveAliasDeclaration(declaration, /* resolveLocalNames */ true)
                : declaration;
        if (
            !resolvedDecl ||
            (resolvedDecl.type === DeclarationType.Alias && isUnresolvedAliasDeclaration(resolvedDecl))
        ) {
            this._addResultsPart(parts, `(import) ` + node.d.value + this._getTypeText(node), /* python */ true);
            return;
        }

        switch (resolvedDecl.type) {
            case DeclarationType.Intrinsic: {
                this._addResultsPart(parts, node.d.value + this._getTypeText(node), /* python */ true);
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.Variable: {
                // If the named node is an aliased import symbol, we can't call
                // getType on the original name because it's not in the symbol
                // table. Instead, use the node from the resolved alias.
                let typeNode: ParseNode = node;
                let cachedTypeForTypeNode: Type | undefined;
                if (
                    declaration.node.nodeType === ParseNodeType.ImportAs ||
                    declaration.node.nodeType === ParseNodeType.ImportFromAs
                ) {
                    if (declaration.node.d.alias && node !== declaration.node.d.alias) {
                        if (resolvedDecl.node.nodeType === ParseNodeType.Name) {
                            typeNode = resolvedDecl.node;
                        }
                    }
                } else if (node.parent?.nodeType === ParseNodeType.Argument && node.parent.d.name === node) {
                    // If this is a named argument, we would normally have received a Parameter declaration
                    // rather than a variable declaration, but we can get here in the case of a dataclass.
                    if (declaration.node.nodeType === ParseNodeType.Name) {
                        if (!resolvedDecl.typeAnnotationNode) {
                            // No annotation: use the declaration name node.
                            typeNode = declaration.node;
                        } else {
                            // Has annotation: prefer the call-site node so the type evaluator
                            // returns the declared annotation type (not flow-narrowed by the default).
                            // Fall back to declaration node if the call-site resolves to Any/Unknown
                            // (e.g. NamedTuple synthesized constructors).
                            const callSiteType = this._getType(node);
                            if (isAnyOrUnknown(callSiteType)) {
                                typeNode = declaration.node;
                            } else {
                                // typeNode stays as `node`; reuse the type we just computed to
                                // avoid a duplicate _getType call on this hot hover path.
                                cachedTypeForTypeNode = callSiteType;
                            }
                        }
                    }
                }

                // Determine if this identifier is a type alias. If so, expand
                // the type alias when printing the type information.
                const type = cachedTypeForTypeNode ?? this._getType(typeNode);
                const typeText = getVariableTypeText(
                    this._evaluator,
                    resolvedDecl,
                    node.d.value,
                    type,
                    typeNode,
                    this._functionSignatureDisplay,
                    this._sourceMapper,
                    isTypedDictKey
                );

                this._addResultsPart(parts, typeText, /* python */ true);
                // `(type) X = ...` is the definition already.
                if (!typeText.startsWith('(type) ')) {
                    this._addVariableSource(parts, node, declaration, declarations, resolvedDecl);
                }
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.Param: {
                // A module parameter shows its class with what calling it does, in a call or not:
                // `model: GPT(idx: Tensor[B, T]) -> Tensor[B, T, V]`.
                const paramType = this._getType(node);
                const moduleText =
                    isClassInstance(paramType) || isUnion(paramType)
                    ? getModuleHoverText(this._evaluator, paramType, node, ParseTreeUtils.getCallForName(node))
                    : undefined;
                if (moduleText) {
                    this._addResultsPart(parts, `(parameter) ${node.d.value}: ${moduleText}`, /* python */ true);
                    this._addDocumentationPart(parts, node, resolvedDecl);
                    break;
                }
                // A parameter being called shows the call's signature, as a variable does.
                if (ParseTreeUtils.getCallForName(node)) {
                    const type = this._getType(node);
                    this._addResultsPart(
                        parts,
                        getToolTipForType(
                            type,
                            'parameter',
                            node.d.value,
                            this._evaluator,
                            /* isProperty */ false,
                            this._functionSignatureDisplay,
                            node,
                            this._sourceMapper,
                            /* multilineKnownEntries */ true
                        ),
                        /* python */ true
                    );
                    this._addDocumentationPart(parts, node, resolvedDecl);
                    break;
                }
                this._addResultsPart(parts, '(parameter) ' + node.d.value + this._getTypeText(node), /* python */ true);
                addParameterResultsPart(this._program.serviceProvider, node, resolvedDecl, this._format, parts);
                // A parameter given another value in the body.
                this._addVariableSource(parts, node, declaration, declarations, resolvedDecl);
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.TypeParam: {
                // If the user is hovering over a type parameter name in a class type parameter
                // list, display the computed variance of the type param.
                const typeParamListNode = ParseTreeUtils.getParentNodeOfType(node, ParseNodeType.TypeParameterList);
                const nodeType = typeParamListNode?.parent?.nodeType;
                const printTypeVarVariance = nodeType === ParseNodeType.Class || nodeType === ParseNodeType.TypeAlias;

                this._addResultsPart(
                    parts,
                    '(type parameter) ' + node.d.value + this._getTypeText(node, { printTypeVarVariance }),
                    /* python */ true
                );
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.Class:
            case DeclarationType.SpecialBuiltInClass: {
                // The callee of a call that builds a SimpleNamespace shows what this call builds,
                // not the constructor's (always the same) signature.
                const namespaceType = this._getSimpleNamespaceCallResultType(node);
                if (namespaceType) {
                    this._addResultsPart(
                        parts,
                        `(class) ${node.d.value}(...) -> ${this._evaluator.printType(namespaceType, {
                            multilineKnownEntries: true,
                        })}`,
                        /* python */ true
                    );
                    this._addDocumentationPart(parts, node, resolvedDecl);
                    break;
                }

                if (this._addProtocolFields(node, parts, resolvedDecl)) {
                    return;
                }

                if (this._addConstructorSignatureAndDocumentation(node, parts, resolvedDecl)) {
                    return;
                }

                const nameNode = resolvedDecl.type === DeclarationType.Class ? resolvedDecl.node.d.name : node;
                this._addResultsPart(parts, '(class) ' + nameNode.d.value, /* python */ true);
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.Function: {
                let label = 'function';
                let isProperty = false;
                if (resolvedDecl.isMethod) {
                    const declaredType = this._evaluator.getTypeForDeclaration(resolvedDecl)?.type;
                    isProperty = !!declaredType && isMaybeDescriptorInstance(declaredType, /* requireSetter */ false);
                    label = isProperty ? 'property' : 'method';
                }

                let type = this._getType(node);
                const resolvedType = this._getType(resolvedDecl.node.d.name);
                type = isAnyOrUnknown(type) ? resolvedType : type;

                // If this function is decorated with @functools.wraps, show the wrapped function's signature.
                if (isFunction(type)) {
                    const wrappedType = getWrappedFunctionType(resolvedDecl as FunctionDeclaration, this._evaluator);
                    if (wrappedType) {
                        type = wrappedType;
                    }
                }

                const signatureString = getToolTipForType(
                    type,
                    label,
                    node.d.value,
                    this._evaluator,
                    isProperty,
                    this._functionSignatureDisplay,
                    /* typeNode */ undefined,
                    this._sourceMapper,
                    /* multilineKnownEntries */ true
                );

                this._addResultsPart(parts, signatureString, /* python */ true);
                this._addDocumentationPart(parts, node, resolvedDecl);
                this._addFunctionSource(parts, node, resolvedDecl, declarations, isProperty ? undefined : type);
                break;
            }

            case DeclarationType.Alias: {
                // First the 'module' header.
                this._addResultsPart(parts, '(module) ' + node.d.value, /* python */ true);
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            case DeclarationType.TypeAlias: {
                const type = convertToInstance(this._getType(node));
                const typeText = this._evaluator.printType(type, { expandTypeAlias: true });
                this._addResultsPart(parts, `(type) ${node.d.value} = ${typeText}`, /* python */ true);
                this._addDocumentationPart(parts, node, resolvedDecl);
                break;
            }

            default:
                assertNever(resolvedDecl);
        }
    }

    // The code that gave the variable its value: `block = model.blocks[2]`.
    private _addVariableSource(
        parts: HoverTextPart[],
        node: NameNode,
        declaration: Declaration,
        declarations: Declaration[],
        resolvedDecl: Declaration
    ) {
        const source = getVariableSource(
            this._program,
            this._evaluator,
            this._fileUri,
            node,
            [declaration, ...declarations.filter((decl) => decl !== declaration)],
            resolvedDecl,
            this._showConfirmedShapes && this._format === MarkupKind.Markdown
        );
        this._addSource(parts, source);
    }

    // The code of a function of your own, under its docstring.
    private _addFunctionSource(
        parts: HoverTextPart[],
        node: NameNode,
        resolvedDecl: FunctionDeclaration,
        declarations: Declaration[],
        type: Type | undefined
    ) {
        // Of several with the name, the one it stands for here.
        const typeDecl = type && isFunction(type) ? type.shared.declaration : undefined;
        let decl = resolvedDecl;
        if ((type && isOverloaded(type)) || (type && isFunction(type) && FunctionType.isOverloaded(type))) {
            // Of overloads, the implementation: the last.
            const last = declarations[declarations.length - 1];
            decl = last.type === DeclarationType.Function ? last : resolvedDecl;
            const lastType = this._evaluator.getTypeOfFunction(decl.node)?.functionType;
            if (lastType && FunctionType.isOverloaded(lastType)) {
                // No implementation: the signature has the overloads already.
                return;
            }
        } else if (
            // Not a function that a decorator put in its place.
            typeDecl?.uri.equals(resolvedDecl.uri) &&
            typeDecl.node.d.name.d.value === resolvedDecl.node.d.name.d.value
        ) {
            decl = typeDecl;
        }
        // On the def itself the code is there to see.
        if (node === decl.node.d.name) {
            return;
        }
        this._addSource(
            parts,
            getFunctionSource(
                this._program,
                this._evaluator,
                decl.node,
                decl.uri,
                this._showConfirmedShapes && this._format === MarkupKind.Markdown
            )
        );
    }

    private _addSource(parts: HoverTextPart[], source: VariableSource | undefined) {
        if (source) {
            parts.push({ text: getDocumentationSeparator(parts[parts.length - 1]) });
            parts.push({
                python: true,
                text: source.text,
                language: source.hasConfirmedShapes ? confirmedShapesLanguage : undefined,
            });
        }
    }

    private _addResultsForTypeResult(
        parts: HoverTextPart[],
        typeResult: TypeResult,
        isArgument: boolean
    ): { isTypedDictItem: boolean } {
        const handleDeclaration = (decl: Declaration, isTypedDictKey: boolean) => {
            const name = getNameNodeForDeclaration(decl);
            if (name) {
                this._addSeparator(parts);
                this._addResultsForDeclaration(parts, decl, name, isTypedDictKey);
            }
        };

        return forEachDeclaration(typeResult, handleDeclaration, isArgument);
    }

    private _isShapedArrayResult(node: ExpressionNode): boolean {
        const type = this._evaluator.getType(node);
        let found = false;
        doForEachSubtype(type ?? UnknownType.create(), (subtype) => {
            if (isClassInstance(subtype) && ClassType.isShapedArray(subtype)) {
                found = true;
            }
        });
        return found;
    }

    // The index whose `[` or `]` is at the offset, or the operation whose operator is.
    private _getOperationAtToken(baseNode: ParseNode, offset: number): ParseNode | undefined {
        const token = ParseTreeUtils.getTokenOverlapping(this._parseResults!.tokenizerOutput.tokens, offset);
        if (!token) {
            return undefined;
        }
        const isBracket = token.type === TokenType.OpenBracket || token.type === TokenType.CloseBracket;
        if (!isBracket && token.type !== TokenType.Operator && token.type !== TokenType.Keyword) {
            return undefined;
        }
        for (let node: ParseNode | undefined = baseNode; node; node = node.parent) {
            if (isBracket && node.nodeType === ParseNodeType.Index) {
                if (
                    (token.type === TokenType.OpenBracket && token.start === TextRange.getEnd(node.d.leftExpr)) ||
                    (token.type === TokenType.CloseBracket && TextRange.getEnd(token) === TextRange.getEnd(node))
                ) {
                    return node;
                }
            }
            if (!isBracket && node.nodeType === ParseNodeType.BinaryOperation) {
                if (token.start >= TextRange.getEnd(node.d.leftExpr) && TextRange.getEnd(token) <= node.d.rightExpr.start) {
                    return node;
                }
            }
            if (!isBracket && node.nodeType === ParseNodeType.UnaryOperation && node.start === token.start) {
                return node;
            }
        }
        return undefined;
    }

    // `(index) Tensor[C, B, T, E][:, 0, -1] -> Tensor[C, E]` on a subscript's brackets, and
    // `(operator) Tensor[B, T] > Tensor[B, T] -> Tensor bool[B, T]` on an operator: the
    // operands' types, the operation as written, and the type it gives.
    private _addResultLineForOperation(
        parts: HoverTextPart[],
        node: UnaryOperationNode | BinaryOperationNode | AugmentedAssignmentNode | IndexNode
    ) {
        if (!this._parseResults) {
            return;
        }
        const print = (expr: ExpressionNode) => {
            const type = getTypeBeforeComment(expr, (node) => this._evaluator.getType(node));
            return type ? this._evaluator.printType(type) : 'Unknown';
        };
        const text = (start: number, end: number) => this._parseResults!.text.slice(start, end).replace(/\s+/g, ' ').trim();
        let line: string;
        switch (node.nodeType) {
            case ParseNodeType.Index: {
                const subscript = text(TextRange.getEnd(node.d.leftExpr), TextRange.getEnd(node));
                line = `(index) ${print(node.d.leftExpr)}${subscript} -> ${print(node)}`;
                break;
            }
            case ParseNodeType.BinaryOperation: {
                const operator = text(TextRange.getEnd(node.d.leftExpr), node.d.rightExpr.start);
                line = `(operator) ${print(node.d.leftExpr)} ${operator} ${print(node.d.rightExpr)} -> ${print(node)}`;
                break;
            }
            case ParseNodeType.UnaryOperation: {
                const operator = text(node.start, node.d.expr.start);
                line = `(operator) ${operator}${operator.length > 1 ? ' ' : ''}${print(node.d.expr)} -> ${print(node)}`;
                break;
            }
            default:
                return;
        }
        this._addResultsPart(parts, line, /* python */ true);
    }

    // `(call) Tensor[C, V].softmax(-1) -> Tensor[C, V]` on top of the hover of a called function,
    // method or module: the arguments as passed (a tensor as its type), and what this call gives.
    // Only for calls with a shaped tensor or a size read off one (`len(rows) -> n`) in them; the
    // def below stays the function's own signature.
    private _prependCallLine(parts: HoverTextPart[], node: NameNode) {
        const call = ParseTreeUtils.getCallForName(node);
        if (!call || !this._parseResults || parts.length === 0) {
            return;
        }
        const calleeType = this._evaluator.getType(call.d.leftExpr);
        if (!calleeType || isInstantiableClass(calleeType)) {
            return;
        }
        const getType = (expr: ExpressionNode) => this._evaluator.getType(expr);
        const text = (expr: ParseNode) =>
            this._parseResults!.text.slice(expr.start, TextRange.getEnd(expr)).replace(/\s+/g, ' ').trim();
        let hasShapes = false;
        const show = (expr: ExpressionNode): string => {
            // A list or tuple written in the call shows each element: [Tensor[1], Tensor[C-1]]
            // (the list's own type, list[Tensor], has dropped their shapes).
            if (
                (expr.nodeType === ParseNodeType.List || expr.nodeType === ParseNodeType.Tuple) &&
                expr.d.items.length > 0 &&
                expr.d.items.every((item) => item.nodeType !== ParseNodeType.Comprehension)
            ) {
                const items = expr.d.items.map((item) => show(item));
                if (expr.nodeType === ParseNodeType.List) {
                    return `[${items.join(', ')}]`;
                }
                return items.length === 1 ? `(${items[0]},)` : `(${items.join(', ')})`;
            }
            const type = getTypeBeforeComment(expr, getType);
            if (type && mentionsTensorShape(type)) {
                hasShapes = true;
                return this._evaluator.printType(type);
            }
            return text(expr);
        };
        const callee = call.d.leftExpr;
        const calleeText =
            callee.nodeType === ParseNodeType.MemberAccess
                ? `${show(callee.d.leftExpr)}.${callee.d.member.d.value}`
                : text(callee);
        const args = call.d.args.map((arg) => {
            const prefix =
                arg.d.argCategory === ArgCategory.UnpackedList
                    ? '*'
                    : arg.d.argCategory === ArgCategory.UnpackedDictionary
                    ? '**'
                    : arg.d.name
                    ? `${arg.d.name.d.value}=`
                    : '';
            return prefix + show(arg.d.valueExpr);
        });
        const dim = getDimReadBy(call, { getType: (expr) => getType(expr) ?? UnknownType.create() });
        const resultType = getTypeBeforeComment(call, getType);
        let result: string;
        if (dim !== undefined) {
            hasShapes = true;
            result = dim;
        } else if (resultType && mentionsTensorShape(resultType)) {
            hasShapes = true;
            result = this._evaluator.printType(resultType);
        } else {
            result = resultType ? this._evaluator.printType(resultType) : 'Unknown';
        }
        if (!hasShapes) {
            return;
        }
        // What the callee's names were bound to at this call, when the result keeps them:
        // gpt(Tensor long[2, 8]) -> Tensor[B, T, V]  # B=2, T=8.
        const bindings = getCallBindings(call);
        if (bindings && bindings.length > 0) {
            result += `  # ${bindings.join(', ')}`;
        }
        // One parameter per line, as in the def below, when the call fills more than one (as the
        // def wraps when it has more than one), or when it's wider than the hover (80) so the
        // hover would break a shape. What fills `*size` is one parameter: `C, -1, -1, -1`.
        const oneLine = `(call) ${calleeText}(${args.join(', ')}) -> ${result}`;
        const lines = this._groupArgsByParam(call, args);
        const line =
            lines.length > 1 || (oneLine.length > 80 && lines.length > 0)
                ? `(call) ${calleeText}(\n${lines.map((arg) => `    ${arg}`).join(',\n')}\n) -> ${result}`
                : oneLine;
        parts.unshift(
            { python: true, text: line },
            { text: '\n\n---\n' }
        );
    }

    // The call's arguments as written, one entry per parameter they fill: the positional ones
    // past the plain parameters all go to `*args`. One per argument when the callee isn't a
    // single function.
    private _groupArgsByParam(call: CallNode, args: string[]): string[] {
        // An overloaded callee (torch's expand) uses the overload this call matched.
        const used = this._evaluator.getTypeResult(call)?.overloadsUsedForCall;
        const calleeType = used?.length === 1 ? used[0] : this._evaluator.getType(call.d.leftExpr);
        if (!calleeType || !isFunction(calleeType)) {
            return args;
        }
        const params = calleeType.shared.parameters;
        const groups: string[][] = [];
        let paramIndex = 0;
        let starGroup: string[] | undefined;
        call.d.args.forEach((arg, index) => {
            if (arg.d.name || arg.d.argCategory !== ArgCategory.Simple) {
                groups.push([args[index]]);
                return;
            }
            if (starGroup) {
                starGroup.push(args[index]);
                return;
            }
            const param = params[paramIndex];
            if (param?.category === ParamCategory.ArgsList && param.name) {
                starGroup = [args[index]];
                groups.push(starGroup);
                return;
            }
            paramIndex++;
            groups.push([args[index]]);
        });
        return groups.map((group) => group.join(', '));
    }

    // For the literal key of user['name'], where user is a frozendict with known
    // entries, shows the key's value type, as for the key of a TypedDict.
    private _tryAddPartsForFrozenDictKey(node: IndexNode, parts: HoverTextPart[]): boolean {
        if (node.d.items.length !== 1 || node.d.items[0].d.name) {
            return false;
        }

        const keyType = this._evaluator.getType(node.d.items[0].d.valueExpr);
        if (
            !keyType ||
            !isClassInstance(keyType) ||
            !ClassType.isBuiltIn(keyType, 'str') ||
            typeof keyType.priv.literalValue !== 'string'
        ) {
            return false;
        }
        const key = keyType.priv.literalValue;

        const entryTypes: Type[] = [];
        doForEachSubtype(this._evaluator.getType(node.d.leftExpr) ?? UnknownType.create(), (subtype) => {
            // A SimpleNamespace's entries are attributes, not keys: it can't be indexed.
            const entryType =
                isClassInstance(subtype) && !ClassType.isSimpleNamespace(subtype)
                    ? subtype.priv.knownEntries?.get(key)
                    : undefined;
            if (entryType) {
                entryTypes.push(entryType);
            }
        });
        if (entryTypes.length === 0) {
            return false;
        }

        parts.length = 0;
        this._addResultsPart(
            parts,
            `(key) ${key}: ${this._evaluator.printType(combineTypes(entryTypes), { multilineKnownEntries: true })}`,
            /* python */ true
        );
        return true;
    }

    private _addResultsForSynthesizedType(parts: HoverTextPart[], typeInfo: SynthesizedTypeInfo, hoverNode: NameNode) {
        let typeText: string | undefined;

        if (isModule(typeInfo.type)) {
            typeText = '(module) ' + hoverNode.d.value;
        } else {
            const node = typeInfo.node ?? hoverNode;

            const type = this._getType(node);
            typeText = getVariableTypeText(
                this._evaluator,
                /* declaration */ undefined,
                node.d.value,
                type,
                node,
                this._functionSignatureDisplay,
                this._sourceMapper
            );
        }

        if (typeText) {
            this._addResultsPart(parts, typeText, /* python */ true);
        }
    }

    private _addDocumentationForSynthesizedTypes(parts: HoverTextPart[], synthesizedTypes: SynthesizedTypeInfo[]) {
        for (const typeInfo of synthesizedTypes) {
            if (!typeInfo.node) {
                continue;
            }

            const docNode = ParseTreeUtils.getVariableDocStringNode(typeInfo.node);
            if (!docNode) {
                continue;
            }

            const docString = docNode.d.strings.map((stringNode) => stringNode.d.value).join('');
            const sourceFileUri = AnalyzerNodeInfo.getFileInfo(
                typeInfo.node,
                AnalyzerNodeInfo.getInfoReader(this._program)
            )?.fileUri;
            if (
                addDocumentationResultsPart(
                    this._program.serviceProvider,
                    docString,
                    this._format,
                    parts,
                    undefined,
                    undefined,
                    sourceFileUri
                )
            ) {
                return;
            }
        }
    }

    private _tryAddPartsForTypedDictKey(node: StringNode, type: Type, parts: HoverTextPart[]) {
        // If the expected type is a TypedDict and the current node is a key entry then we can provide a tooltip
        // with the type of the TypedDict key and its docstring, if available.
        const seenEntries = new Set<string>();
        doForEachSubtype(type, (subtype) => {
            if (isClassInstance(subtype) && ClassType.isTypedDictClass(subtype)) {
                const entry = subtype.shared.typedDictEntries?.knownItems.get(node.d.value);
                if (entry) {
                    // e.g. (key) name: str
                    const text =
                        '(key) ' +
                        node.d.value +
                        ': ' +
                        this._evaluator.printType(entry.valueType, { multilineKnownEntries: true });

                    const declarations = ClassType.getSymbolTable(subtype).get(node.d.value)?.getDeclarations();
                    let declarationWithDoc: Declaration | undefined;
                    let docString = '';
                    if (declarations !== undefined && declarations?.length !== 0) {
                        // As we are just interested in the docString we don't have to worry about
                        // anything other than the first declaration. There also shouldn't be more
                        // than one declaration for a TypedDict key variable.
                        const declaration = declarations[0];
                        if (declaration.type === DeclarationType.Variable && declaration.docString !== undefined) {
                            declarationWithDoc = declaration;
                            docString = declaration.docString;
                        }
                    }

                    const dedupKey = `${text}\n${docString}`;
                    if (seenEntries.has(dedupKey)) {
                        return;
                    }

                    seenEntries.add(dedupKey);

                    this._addSeparator(parts);

                    this._addResultsPart(parts, text, /* python */ true);

                    if (declarationWithDoc) {
                        this._addDocumentationPartForType(parts, subtype, declarationWithDoc);
                    }
                }
            }
        });
    }

    // A Protocol of your own lists its fields, as a dataclass's hover lists its constructor's,
    // with the shapes of their comments:
    //     class LensStats(Protocol):
    //         names: list[str]
    //         agree: Tensor[C]
    private _addProtocolFields(node: NameNode, parts: HoverTextPart[], declaration: Declaration): boolean {
        if (declaration.type !== DeclarationType.Class || declaration.uri.hasExtension('.pyi')) {
            return false;
        }
        const classType = this._evaluator.getTypeOfClass(declaration.node)?.classType;
        if (!classType || !ClassType.isProtocolClass(classType)) {
            return false;
        }
        const fields: string[] = [];
        ClassType.getSymbolTable(classType).forEach((symbol, name) => {
            if (symbol.isIgnoredForProtocolMatch() || name.startsWith('__')) {
                return;
            }
            const decls = symbol.getDeclarations();
            if (decls.length === 0 || decls.some((decl) => decl.type !== DeclarationType.Variable)) {
                return;
            }
            fields.push(`    ${name}: ${this._evaluator.printType(this._evaluator.getEffectiveTypeOfSymbol(symbol))}`);
        });
        if (fields.length === 0) {
            return false;
        }
        this._addResultsPart(parts, [`class ${classType.shared.name}(Protocol):`, ...fields].join('\n'), /* python */ true);
        this._addDocumentationPart(parts, node, declaration);
        return true;
    }

    private _addConstructorSignatureAndDocumentation(node: NameNode, parts: HoverTextPart[], declaration: Declaration) {
        const result = getClassAndConstructorTypes(node, this._evaluator, /* includeUncalled */ true);
        if (!result) {
            return false;
        }

        if (result.methodType && isFunctionOrOverloaded(result.methodType)) {
            this._addResultsPart(
                parts,
                getConstructorTooltip(node.d.value, result.methodType, this._evaluator, this._functionSignatureDisplay),
                /* python */ true
            );

            if (result.isCall) {
                // Select the constructor docstring via the unified component (Phase 1 constructor-method
                // docstrings across the MRO, then Phase 2 the class docstring).
                const docInfo = getConstructorDocInfo(
                    result.classType,
                    result.methodType,
                    declaration,
                    this._sourceMapper,
                    this._evaluator
                );
                if (docInfo?.text) {
                    addDocumentationResultsPart(
                        this._program.serviceProvider,
                        docInfo.text,
                        this._format,
                        parts,
                        docInfo.sourceDecl ?? declaration,
                        docInfo.forceLiteral
                    );
                }
            } else {
                this._addDocumentationPart(parts, node, declaration);
            }
            return true;
        }
        return false;
    }

    private _getType(node: ExpressionNode) {
        // It does common work necessary for hover for a type we got
        // from raw type evaluator.
        return getTypeForToolTip(this._evaluator, node);
    }

    private _getTypeText(node: ExpressionNode, options?: PrintTypeOptions): string {
        const type = this._getType(node);
        return ': ' + this._evaluator.printType(type, { multilineKnownEntries: true, ...options });
    }

    private _addDocumentationPart(
        parts: HoverTextPart[],
        node: NameNode,
        resolvedDecl: Declaration | undefined
    ): boolean {
        const type = this._getType(node);
        return this._addDocumentationPartForType(parts, type, resolvedDecl, node.d.value);
    }

    private _addDocumentationPartForType(
        parts: HoverTextPart[],
        type: Type | undefined,
        resolvedDecl: Declaration | undefined,
        name?: string
    ): boolean {
        const documentation = getDocumentationPartsForTypeAndDeclWithSource(
            this._sourceMapper,
            type,
            resolvedDecl,
            this._evaluator,
            {
                name,
            }
        );

        return addDocumentationResultsPart(
            this._program.serviceProvider,
            documentation?.text,
            this._format,
            parts,
            resolvedDecl,
            documentation?.forceLiteral
        );
    }

    private _addResultsPart(parts: HoverTextPart[], text: string, python = false) {
        parts.push({
            python,
            text,
        });
    }

    /**
     * If we have already added parts for another declaration, e.g. for a union,
     * we need to add a separator to prevent a visual bug.
     */
    private _addSeparator(parts: HoverTextPart[]) {
        if (parts.length > 0) {
            parts.push({ text: '\n\n---\n' });
        }
    }
}

// Whether a type has a tensor or array with a shape or dtype in it: Tensor[B, T],
// list[Tensor[C]], tuple[Tensor long[B, T], ...].
function mentionsTensorShape(type: Type, depth = 0): boolean {
    if (depth > 4) {
        return false;
    }
    let found = false;
    doForEachSubtype(type, (subtype) => {
        if (found || !isClassInstance(subtype)) {
            return;
        }
        if (
            ClassType.isShapedArray(subtype) &&
            (subtype.priv.tensorShape !== undefined || subtype.priv.tensorDtype !== undefined)
        ) {
            found = true;
            return;
        }
        const inner = [
            ...(subtype.priv.tupleTypeArgs?.map((arg) => arg.type) ?? []),
            ...(subtype.priv.typeArgs ?? []),
        ];
        found = inner.some((arg) => mentionsTensorShape(arg, depth + 1));
    });
    return found;
}
