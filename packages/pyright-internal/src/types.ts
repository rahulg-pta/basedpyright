/*
 * types.ts
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 *
 * Types used for language server capabilities.
 */
import { MarkupKind } from 'vscode-languageserver-types';

export interface ClientCapabilities {
    hasConfigurationCapability: boolean;
    hasVisualStudioExtensionsCapability: boolean;
    hasWorkspaceFoldersCapability: boolean;
    hasWatchFileCapability: boolean;
    hasWatchFileRelativePathCapability: boolean;
    hasActiveParameterCapability: boolean;
    hasSignatureLabelOffsetCapability: boolean;
    hasHierarchicalDocumentSymbolCapability: boolean;
    hasWindowProgressCapability: boolean;
    hasGoToDeclarationCapability: boolean;
    // Client accepts LocationLinks for go-to-definition, whose originSelectionRange
    // sets the span that's underlined on ctrl+hover.
    hasDefinitionLinkCapability: boolean;
    hasDocumentChangeCapability: boolean;
    hasDocumentAnnotationCapability: boolean;
    hasCompletionCommitCharCapability: boolean;
    // Client supports `CompletionList.itemDefaults.data` (LSP 3.17) together with
    // `CompletionList.applyKind` merge semantics (LSP 3.18). When set, the server can
    // hoist the shared completion item `data` (uri/position) into `itemDefaults.data`
    // and request a shallow merge, avoiding sending the same data on every item.
    hasCompletionItemDataDefaultCapability: boolean;
    hoverContentFormat: MarkupKind;

    // Whether the editor has the language of hovers whose shape comments say which of their
    // parts are confirmed (see confirmedShapesLanguage).
    hoverShowsConfirmedShapes?: boolean;
    completionDocFormat: MarkupKind;
    completionSupportsSnippet: boolean;
    signatureDocFormat: MarkupKind;
    supportsTaskItemDiagnosticTag: boolean;
    completionItemResolveSupportsAdditionalTextEdits: boolean;
    supportsPullDiagnostics: boolean;
    requiresPullRelatedInformationCapability: boolean;
    completionItemResolveSupportsTags: boolean;
    onTypeFormatting: boolean;
}

export type InitializationOptions = {
    diagnosticMode?: string;
    disablePullDiagnostics?: boolean;
};
