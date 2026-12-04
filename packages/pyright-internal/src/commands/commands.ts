/*
 * commands.ts
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 * Author: Eric Traut
 *
 * Command identifier strings.
 */

export const enum Commands {
    createTypeStub = 'basedpyright.createtypestub',
    restartServer = 'basedpyright.restartserver',
    orderImports = 'basedpyright.organizeimports',
    unusedImport = 'basedpyright.unusedImport',
    dumpFileDebugInfo = 'basedpyright.dumpFileDebugInfo',
    dumpTokens = 'basedpyright.dumpTokens',
    dumpNodes = 'basedpyright.dumpNodes',
    dumpTypes = 'basedpyright.dumpTypes',
    dumpCachedTypes = 'basedpyright.dumpCachedTypes',
    dumpCodeFlowGraph = 'basedpyright.dumpCodeFlowGraph',
    import = 'basedpyright.import',
    writeBaseline = 'basedpyright.writeBaseline',

    // The shape markers (`# [?]`) of a file with the shapes to show in them, for an editor
    // extension to draw: [{ line, character, text }], the position of each `?`.
    tensorShapes = 'basedpyright.tensorShapes',
    redundantShapeComments = 'basedpyright.redundantShapeComments',

    // Every written shape comment of a file, checked dim by dim against what the fork works out
    // (confirmed, unverified, mismatch), for an editor extension to draw.
    shapeChecks = 'basedpyright.shapeChecks',

    // The edits that fill a file's `[?]` markers the fork works out: [{ start, end, text }].
    fillShapes = 'basedpyright.fillShapes',

    // The edits that bring shape comments that used to match up to date with the code, when the
    // project sets updateShapeComments: (files: [{ uri, comments }]) -> [{ uri, start, end, text }].
    updateShapes = 'basedpyright.updateShapes',
}
