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
}
