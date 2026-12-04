/*
 * shapeUpdates.test.ts
 *
 * Shape comments that follow the code (`updateShapeComments`): the ones that matched before an
 * edit are rewritten, the others are left as they are.
 */

import assert from 'assert';
import * as path from 'path';

import { MatchedShapeComment, getShapeUpdates, hasStaleShapes } from '../analyzer/shapeUpdates';
import { getShapeCommentChecks } from '../analyzer/tensorShapes';
import { ConfigOptions } from '../common/configOptions';
import { convertOffsetToPosition } from '../common/positionUtils';
import { Uri } from '../common/uri/uri';
import { UriEx } from '../common/uri/uriUtils';
import { createProgram, resolveSampleFilePath } from './testUtils';

// The lines of `before` after `edit` and the updates it brings; what matched is read off `before`,
// as the editor does. `byFork`: the comments count as written by the fork.
function updatedLines(before: string[], edit: (text: string) => string, byFork = false): string[] {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const program = createProgram(configOptions);
    const uri = UriEx.file(resolveSampleFilePath(path.join('based_tensor_shapes', 'shape_updates.py')));
    try {
        const header = ['import torch', 'B, T, V = 2, 6, 11', 'logits = torch.randn(B, T, V)', ''];
        const original = [...header, ...before].join('\n');
        program.setFileOpened(uri, 1, original);
        const parseResults = program.getParseResults(uri)!;
        const comments: MatchedShapeComment[] = getShapeCommentChecks(
            parseResults.parserOutput.parseTree,
            (node) => program.evaluator!.getType(node),
            parseResults.text,
            'comma'
        ).map((check) => ({
            line: convertOffsetToPosition(check.start, parseResults.tokenizerOutput.lines).line,
            written: check.written,
            matched: byFork ? null : check.ranges.map((range) => range.status === 'confirmed'),
        }));
        const files = [{ uri, comments }];
        assert.strictEqual(hasStaleShapes(program, files), false);

        const edited = edit(original);
        program.setFileOpened(uri, 2, edited);
        program.markFilesDirty([uri], /* evenIfContentsAreSame */ true);
        const updates = hasStaleShapes(program, files) ? getShapeUpdates(program, files) : [];

        // Working them out leaves the file as it was.
        assert.strictEqual(program.getParseResults(uri)!.text, edited);

        const lines = edited.split('\n');
        updates.forEach(({ start, end, written, text }) => {
            const line = lines[start.line];
            assert.strictEqual(line.slice(start.character, end.character), written);
            lines[start.line] = line.slice(0, start.character) + text + line.slice(end.character);
        });
        return lines.slice(header.length);
    } finally {
        program.dispose();
    }
}

test('comments that matched follow the code, through the lines after them', () => {
    const before = [
        'tk = logits[0, -1].topk(5)',
        'i, p = tk  # [5], long[5]',
        'top = tk[0]  # [5]',
        'pairs = top[:, None]  # [5, 1]',
    ];
    const after = [
        'tk = logits[0, -1].topk(4)',
        'i, p = tk  # [4], long[4]',
        'top = tk[0]  # [4]',
        'pairs = top[:, None]  # [4, 1]',
    ];
    const edit = (text: string) => text.replace('topk(5)', 'topk(4)');
    assert.deepStrictEqual(updatedLines(before, edit), after);
    assert.deepStrictEqual(updatedLines(before, edit, /* byFork */ true), after);
});

test('another rank and another dtype', () => {
    assert.deepStrictEqual(
        updatedLines(['x = logits.mean(-1)  # [B, T]'], (text) => text.replace('mean(-1)', 'mean((1, 2))')),
        ['x = logits.mean((1, 2))  # [B]']
    );
    assert.deepStrictEqual(
        updatedLines(['x = logits.argmax(-1)  # long[B, T]'], (text) => text.replace('argmax(-1)', 'sum(-1) > 0')),
        ['x = logits.sum(-1) > 0  # bool[B, T]']
    );
});

test('a comment that never matched, and what a function promises, stay', () => {
    const wrong = ['x = logits.topk(5).values  # [B, T, 7]'];
    assert.deepStrictEqual(
        updatedLines(wrong, (text) => text.replace('topk(5)', 'topk(4)')),
        ['x = logits.topk(4).values  # [B, T, 7]']
    );
    const promise = [
        'def f(x: torch.Tensor) -> torch.Tensor:',
        '    # x: [B, T]',
        '    # out: [B]',
        '    return x.sum(1)',
    ];
    assert.deepStrictEqual(
        updatedLines(promise, (text) => text.replace('sum(1)', 'sum(0)')),
        [...promise.slice(0, 3), '    return x.sum(0)']
    );
});
