/*
 * tensorShapeMarkers.test.ts
 *
 * The shape markers (`x = ...  # [?]`) an editor extension fills in with the worked-out shape.
 */

import assert from 'assert';
import * as path from 'path';

import { applyShapeEdits, getShapeCommentChecks, getShapeFills, getShapeMarkers } from '../analyzer/tensorShapes';
import { ConfigOptions } from '../common/configOptions';
import { convertOffsetToPosition } from '../common/positionUtils';
import { Uri } from '../common/uri/uri';
import { UriEx } from '../common/uri/uriUtils';
import { createProgram, resolveSampleFilePath } from './testUtils';

test('a # [?] marker gets the shape worked out for the line', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const program = createProgram(configOptions);
    const fileUri = UriEx.file(resolveSampleFilePath(path.join('based_tensor_shapes', 'markers.py')));
    program.setTrackedFiles([fileUri]);
    const parseResults = program.getParseResults(fileUri)!;
    const evaluator = program.evaluator!;
    const text = parseResults.text;

    const markers = getShapeMarkers(parseResults.parserOutput.parseTree, (node) => evaluator.getType(node), 'comma').map(
        (marker) => {
            const position = convertOffsetToPosition(marker.offset, parseResults.tokenizerOutput.lines);
            assert.strictEqual(text[marker.offset], '?');
            return `${position.line + 1}: ${marker.prefix ?? ''}${marker.text}${marker.suffix ?? ''}`;
        }
    );
    program.dispose();

    assert.deepStrictEqual(markers, [
        '6: C, B, T, V',
        '9: longB, T, 1', // after the closing ) of a statement over several lines (argmax: long)
        '10: each B, T', // one shape for both names: `each [B, T]`
        '11: C, B, T, V], [B, T+1', // one per name
        '12: ?', // not worked out
        '13: ?', // not a tensor
        '19: B, T', // an annotated parameter's shape line, evaluated on demand
        '25: B, T', // `# out: [?]`
        '33: each B, T', // a docstring's `out: [?]` over a tuple
        '40: each B, T', // names first: `out: a, b [?]`
        '49: B, T', // `) -> Tensor:  # [?]` with the parameters' shapes from their line comments
        '55: B, T', // `return x.float()  # [?]`
        '62: boolB, T', // a dtype goes before the `[`: `bool[B, T]`
        '63: boolB, T], long[B, T', // one per name, each with its dtype
        '64: each boolB, T', // `each bool[B, T]` for both
        '65: longB, T', // `return idx  # long[B, T]`
        '72: B, T', // an argument's `# [?]`
        '79: [B, T]', // a list: `[[B, T]]`
        '80: each B, T', // a tuple value whose elements agree: `each [B, T]`
    ]);
});

test('written shape comments are checked dim by dim; [?] markers fill', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const program = createProgram(configOptions);
    const fileUri = UriEx.file(resolveSampleFilePath(path.join('based_tensor_shapes', 'shape_checks.py')));
    program.setTrackedFiles([fileUri]);
    const parseResults = program.getParseResults(fileUri)!;
    const evaluator = program.evaluator!;
    const text = parseResults.text;
    const getType = (node: Parameters<typeof evaluator.getType>[0]) => evaluator.getType(node);
    const lineOf = (offset: number) => convertOffsetToPosition(offset, parseResults.tokenizerOutput.lines).line + 1;

    // Each check: line, status, the written text, and its dims' statuses (c, u, m) as written.
    const checks = getShapeCommentChecks(parseResults.parserOutput.parseTree, getType, text, 'comma').map((check) => {
        const dims = check.ranges
            .filter((range) => range.kind !== 'bracket')
            .map((range) => `${text.slice(range.start, range.end)}:${range.status[0]}`)
            .join(' ');
        return `${lineOf(check.start)} ${check.status} ${check.written} ${dims}`;
    });
    const fills = getShapeFills(parseResults.parserOutput.parseTree, getType, 'comma', text);
    const filled = applyShapeEdits(text, fills).split('\n');
    program.dispose();

    assert.deepStrictEqual(checks, [
        '11 confirmed [B, T, 1] B:c T:c 1:c',
        '12 partial [C, B, T, D] C:u B:c T:c D:c', // stack of a list: [_, B, T, D]
        '13 partial [B, T] B:u T:c', // batch_size may be what B names
        '14 unverified [B, T] B:u T:u', // B may be 2
        '15 unverified [K] K:u', // a mask's count: [_]
        '16 mismatch [B, T, D] B:c T:c D:m', // keepdim's 1
        '17 mismatch [B, T, D] B:m T:m D:m', // another rank
        '18 mismatch [2, 4] 2:c 4:m',
        '19 mismatch [B, T, V] B:c T:c V:m',
        '20 mismatch long[B, T, D] long:m B:c T:c D:c',
        '21 mismatch [B, T, D] B:m T:m D:m', // a list, not a tensor
        '22 confirmed each [B, T, D] B:c T:c D:c',
        '23 partial [B, T, D], [K] B:c T:c D:c K:u',
        '24 confirmed [(B*T), D] (B*T):c D:c', // parentheses only group
        '32 confirmed [B, T, D] B:c T:c D:c', // an `out:` line
        '38 mismatch [B, D] B:m D:m',
        '44 mismatch [B, T] B:m T:m', // a return's comment
        '50 confirmed [Dh/2] Dh/2:c', // Dh//2 is read as Dh/2
        '51 confirmed [B, T, Dh/2, 2] B:c T:c Dh/2:c 2:c',
        '52 confirmed [B, T, Dh] B:c T:c Dh:c', // Dh/2 and 2 is Dh
        '53 confirmed [Dh] Dh:c', // Dh//2 from code is Dh/2
        '58 partial long[1, T] long:c 1:c T:u',
        '64 partial long[1, 1] long:c 1:c 1:u', // T is encode_like's own: any size
        '65 unverified [B, T] B:u T:u', // T: a new name for 2*N+1
        '66 mismatch [B, T] B:u T:m', // T+1 isn't T
        '67 unverified [B, K+1] B:u K+1:u', // K+1 may be 2*N+1
        '73 confirmed [long[1, T]] long:c 1:c T:c', // a dtype on a list's element
        '74 confirmed 2 * [long[1, T]] long:c 1:c T:c',
        '75 confirmed [[1, T]] 1:c T:c', // none written: not held against long
        '76 mismatch [bool[1, T]] bool:m 1:c T:c',
        '89 confirmed [B, D] B:c D:c', // cat of two D//2
        '90 confirmed [B, D+1] B:c D+1:c',
        '91 mismatch [3, D] 3:c D:m',
        '92 mismatch [3, D] 3:c D:m',
        '99 confirmed [n/B, 3] n/B:c 3:c', // n//B may be written n/B
        '100 confirmed [n, 3] n:c 3:c', // n//B*B is taken as n
        '101 partial [n, D] n:u D:c', // a slice: at most n
        '107 confirmed [3, D] 3:c D:c',
        '108 mismatch [3, D] 3:c D:m',
        '109 mismatch [3, D] 3:c D:m',
        '116 confirmed [B, 3, SIZE, SIZE] B:c 3:c SIZE:c SIZE:c',
        '124 confirmed [B, 3, 32, 32] B:c 3:c 32:c 32:c', // the call made SIZE 32
        '125 mismatch [B, 3, 64, 64] B:c 3:c 64:m 64:m',
        '126 confirmed [1, 3, 32, 32] 1:c 3:c 32:c 32:c', // time: [B] is [1], so B is 1
        '127 mismatch [4, 3, 32, 32] 4:m 3:c 32:c 32:c',
        '128 confirmed [B, 3, 32, 32] B:c 3:c 32:c 32:c', // a return's comment
        '135 confirmed [1, 3, 32, 32] 1:c 3:c 32:c 32:c',
        '137 confirmed [1, 3, 32, 32] 1:c 3:c 32:c 32:c',
        '138 confirmed [1, 32, 32] 1:c 32:c 32:c',
        '139 confirmed [1, 6, 32, 32] 1:c 6:c 32:c 32:c',
        '140 confirmed [B, 3, SIZE, SIZE] B:c 3:c SIZE:c SIZE:c',
        '141 mismatch [4, 3, 32, 32] 4:m 3:c 32:c 32:c',
        '142 mismatch [1, 3, 32, 32] 1:m 3:c 32:c 32:c',
        '151 confirmed np[3, 4] np:c 3:c 4:c',
        '152 confirmed np.float64[3, 4] np.:c float64:c 3:c 4:c',
        '153 mismatch [3, 4] 3:m 4:m', // an array: np
        '154 mismatch np[B, T] np:m B:m T:m', // a tensor
        '155 mismatch np.uint8[3, 4] np.:c uint8:m 3:c 4:c',
        '156 partial np[n, 4] np:c n:u 4:c', // an array, whatever n is
        '165 confirmed [B, T] B:c T:c', // a dict entry's comment
        '166 mismatch [B, T, V] B:m T:m V:m',
        '167 unverified [B, T] B:u T:u',
    ]);
    assert.strictEqual(filled[24], '    m = x.mean(-1)  # [B, T]');
    assert.strictEqual(filled[156], '    asked = np.zeros((3, 4))  # np.float64[3, 4]');
    assert.strictEqual(filled[167], '        "asked": x * 2,  # [B, T]');
    assert.strictEqual(filled[25], '    n = x.mean(-1)  # [B, T] its mean'); // the text after it stays
});
