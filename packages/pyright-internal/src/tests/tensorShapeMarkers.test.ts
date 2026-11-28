/*
 * tensorShapeMarkers.test.ts
 *
 * The shape markers (`x = ...  # [?]`) an editor extension fills in with the worked-out shape.
 */

import assert from 'assert';
import * as path from 'path';

import { getShapeMarkers } from '../analyzer/tensorShapes';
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
