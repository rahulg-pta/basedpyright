/*
 * shapeUpdates.ts
 *
 * Shape comments that follow the code (`updateShapeComments = true`): a comment that matched what
 * the fork works out, and no longer does since the code changed, is rewritten on save. The editor
 * says which comments matched (it has seen the checks since the file opened):
 *
 *     tk = logits.topk(4)  # was topk(5)
 *     f = tk[0]  # [5]     becomes  # [4]
 *
 * A comment that never matched (an override on purpose, a typo) stays an error, and so does an
 * `out:` line: it's what the function promises.
 */

import { EditableProgram, ProgramView } from '../common/extensibility';
import { convertOffsetToPosition } from '../common/positionUtils';
import { Position } from '../common/textRange';
import { Uri } from '../common/uri/uri';
import { ShapeCommentCheck, ShapeFill, applyShapeEdits, getShapeCommentChecks } from './tensorShapes';

export interface MatchedShapeComment {
    line: number;
    written: string;

    // For each of the check's ranges, whether it has matched the code. Null: all of them, the
    // fork wrote the comment.
    matched: boolean[] | null;
}

export interface MatchedShapeFile {
    uri: Uri;
    comments: MatchedShapeComment[];
}

export interface ShapeUpdate {
    // The index of the file given.
    file: number;
    start: Position;
    end: Position;
    written: string;
    text: string;
}

// A comment's shape feeds the lines after it, so a chain settles one line per round.
const maxRounds = 20;

interface LineCheck {
    line: number;
    check: ShapeCommentCheck;
}

function getChecks(program: ProgramView, uri: Uri): { text: string; checks: LineCheck[] } | undefined {
    const parseResults = program.getParseResults(uri);
    const evaluator = program.evaluator;
    if (!parseResults || !evaluator) {
        return undefined;
    }
    const checks = getShapeCommentChecks(
        parseResults.parserOutput.parseTree,
        (node) => evaluator.getType(node),
        parseResults.text,
        program.configOptions.diagnosticRuleSet.shapeSeparator
    );
    return {
        text: parseResults.text,
        checks: checks.map((check) => ({
            line: convertOffsetToPosition(check.start, parseResults.tokenizerOutput.lines).line,
            check,
        })),
    };
}

// A `_` dim: a size the fork can't work out (not the one in `n_ctx`).
const unknownDimRegEx = /(?<![A-Za-z0-9_])_(?![A-Za-z0-9_])/;

// The comment's text as the code now gives it, or undefined to leave it.
export function updatedShapeText(check: ShapeCommentCheck, matched: boolean[] | null): string | undefined {
    if (check.isPromise || (matched && matched.length !== check.ranges.length)) {
        return undefined;
    }
    const isNumber = (text: string) => /^\d+$/.test(text.trim());
    const isStale = (range: ShapeCommentCheck['ranges'][number]) =>
        range.status === 'mismatch' ||
        // A number where the code now has a name: topk(5) became topk(k). Not the other way
        // around: a name may stand for a number.
        (range.status === 'unverified' &&
            range.kind === 'dim' &&
            range.inferred !== undefined &&
            !unknownDimRegEx.test(range.inferred) &&
            isNumber(check.written.slice(range.start - check.start, range.end - check.start)) &&
            !isNumber(range.inferred));

    const stale = check.ranges.map((range, index) => ({ range, index })).filter(({ range }) => isStale(range));
    const parts = stale.filter(({ range }) => range.kind !== 'bracket');
    // A `[]` has only its brackets.
    const deciding = parts.length > 0 ? parts : stale;
    if (deciding.length === 0 || deciding.some(({ index }) => matched && !matched[index])) {
        return undefined;
    }
    if (parts.length > 0 && parts.every(({ range }) => range.inferred !== undefined)) {
        // The same rank: only what changed.
        return applyShapeEdits(
            check.written,
            parts.map(({ range }) => ({
                start: range.start - check.start,
                end: range.end - check.start,
                text: range.inferred!,
            }))
        );
    }
    return check.inferred !== undefined && !unknownDimRegEx.test(check.inferred) ? check.inferred : undefined;
}

export function hasStaleShapes(program: ProgramView, files: MatchedShapeFile[]): boolean {
    return files.some((file) => {
        const checks = getChecks(program, file.uri)?.checks ?? [];
        return file.comments.some((comment) =>
            checks.some(
                ({ line, check }) =>
                    line === comment.line &&
                    check.written === comment.written &&
                    updatedShapeText(check, comment.matched) !== undefined
            )
        );
    });
}

// Each round's edits are put in the program as if typed, and the comments checked again; the files'
// own text is put back at the end. (Not runEditMode: it leaves a notebook's other cells unbound.)
export function getShapeUpdates(program: EditableProgram, files: MatchedShapeFile[]): ShapeUpdate[] {
    const originals = new Map<number, { text: string; version: number | null }>();
    const setText = (file: MatchedShapeFile, version: number | null, text: string) => {
        program.setFileOpened(file.uri, version, text);
        program.markFilesDirty([file.uri], /* evenIfContentsAreSame */ true);
    };
    try {
        return settleShapes(program, files, (fileIndex, before, after) => {
            const version = program.getSourceFileInfo(files[fileIndex].uri)?.clientVersion ?? null;
            if (!originals.has(fileIndex)) {
                originals.set(fileIndex, { text: before, version });
            }
            setText(files[fileIndex], version, after);
        });
    } finally {
        originals.forEach(({ text, version }, fileIndex) => setText(files[fileIndex], version, text));
    }
}

function settleShapes(
    program: ProgramView,
    files: MatchedShapeFile[],
    setText: (fileIndex: number, before: string, after: string) => void
): ShapeUpdate[] {
    const updates = new Map<string, ShapeUpdate>();
    // What each comment reads by now.
    const states = files.map((file) => file.comments.map((comment) => ({ ...comment })));
    for (let round = 0; round < maxRounds; round++) {
        let changed = false;
        files.forEach((file, fileIndex) => {
            const current = getChecks(program, file.uri);
            if (!current) {
                return;
            }
            const edits: ShapeFill[] = [];
            states[fileIndex].forEach((comment) => {
                const found = current.checks.find(
                    ({ line, check }) => line === comment.line && check.written === comment.written
                );
                const text = found && updatedShapeText(found.check, comment.matched);
                if (!found || text === undefined || text === comment.written) {
                    return;
                }
                edits.push({ start: found.check.start, end: found.check.end, text });
                const key = `${fileIndex}:${comment.line}`;
                const existing = updates.get(key);
                if (existing) {
                    existing.text = text;
                } else {
                    // A line has one comment, so its start never moves.
                    const character = found.check.start - (current.text.lastIndexOf('\n', found.check.start - 1) + 1);
                    updates.set(key, {
                        file: fileIndex,
                        start: { line: comment.line, character },
                        end: { line: comment.line, character: character + comment.written.length },
                        written: comment.written,
                        text,
                    });
                }
                comment.written = text;
                comment.matched = null;
            });
            if (edits.length > 0) {
                changed = true;
                setText(fileIndex, current.text, applyShapeEdits(current.text, edits));
            }
        });
        if (!changed) {
            break;
        }
    }
    return [...updates.values()].filter((update) => update.text !== update.written);
}
