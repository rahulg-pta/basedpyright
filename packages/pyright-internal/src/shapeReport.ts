/*
 * shapeReport.ts
 *
 * The CLI's `--shapes`: every shape comment of the checked files, checked against what the fork
 * works out (the same checks the editor draws), and, with `--fill`, the `[?]` markers written out
 * as real comments (`--update`: mismatched comments too; `--diff`: shown, not written).
 *
 *     hooks.py:109  [B T 1]    confirmed
 *     hooks.py:111  [C B T D]  C, B unverified
 *     hooks.py:87   [B T V]    mismatch: the fork works out [B T E] (V vs E)
 *     hooks.py:92   [?]        not worked out
 */

import { readFileSync, writeFileSync } from 'fs';
import path from 'path';

import { Program } from './analyzer/program';
import { ShapeFill, applyShapeEdits, getShapeCommentChecks, getShapeFills, getShapeMarkers } from './analyzer/tensorShapes';
import { convertOffsetToPosition } from './common/positionUtils';
import { Uri } from './common/uri/uri';

export interface ShapeReportOptions {
    fill: boolean;
    update: boolean;
    diff: boolean;
}

interface Row {
    line: number;
    shape: string;
    status: string;
}

// Returns whether a mismatch is left (after `--update`, the ones it couldn't rewrite).
export function reportShapes(program: Program, options: ShapeReportOptions): boolean {
    const separator = program.configOptions.diagnosticRuleSet.shapeSeparator;
    if (!separator) {
        console.error('--shapes: no shapeSeparator in the config, so the fork shows no shapes');
        return true;
    }
    const evaluator = program.evaluator;
    if (!evaluator) {
        return true;
    }
    const totals = { confirmed: 0, partial: 0, unverified: 0, mismatch: 0, filled: 0, unfilled: 0, updated: 0 };
    let mismatchLeft = false;

    // A notebook's code cells are files of their own here (the notebook's uri with the cell's
    // position among its Python code cells as the fragment): their edited texts are collected per
    // notebook and written into its JSON at the end.
    const cellOf = (uri: Uri) => (uri.getFilePath().endsWith('.ipynb') && /^\d+$/.test(uri.fragment) ? Number(uri.fragment) : undefined);
    const notebookEdits = new Map<string, { name: string; cells: Map<number, { before: string; after: string }> }>();
    const files = program
        .getUserFiles()
        .map((info) => info.uri)
        .sort((a, b) => {
            const pathA = a.getFilePath();
            const pathB = b.getFilePath();
            return pathA !== pathB ? (pathA < pathB ? -1 : 1) : (cellOf(a) ?? 0) - (cellOf(b) ?? 0);
        });
    for (const uri of files) {
        const cell = cellOf(uri);
        if (uri.getFilePath().endsWith('.ipynb') && cell === undefined) {
            continue;
        }
        const parseResults = program.getParseResults(uri);
        if (!parseResults) {
            continue;
        }
        const text = parseResults.text;
        const lines = parseResults.tokenizerOutput.lines;
        const lineOf = (offset: number) => convertOffsetToPosition(offset, lines).line + 1;
        const parseTree = parseResults.parserOutput.parseTree;
        const getType = (node: Parameters<typeof evaluator.getType>[0]) => evaluator.getType(node);

        const checks = getShapeCommentChecks(parseTree, getType, text, separator);
        const markers = getShapeMarkers(parseTree, getType, separator).filter(
            (marker) => text.slice(marker.offset - 1, marker.offset + 2) === '[?]'
        );
        const fills = options.fill ? getShapeFills(parseTree, getType, separator, text) : [];
        const updates: ShapeFill[] = [];
        const rows: Row[] = [];

        for (const check of checks) {
            totals[check.status]++;
            let status: string;
            if (check.status === 'confirmed') {
                status = 'confirmed';
            } else if (check.status === 'unverified') {
                status = 'unverified';
            } else if (check.status === 'partial') {
                const dims = check.ranges
                    .filter((range) => range.status === 'unverified' && range.kind !== 'bracket')
                    .map((range) => text.slice(range.start, range.end));
                status = dims.length > 0 ? `${dims.join(', ')} unverified` : 'partly unverified';
            } else {
                const fix = check.inferred !== undefined ? `the fork works out ${check.inferred}` : 'disagrees';
                status = `mismatch: ${fix}${check.detail ? ` (${check.detail})` : ''}`;
                if (options.update && check.inferred !== undefined) {
                    updates.push({ start: check.start, end: check.end, text: check.inferred });
                    status += options.diff ? ' -> would update' : ' -> updated';
                    totals.updated++;
                    // --diff writes nothing, so the mismatch stays.
                    mismatchLeft ||= options.diff;
                } else {
                    mismatchLeft = true;
                }
            }
            rows.push({ line: lineOf(check.start), shape: check.written, status });
        }
        for (const marker of markers) {
            const fill = fills.find((f) => f.start === marker.offset - 1);
            if (marker.text === '?') {
                totals.unfilled++;
                rows.push({ line: lineOf(marker.offset), shape: '[?]', status: 'not worked out' });
            } else if (fill) {
                totals.filled++;
                rows.push({ line: lineOf(marker.offset), shape: '[?]', status: `-> ${fill.text}` });
            } else {
                rows.push({
                    line: lineOf(marker.offset),
                    shape: '[?]',
                    status: `${marker.prefix ?? ''}[${marker.text}]${marker.suffix ?? ''} (--fill writes it)`,
                });
            }
        }
        if (rows.length === 0) {
            continue;
        }

        const filePath = path.relative(process.cwd(), uri.getFilePath());
        const name = cell === undefined ? filePath : `${filePath} cell ${cell + 1}`;
        rows.sort((a, b) => a.line - b.line);
        const shapeWidth = Math.max(...rows.map((row) => row.shape.length));
        for (const row of rows) {
            console.info(`${name}:${row.line}  ${row.shape.padEnd(shapeWidth)}  ${row.status}`);
        }

        const edits = [...fills, ...updates];
        if (edits.length > 0) {
            const edited = applyShapeEdits(text, edits);
            if (options.diff) {
                printDiff(name, text, edited);
            } else if (cell !== undefined) {
                const notebook = notebookEdits.get(uri.getFilePath()) ?? { name: filePath, cells: new Map() };
                notebook.cells.set(cell, { before: text, after: edited });
                notebookEdits.set(uri.getFilePath(), notebook);
            } else {
                writeFileSync(uri.getFilePath(), edited, 'utf8');
            }
        }
    }
    notebookEdits.forEach((notebook, filePath) => writeNotebook(filePath, notebook.name, notebook.cells));

    const parts = [
        `${totals.confirmed} confirmed`,
        `${totals.partial} partial`,
        `${totals.unverified} unverified`,
        `${totals.mismatch} mismatch`,
    ];
    if (options.update) {
        parts.push(`${totals.updated} updated`);
    }
    if (options.fill) {
        parts.push(`${totals.filled} filled`);
    }
    parts.push(`${totals.unfilled} [?] not worked out`);
    const verb = options.diff ? ' (--diff: nothing written)' : '';
    console.info(`---\n${parts.join(', ')}${verb}`);
    return mismatchLeft;
}

// The changed lines, `-` before and `+` after, one hunk per line (fills and updates never add or
// remove lines).
function printDiff(name: string, before: string, after: string) {
    const a = before.split('\n');
    const b = after.split('\n');
    console.info(`--- ${name}\n+++ ${name}`);
    for (let index = 0; index < Math.min(a.length, b.length); index++) {
        if (a[index] !== b[index]) {
            console.info(`@@ -${index + 1} +${index + 1} @@\n-${a[index]}\n+${b[index]}`);
        }
    }
}

// The code cells the fork reads as Python, in order (as getIPythonCells picks them).
function isPythonCell(cell: any): boolean {
    const vscode = cell.metadata?.vscode;
    return (
        cell.cell_type === 'code' &&
        (typeof vscode !== 'object' || vscode === null || !('languageId' in vscode) || vscode.languageId === 'python')
    );
}

// Writes edited cells into a notebook's JSON. Only when re-serializing the JSON as it is gives the
// file back byte for byte (the indent and the final newline read off the file), so nothing but
// the edited cells' sources changes; else the notebook is left as it is.
function writeNotebook(filePath: string, name: string, cells: Map<number, { before: string; after: string }>) {
    const original = readFileSync(filePath, 'utf8');
    let notebook: any;
    try {
        notebook = JSON.parse(original);
    } catch {
        console.error(`${name}: not JSON, left as it is`);
        return;
    }
    const indent = original.match(/^\{\r?\n([ \t]+)"/)?.[1] ?? 1;
    const newline = original.endsWith('\n') ? '\n' : '';
    const serialize = () => JSON.stringify(notebook, undefined, indent) + newline;
    if (serialize() !== original) {
        console.error(`${name}: its JSON isn't written the way this would write it back, left as it is (save it in the editor to fill it)`);
        return;
    }
    const pythonCells = (notebook.cells ?? []).filter(isPythonCell);
    for (const [index, edit] of cells) {
        const cell = pythonCells[index];
        const source = Array.isArray(cell?.source) ? cell.source.join('') : cell?.source;
        if (source !== edit.before) {
            console.error(`${name} cell ${index + 1}: changed since it was read, left as it is`);
            continue;
        }
        // nbformat's lines: each keeps its newline.
        cell.source = Array.isArray(cell.source) ? edit.after.split(/(?<=\n)/).filter((line) => line !== '') : edit.after;
    }
    writeFileSync(filePath, serialize(), 'utf8');
}
