/*
 * shapeText.ts
 *
 * Shape text, read and written: "C, B, T, V" or "C B T V" is the dims C, B, T and V. Shared by
 * the shape inference (tensorShapes.ts) and the type printer, which writes every shape in the
 * project's style (`shapeSeparator`).
 */

export interface Shape {
    dims: string[];
    sep: string | undefined;
}

export function splitTopLevel(text: string, isSplit: (char: string) => boolean): string[] {
    const parts: string[] = [];
    let depth = 0;
    let current = '';
    for (const char of text) {
        if (char === '(' || char === '[' || char === '{') {
            depth++;
        } else if (char === ')' || char === ']' || char === '}') {
            depth--;
        }
        if (depth === 0 && isSplit(char)) {
            parts.push(current);
            current = '';
        } else {
            current += char;
        }
    }
    parts.push(current);
    return parts;
}

export function parseShape(text: string): Shape | undefined {
    const trimmed = text.trim();
    if (trimmed === '') {
        return { dims: [], sep: undefined };
    }
    if (splitTopLevel(trimmed, (char) => char === ',').length > 1) {
        const dims = splitTopLevel(trimmed, (char) => char === ',').map((dim) => dim.trim());
        if (dims.some((dim) => dim === '')) {
            return undefined;
        }
        return { dims, sep: ', ' };
    }
    // Space-separated: "C B T V". Operators with spaces around them ("T + 1") stay in one dim.
    const tokens = splitTopLevel(trimmed, (char) => /\s/.test(char)).filter((token) => token !== '');
    const dims: string[] = [];
    const isOperator = (char: string) => '+-*/'.includes(char);
    for (const token of tokens) {
        if (dims.length > 0 && (isOperator(token[0]) || isOperator(dims[dims.length - 1].slice(-1)))) {
            dims[dims.length - 1] += token;
        } else {
            dims.push(token);
        }
    }
    return { dims, sep: dims.length > 1 ? ' ' : undefined };
}

// The project's shape style: `shapeSeparator = "comma"` or `"space"`. With neither, no shapes.
export type ShapeSeparator = 'comma' | 'space';

// The dims in a style: "B, T+1" or "B T+1". A dim keeps no spaces in the space style, so it
// reads as one ("T + 1" is "T+1").
export function joinDims(dims: string[], separator: ShapeSeparator): string {
    return separator === 'space' ? dims.map((dim) => dim.replace(/\s+/g, '')).join(' ') : dims.join(', ');
}

// A shape's text in a style; text that isn't a shape stays as it is.
export function restyleShape(text: string, separator: ShapeSeparator): string {
    const shape = parseShape(text);
    return shape ? joinDims(shape.dims, separator) : text;
}

// Every shape inside brackets in a text (a signature: "([..., E]) -> [..., V]") in a style.
export function restyleBracketedShapes(text: string, separator: ShapeSeparator): string {
    return text.replace(/\[([^\[\]]*)\]/g, (_, inner: string) => `[${restyleShape(inner, separator)}]`);
}
