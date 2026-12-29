/*
 * hoverProvider.test.ts
 *
 * hoverProvider tests.
 */

import assert from 'assert';
import { CancellationToken, MarkupContent } from 'vscode-languageserver';

import { HoverProvider } from '../languageService/hoverProvider';
import { parseAndGetTestState, TestState } from './harness/fourslash/testState';

test('import tooltip - import statement', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import [|/*marker1*/matplotlib|].[|/*marker2*/pyplot|]

// @filename: matplotlib/__init__.py
// @library: true
//// """ matplotlib """

// @filename: matplotlib/pyplot.py
// @library: true
//// """ pyplot """
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(module) matplotlib\n```\n---\nmatplotlib',
        marker2: '```python\n(module) pyplot\n```\n---\npyplot',
    });
});

test('import tooltip - import reference', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import matplotlib.pyplot
//// [|/*marker1*/matplotlib|].[|/*marker2*/pyplot|]

// @filename: matplotlib/__init__.py
// @library: true
//// """ matplotlib """

// @filename: matplotlib/pyplot.py
// @library: true
//// """ pyplot """
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(module) matplotlib\n```\n---\nmatplotlib',
        marker2: '```python\n(module) pyplot\n```\n---\npyplot',
    });
});

test('import tooltip - import statement with stubs', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import [|/*marker1*/matplotlib|].[|/*marker2*/pyplot|]

// @filename: matplotlib/__init__.pyi
// @library: true
//// # empty

// @filename: matplotlib/pyplot.pyi
// @library: true
//// # empty

// @filename: matplotlib/__init__.py
// @library: true
//// """ matplotlib """

// @filename: matplotlib/pyplot.py
// @library: true
//// """ pyplot """
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(module) matplotlib\n```\n---\nmatplotlib',
        marker2: '```python\n(module) pyplot\n```\n---\npyplot',
    });
});

test('method tooltip - docstring from implementation when stub uses non-exported name', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// from mylib import foo
//// foo.[|/*marker*/func|]()

// @filename: mylib/__init__.py
// @library: true
//// from ._private import Foo as _Foo
//// foo = _Foo()

// @filename: mylib/_private.py
// @library: true
//// class Foo:
////     """Some class documentation."""
////
////     def func(self) -> int:
////         """Some function documentation."""
////         return 1

// @filename: mylib/__init__.pyi
// @library: true
//// class Foo:
////     def func(self) -> int: ...
////
//// foo: Foo
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(method) def func() -> int\n```\n---\nSome function documentation.',
    });
});

test('function hover shows source default values for stub ellipsis defaults', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|](1)

// @filename: mylib.pyi
//// def f(a: int, b: str = ...) -> None: ...

// @filename: mylib.py
//// def f(a: int, b: int = 3) -> None:
////     ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int, b: str = 3) -> None\n```',
    });
});

test('function hover substitutes multiple stub ellipsis defaults from source', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|]()

// @filename: mylib.pyi
//// def f(a: int = ..., b: str = ...) -> None: ...

// @filename: mylib.py
//// def f(a: int = 3, b: str = "hello") -> None:
////     ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int = 3, b: str = "hello") -> None\n```',
    });
});

test('function hover shows concrete default values when provided by stub', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|]()

// @filename: mylib.pyi
//// def f(a: int = 3, b: str = "hello") -> None: ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int = 3, b: str = "hello") -> None\n```',
    });
});

test('function hover substitutes multiple stub ellipsis defaults for selected overload', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|](1)

// @filename: mylib.pyi
//// from typing import overload
////
//// @overload
//// def f(a: int = ..., b: str = ...) -> None: ...
////
//// @overload
//// def f(a: str = ..., b: str = ...) -> None: ...
////
//// def f(*args, **kwargs) -> None: ...

// @filename: mylib.py
//// def f(a: int = 3, b: str = "hello") -> None:
////     ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int = 3, b: str = "hello") -> None\n```',
    });
});

test('function hover does not substitute unsafe long defaults for stub ellipsis defaults', async () => {
    const longNumber = '9'.repeat(150);
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|](1)

// @filename: mylib.pyi
//// def f(a: int, b: str = ...) -> None: ...

// @filename: mylib.py
//// def f(a: int, b: int = ${longNumber}) -> None:
////     ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int, b: str = ...) -> None\n```',
    });
});

test('function hover does not substitute unsafe multiline defaults for stub ellipsis defaults', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import mylib
////
//// mylib.[|/*marker*/f|](1)

// @filename: mylib.pyi
//// def f(a: int, b: str = ...) -> None: ...

// @filename: mylib.py
//// def f(a: int, b: int = """hello
//// world""") -> None:
////     ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(function) def f(a: int, b: str = ...) -> None\n```',
    });
});

test('import tooltip - import reference - stub files', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import matplotlib.pyplot
//// [|/*marker1*/matplotlib|].[|/*marker2*/pyplot|]

// @filename: matplotlib/__init__.pyi
// @library: true
//// # empty

// @filename: matplotlib/pyplot.pyi
// @library: true
//// # empty

// @filename: matplotlib/__init__.py
// @library: true
//// """ matplotlib """

// @filename: matplotlib/pyplot.py
// @library: true
//// """ pyplot """
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(module) matplotlib\n```\n---\nmatplotlib',
        marker2: '```python\n(module) pyplot\n```\n---\npyplot',
    });
});

test('import tooltip - import submodules statement', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import A.B.[|/*marker*/C|]

// @filename: A/__init__.py
// @library: true
//// # empty

// @filename: A/B/__init__.py
// @library: true
//// # empty

// @filename: A/B/C/__init__.py
// @library: true
//// """ C """
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', { marker: '```python\n(module) C\n```\n---\nC' });
});

test('import tooltip - import submodules reference', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// import A.B.C
//// A.B.[|/*marker*/C|]

// @filename: A/__init__.py
// @library: true
//// # empty

// @filename: A/B/__init__.py
// @library: true
//// # empty

// @filename: A/B/C/__init__.py
// @library: true
//// """ C """
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', { marker: '```python\n(module) C\n```\n---\nC' });
});

test('import tooltip - from import statement with stubs', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// from [|/*marker1*/matplotlib|].[|/*marker2*/pyplot|] import *

// @filename: matplotlib/__init__.pyi
// @library: true
//// # empty

// @filename: matplotlib/pyplot.pyi
// @library: true
//// # empty

// @filename: matplotlib/__init__.py
// @library: true
//// """ matplotlib """

// @filename: matplotlib/pyplot.py
// @library: true
//// """ pyplot """
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(module) matplotlib\n```\n---\nmatplotlib',
        marker2: '```python\n(module) pyplot\n```\n---\npyplot',
    });
});

test('import tooltip - from import submodules statement', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// from A.B.[|/*marker*/C|] import *

// @filename: A/__init__.py
// @library: true
//// # empty

// @filename: A/B/__init__.py
// @library: true
//// # empty

// @filename: A/B/C/__init__.py
// @library: true
//// """ C """
    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', { marker: '```python\n(module) C\n```\n---\nC' });
});

test('import tooltip - check duplicate property', async () => {
    const code = `

// @filename: test.py
//// class Test:
////     def __init__(self) -> None:
////         self.__test = False
////
////     @property
////     def [|/*marker*/test|](self):
////         """Test DocString.
////
////         Returns
////         -------
////         bool
////             Lorem Ipsum
////         """
////         return self.__test

    `;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    state.verifyHover('markdown', {
        marker: '```python\n(property) test: (self: Self@Test) -> bool\n```\n---\nTest DocString.\n\nReturns\n-------\nbool  \n&nbsp;&nbsp;&nbsp;&nbsp;Lorem Ipsum',
    });
});

test('import symbol tooltip - useLibraryCodeForTypes false', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": false
//// }

// @filename: test.py
//// from foo import [|/*marker1*/bar|]
//// from bar.baz1 import [|/*marker2*/baz2|]

// @filename: foo/__init__.py
// @library: true
//// from .bar import bar

// @filename: foo/bar.py
// @library: true
//// class bar: ...

// @filename: bar/baz1/baz2/__init__.py
// @library: true
//// class baz: ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(import) bar: Unknown\n```',
        marker2: '```python\n(module) baz2\n```',
    });
});

test('import symbol tooltip - useLibraryCodeForTypes true', async () => {
    const code = `
// @filename: pyrightconfig.json
//// {
////   "useLibraryCodeForTypes": true
//// }

// @filename: test.py
//// from foo import [|/*marker1*/bar|]

// @filename: foo/__init__.py
// @library: true
//// from .bar import bar

// @filename: foo/bar.py
// @library: true
//// class bar: ...
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\nclass bar()\n```',
    });
});

test('TypedDict doc string', async () => {
    const code = `
// @filename: test.py
//// from typing import [|/*marker*/TypedDict|]

// @filename: typing.py
// @library: true
//// def TypedDict(typename, fields=None, /, *, total=True, **kwargs):
////     """A simple typed namespace. At runtime it is equivalent to a plain dict."""
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker');
    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker: '```python\nclass TypedDict()\n```\n---\nA simple typed namespace. At runtime it is equivalent to a plain dict.',
    });
});

test('hover on class Foo and its __call__ method with overloads', async () => {
    const code = `
// @filename: test.py
//// from typing import overload
//// class Foo:
////     def __init__(self):
////         pass
////
////     @overload
////     def __call__(self, a: int) -> int: pass
////     @overload
////     def __call__(self, a: str) -> str: pass
////     def __call__(self, a: int | str) ->  int | str:
////         return a
////
//// [|/*marker1*/foo|] = Foo()
//// [|/*marker2*/foo|](1)
//// [|/*marker3*/foo|]("hello")
//// [|/*marker4*/foo|]()
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');

    state.openFile(marker1.fileName);

    state.verifyHover('markdown', {
        marker1: '```python\n(variable) foo: Foo\n```\n---\n```python\nfoo = Foo()\n```',
        marker2: '```python\n(variable) def foo(a: int) -> int\n```\n---\n```python\nfoo = Foo()\n```',
        marker3: '```python\n(variable) def foo(a: str) -> str\n```\n---\n```python\nfoo = Foo()\n```',
        marker4:
            '```python\n(variable)\ndef __call__(a: int) -> int: ...\ndef __call__(a: str) -> str: ...\n```\n---\n```python\nfoo = Foo()\n```',
    });
});

test('hover on __call__ method', async () => {
    const code = `
// @filename: test.py
//// class Foo:
////     def __init__(self):
////         pass
////
////     def __call__(self, a: int) -> int:
////         return a
////
//// [|/*marker1*/foo|] = Foo([|/*marker1b*/|])
//// [|/*marker2*/foo|]([|/*marker2b*/1|])[|/*marker2c*/|]
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');

    state.openFile(marker1.fileName);

    state.verifyHoverRanges('markdown', {
        marker1: [
            '```python\n(variable) foo: Foo\n```\n---\n```python\nfoo = Foo()\n```',
            { start: { line: 7, character: 0 }, end: { line: 7, character: 3 } },
        ],
        marker1b: [
            '```python\n(method) def __init__(self: Self@Foo) -> None\n```',
            { start: { line: 7, character: 6 }, end: { line: 7, character: 11 } },
        ],
        marker2: [
            '```python\n(variable) def foo(a: int) -> int\n```\n---\n```python\nfoo = Foo()\n```',
            { start: { line: 8, character: 0 }, end: { line: 8, character: 3 } },
        ],
        marker2b: null,
        marker2c: [
            '```python\n(method) def __call__(self: Self@Foo, a: int) -> int\n```',
            { start: { line: 8, character: 0 }, end: { line: 8, character: 6 } },
        ],
    });
});

test('hover on operators', async () => {
    const code = `
// @filename: test.py
//// class A:
////     pass
//// class B:
////     def __radd__(self, lhs: A) -> "B":
////         return B()
//// A() [|/*marker1*/+|] B()
//// a = 1 [|/*marker2*/+|] 2
//// a [|/*marker3*/+=|] 3
//// b = ([|/*marker4a*/~|]a [|/*marker4b*/&|] 255,)
//// c = 4 [|/*marker5*/*|] b
//// d = 5 not [|/*marker6*/in|] c
//// e = a <[/*marker7a*/] b[0[/*marker7b*/]][/*marker7c*/]
//// f = e [|/*marker8a*/or|] [|/*marker8b*/not|] a
//// g = [1, 2, 3]
//// g[0[/*marker9a*/]][/*marker9b*/] =[/*marker9c*/] h =[/*marker9d*/] g[2[/*marker9e*/]][/*marker9f*/] =[/*marker9g*/] h =[/*marker9h*/] g[1[/*marker9i*/]][/*marker9j*/1]
//// from typing import NotRequired, TypedDict
//// class C(TypedDict): a: int; b: NotRequired[float]
//// i: C = {"a": 2, "b": 1.2}
//// i[[|/*marker10a*/"b"|]] [|/*marker10b*/=|] i[[|/*marker10c*/"a"|]][|/*marker10d*/|]
//// [|/*marker11a*/del|] i[[|/*marker11b*/"b"|]]
//// class D(TypedDict):
////     a: int
////     """an integer"""
////     b: NotRequired[float]
//// j: D | C = {[|/*marker12*/"a"|]: 2}
//// k = j[[|/*marker13a*/"a"|]][|/*marker13b*/|]
//// l = c[1:2[/*marker14a*/]][/*marker14b*/]
//// from enum import Enum
//// class E(Enum): A = 1; B = 2
//// m = E["A"[/*marker15a*/]][/*marker15b*/]
//// n = "abc"[1[/*marker16a*/]][/*marker16b*/]
//// o = 1 [|/*marker17*/**|] 2
    `;

    const state = parseAndGetTestState(code).state;
    const marker1 = state.getMarkerByName('marker1');

    state.openFile(marker1.fileName);

    state.verifyHoverRanges('markdown', {
        marker1: [
            '```python\n(method) def __radd__(self: Self@B, lhs: A) -> B\n```',
            { start: { line: 5, character: 0 }, end: { line: 5, character: 9 } },
        ],
        marker2: [
            '```python\n(method) def __add__(self: Self@int, value: int, /) -> int\n```',
            { start: { line: 6, character: 4 }, end: { line: 6, character: 9 } },
        ],
        marker3: [
            '```python\n(method) def __add__(self: Self@int, value: int, /) -> int\n```',
            { start: { line: 7, character: 0 }, end: { line: 7, character: 6 } },
        ],
        marker4a: [
            '```python\n(method) def __invert__(self: Self@int) -> int\n```',
            { start: { line: 8, character: 5 }, end: { line: 8, character: 7 } },
        ],
        marker4b: [
            '```python\n(method) def __and__(self: Self@int, value: int, /) -> int\n```',
            { start: { line: 8, character: 5 }, end: { line: 8, character: 13 } },
        ],
        marker5: [
            '```python\n(method) def __rmul__(self: Self@tuple[_T_co@tuple], value: SupportsIndex, /) -> tuple[_T_co@tuple, ...]\n```',
            { start: { line: 9, character: 4 }, end: { line: 9, character: 9 } },
        ],
        marker6: [
            '```python\n(method) def __contains__(self: Self@tuple[_T_co@tuple], key: object, /) -> bool\n```',
            { start: { line: 10, character: 4 }, end: { line: 10, character: 14 } },
        ],
        marker7a: [
            '```python\n(method) def __lt__(self: Self@int, value: int, /) -> bool\n```',
            { start: { line: 11, character: 4 }, end: { line: 11, character: 12 } },
        ],
        marker7b: null,
        marker7c: [
            '```python\n(method) def __getitem__(self: Self@tuple[_T_co@tuple], key: SupportsIndex, /) -> _T_co@tuple\n```',
            { start: { line: 11, character: 8 }, end: { line: 11, character: 12 } },
        ],
        marker8a: null,
        marker8b: [
            '```python\n(method) def __bool__(self: Self@int) -> bool\n```',
            { start: { line: 12, character: 9 }, end: { line: 12, character: 14 } },
        ],
        marker9a: null,
        marker9b: [
            '```python\n(method) def __setitem__(self: Self@list[_T@list], key: SupportsIndex, value: _T@list, /) -> None\n```',
            { start: { line: 14, character: 0 }, end: { line: 14, character: 26 } },
        ],
        marker9c: [
            '```python\n(method) def __setitem__(self: Self@list[_T@list], key: SupportsIndex, value: _T@list, /) -> None\n```',
            { start: { line: 14, character: 0 }, end: { line: 14, character: 26 } },
        ],
        marker9d: null,
        marker9e: null,
        marker9f: [
            '```python\n(method) def __setitem__(self: Self@list[_T@list], key: SupportsIndex, value: _T@list, /) -> None\n```',
            { start: { line: 14, character: 11 }, end: { line: 14, character: 26 } },
        ],
        marker9g: [
            '```python\n(method) def __setitem__(self: Self@list[_T@list], key: SupportsIndex, value: _T@list, /) -> None\n```',
            { start: { line: 14, character: 11 }, end: { line: 14, character: 26 } },
        ],
        marker9h: null,
        marker9i: null,
        marker9j: [
            '```python\n(method) def __getitem__(self: Self@list[_T@list], i: SupportsIndex, /) -> _T@list\n```',
            { start: { line: 14, character: 22 }, end: { line: 14, character: 26 } },
        ],
        marker10a: [
            '```python\n(key) b: float\n```',
            { start: { line: 18, character: 2 }, end: { line: 18, character: 5 } },
        ],
        marker10b: [
            '```python\n(method) def __setitem__(self: Self@dict[_KT@dict, _VT@dict], key: _KT@dict, value: _VT@dict, /) -> None\n```',
            { start: { line: 18, character: 0 }, end: { line: 18, character: 15 } },
        ],
        marker10c: [
            '```python\n(key) a: int\n```',
            { start: { line: 18, character: 11 }, end: { line: 18, character: 14 } },
        ],
        marker10d: [
            '```python\n(method) def __getitem__(self: Self@dict[_KT@dict, _VT@dict], key: _KT@dict, /) -> _VT@dict\n```',
            { start: { line: 18, character: 9 }, end: { line: 18, character: 15 } },
        ],
        marker11a: [
            '```python\n(method) def __delitem__(self: Self@dict[_KT@dict, _VT@dict], key: _KT@dict, /) -> None\n```',
            { start: { line: 19, character: 0 }, end: { line: 19, character: 10 } },
        ],
        marker11b: [
            '```python\n(key) b: float\n```',
            { start: { line: 19, character: 6 }, end: { line: 19, character: 9 } },
        ],
        marker12: [
            '```python\n(key) a: int\n```\n---\nan integer\n\n---\n```python\n(key) a: int\n```',
            { start: { line: 24, character: 12 }, end: { line: 24, character: 15 } },
        ],
        marker13a: [
            '```python\n(key) a: int\n```\n---\nan integer\n\n---\n```python\n(key) a: int\n```',
            { start: { line: 25, character: 6 }, end: { line: 25, character: 9 } },
        ],
        marker13b: [
            '```python\n(method) def __getitem__(self: Self@dict[_KT@dict, _VT@dict], key: _KT@dict, /) -> _VT@dict\n```',
            { start: { line: 25, character: 4 }, end: { line: 25, character: 10 } },
        ],
        marker14a: null,
        marker14b: [
            '```python\n(method) def __getitem__(self: Self@tuple[_T_co@tuple], key: slice[Any, Any, Any], /) -> tuple[_T_co@tuple, ...]\n```',
            { start: { line: 26, character: 4 }, end: { line: 26, character: 10 } },
        ],
        marker15a: null,
        marker15b: [
            '```python\n(method) def __getitem__(self: type[_EnumMemberT@__getitem__], name: str) -> _EnumMemberT@__getitem__\n```',
            { start: { line: 29, character: 4 }, end: { line: 29, character: 10 } },
        ],
        marker16a: null,
        marker16b: [
            '```python\n(method) def __getitem__(self: LiteralString, key: SupportsIndex | slice[Any, Any, Any], /) -> LiteralString\n```',
            { start: { line: 30, character: 4 }, end: { line: 30, character: 12 } },
        ],
        marker17: [
            '```python\n(method) def __pow__(self: Self@int, value: _PositiveInteger, mod: None = None, /) -> int\n```',
            { start: { line: 31, character: 4 }, end: { line: 31, character: 10 } },
        ],
    });
});

test('hover return type remains stable after trivial edit for callable-returning function', () => {
    const code = `
// @filename: test.py
//// from collections.abc import Callable
////
//// def [|/*markerA*/a|][**P, R](f: Callable[P, R]):
////     def [|/*markerB*/b|](*args: P.args, **kwargs: P.kwargs):
////         return str(f(*args, **kwargs))
////     return b
////
//// a
`;

    const state = parseAndGetTestState(code).state;
    const markerA = state.getMarkerByName('markerA');

    state.openFile(markerA.fileName);

    // Baseline call with file fully checked.
    state.program.analyzeFile(markerA.fileUri, CancellationToken.None);
    const baselineA = getHoverText(state, 'markerA');
    const baselineB = getHoverText(state, 'markerB');
    assert.strictEqual(
        getHoverSignatureLine(baselineA),
        '(function) def a(f: (**P@a) -> R@a) -> ((**P@a) -> str)',
        `unexpected baseline hover signature for a: ${baselineA}`
    );
    assert.strictEqual(
        getHoverSignatureLine(baselineB),
        '(function) def b(**P@a) -> str',
        `unexpected baseline hover signature for b: ${baselineB}`
    );

    // Trivial edit: insert trailing whitespace after `return b`.
    const file = state.testData.files.find((f) => f.fileUri.key === markerA.fileUri.key);
    assert.ok(file, 'expected to find test file in state');
    const fileText = file.content;
    const target = 'return b\n';
    const offset = fileText.indexOf(target);
    assert.ok(offset >= 0, 'expected to find "return b" in test file');

    state.openFile(file.fileName);
    state.replace(offset + 'return b'.length, 0, ' ');

    // Regression: do not force analysis here. Hover should remain stable.
    const editedA = getHoverText(state, 'markerA');
    const editedB = getHoverText(state, 'markerB');
    assert.strictEqual(
        editedA,
        baselineA,
        `expected hover for a to remain stable after edit: baseline=${baselineA}, edited=${editedA}`
    );
    assert.strictEqual(editedB, baselineB, `expected hover for b to remain stable after edit`);
});

test('hover on self-returning nested function does not recurse infinitely', () => {
    const code = `
// @filename: test.py
//// def [|/*marker*/outer|]():
////     def inner():
////         return inner
////     return inner
////
//// outer
`;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    const hover = getHoverText(state, 'marker');
    assert.strictEqual(hover, '```python\n(function) def outer() -> (() -> ...)\n```');
});

test('hover on mutually-recursive nested functions does not recurse infinitely', () => {
    const code = `
// @filename: test.py
//// def [|/*marker*/outer|]():
////     def left():
////         return right
////     def right():
////         return left
////     return left
////
//// outer
`;

    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('marker');
    state.openFile(marker.fileName);

    const hover = getHoverText(state, 'marker');
    assert.strictEqual(hover, '```python\n(function) def outer() -> (() -> (() -> ...))\n```');
});

test('hover displays attribute documentation for dataclass converter fields', () => {
    const code = `
// @filename: test.py
//// from typing import Any, Callable, TypeVar, Union, dataclass_transform
////
//// InputT = TypeVar("InputT")
//// OutputT = TypeVar("OutputT")
////
//// def field(*, default: Any) -> Any:
////     return default
////
//// def converted_field(*, converter: Callable[[InputT], OutputT], default: Any) -> Any:
////     del converter
////     return default
////
//// @dataclass_transform(kw_only_default=True, field_specifiers=(field, converted_field))
//// class ModelBase:
////     def __init__(self, **values: Any) -> None:
////         self.__dict__.update(values)
////
//// def to_float(value: Union[float, str]) -> float:
////     return float(value)
////
//// class Model(ModelBase):
////     plain: float = field(default=0.0)
////     """Plain field documentation."""
////
////     converted: float = converted_field(default=0.0, converter=to_float)
////     """Converted field documentation."""
////
//// model = Model(converted="1.5")
//// model.[|/*plain*/plain|]
//// model.[|/*converted*/converted|]
`;

    const state = parseAndGetTestState(code).state;
    assert.strictEqual(
        getHoverText(state, 'plain'),
        '```python\n(variable) plain: float\n```\n---\n```python\nplain: float = field(default=0.0)\n```\n---\nPlain field documentation.'
    );
    assert.strictEqual(
        getHoverText(state, 'converted'),
        '```python\n(variable) converted: float\n```\n---\nConverted field documentation.'
    );
});

test('hover shows the code that gave a variable its value', () => {
    const code = `
// @filename: config.py
//// width = 128  # of a token

// @filename: test.py
//// from config import width
////
//// class Block:
////     size: int = 4
////     def __init__(self, n: int):
////         self.n = n * 2  # doubled
////
//// blocks = [Block(1), Block(2)]
//// block = blocks[1]  # the last
//// [|/*simple*/block|]
//// block.[|/*attribute*/n|]
//// block.[|/*field*/size|]
//// [|/*imported*/width|]
////
//// x = 1
//// x = 'a'; y = 2
//// [|/*latest*/x|]
//// if y:
////     x = b''
//// [|/*branches*/x|]
////
//// total = 0
//// for i, b in enumerate(blocks):  # each
////     total += b.n
////     [|/*loop*/i|]
//// [|/*sum*/total|]
////
//// with open('f') as f, open('g') as g:
////     [|/*with*/g|]
//// if (size := len(blocks)) > 1:
////     [|/*walrus*/size|]
//// names = [[|/*comprehension*/b|].n for b in blocks if b]
////
//// def f1(p: int):
////     [|/*param*/p|]
////     p = p + 1
////     [|/*reassigned*/p|]
////     [|/*global*/total|]
////     long = dict(
////         a=1,
////         b=2,
////     )
////     [|/*multiline*/long|]
////     paren = (
////         p
////     )
////     [|/*parens*/paren|]
////     return [|/*later*/after|]
////
//// moved = Block(3)
//// moved = moved.to(moved=1)
//// [|/*ownValue*/moved|]
//// moved = blocks[0].moved
//// [|/*sameNameAttribute*/moved|]
////
//// after = 1
//// after = 2
//// only: int
//// [|/*noValue*/only|]
//// [|/*definition*/z|] = 3
//// """ doc """
`;
    const expected: Record<string, string | undefined> = {
        simple: 'block = blocks[1]  # the last',
        attribute: 'self.n = n * 2  # doubled',
        field: 'size: int = 4',
        imported: 'width = 128  # of a token',
        latest: "x = 'a'",
        branches: "x = 'a'\nx = b''",
        loop: 'for i, b in enumerate(blocks):  # each',
        sum: 'total = 0\ntotal += b.n',
        with: "with open('f') as f, open('g') as g:",
        walrus: 'size := len(blocks)',
        comprehension: 'for b in blocks',
        param: undefined,
        reassigned: 'p = p + 1',
        global: 'total = 0\ntotal += b.n',
        multiline: 'long = dict(\n    a=1,\n    b=2,\n)',
        parens: 'paren = (\n    p\n)',
        later: 'after = 2',
        ownValue: 'moved = Block(3)\nmoved = moved.to(moved=1)',
        sameNameAttribute: 'moved = blocks[0].moved',
        noValue: undefined,
        definition: 'z = 3',
    };

    const state = parseAndGetTestState(code, undefined, 'simple').state;
    const actual = Object.fromEntries(
        Object.keys(expected).map((name) => [name, getHoverSource(getHoverText(state, name))])
    );
    assert.deepStrictEqual(actual, expected);
});

test('hover says which parts of a shape comment are confirmed, to an editor that shows them', () => {
    const code = `
// @filename: pyrightconfig.json
//// { "shapeSeparator": "space" }

// @filename: torch/__init__.pyi
//// class Tensor: ...
//// def randn(*size: int) -> Tensor: ...

// @filename: test.py
//// import torch
//// def f(n: int, make):
////     whole = torch.randn(5, 8)  # [5 8] one per t
////     part = torch.randn(n, 8)  # [rows 8]
////     none = make()  # [5 8]
////     plain = torch.randn(5, 8)
////     [|/*whole*/whole|], [|/*part*/part|], [|/*none*/none|], [|/*plain*/plain|]
`;
    const state = parseAndGetTestState(code).state;
    const getSource = (name: string, showConfirmedShapes: boolean) => {
        const marker = state.getMarkerByName(name);
        const position = state.convertOffsetToPosition(marker.fileName, marker.position);
        const hover = new HoverProvider(
            state.program,
            marker.fileUri,
            position,
            'markdown',
            CancellationToken.None,
            showConfirmedShapes
        ).getHover();
        return (hover!.contents as MarkupContent).value.split('\n---\n')[1].replace(/\u00a0/g, '~');
    };

    // One blank per part, the last part's first: a space for a confirmed one.
    assert.strictEqual(
        getSource('whole', true),
        '```python-confirmed-shapes\nwhole = torch.randn(5, 8)  # [5 8] one per t~~~    \n```'
    );
    assert.strictEqual(
        getSource('part', true),
        '```python-confirmed-shapes\npart = torch.randn(n, 8)  # [rows 8]~ ~~\n```'
    );
    assert.strictEqual(getSource('none', true), '```python\nnone = make()  # [5 8]\n```');
    assert.strictEqual(getSource('plain', true), '```python\nplain = torch.randn(5, 8)\n```');
    assert.strictEqual(getSource('whole', false), '```python\nwhole = torch.randn(5, 8)  # [5 8] one per t\n```');
});

test('hover shows the code of your own function', () => {
    const long = Array.from({ length: 40 }, (_, i) => `////     print(${i})`).join('\n');
    const code = `
// @filename: helpers.py
//// def imported(a):  # one
////     return a

// @filename: site-packages/lib.py
//// # @library: true
//// def installed(a):
////     return a

// @filename: test.py
//// from functools import cache
//// from typing import overload
//// from helpers import imported
//// from lib import installed
////
//// def put_z(new):
////     # the new z
////     def hook(module, args, out):
////         out[0] = new
////
////         return out  # changed
////
////     return hook  # to register
////
//// def documented():
////     """ Says it.
////
////     Twice. """
////
////     x = 1
////
////     return x
////
//// def onlyDoc():
////     """ Says it. """
////
//// def sameLine():
////     """ Says it. """; return 1
////
//// @cache
//// def cached(n: int):
////     return (
////         n
////     )
////
//// @overload
//// def over(a: int) -> int: ...
//// @overload
//// def over(a: str) -> str: ...
//// def over(a):
////     return a
////
//// class Block:
////     def run(self):
////         return 1
////     @property
////     def size(self):
////         return put_z
////
//// def twice(): return 1
//// [|/*first*/twice|]()
//// def twice(): return 2
//// [|/*second*/twice|]()
////
//// def [|/*definition*/long|]():
${long}
////
//// [|/*nested*/put_z|](1)
//// [|/*documented*/documented|]()
//// [|/*onlyDoc*/onlyDoc|]()
//// [|/*sameLine*/sameLine|]()
//// [|/*decorated*/cached|](1)
//// [|/*overloaded*/over|](1)
//// Block().[|/*method*/run|]()
//// Block().[|/*property*/size|]
//// [|/*imported*/imported|](1)
//// [|/*installed*/installed|](1)
//// [|/*long*/long|]()
//// [|/*builtin*/len|]([])
`;
    const expected: Record<string, string | undefined> = {
        first: 'def twice(): return 1',
        second: 'def twice(): return 2',
        definition: undefined,
        nested: 'def put_z(new):\n    # the new z\n    def hook(module, args, out):\n        out[0] = new\n\n        return out  # changed\n\n    return hook  # to register',
        documented: 'def documented():\n    x = 1\n\n    return x',
        onlyDoc: undefined,
        sameLine: 'def sameLine():\n    """ Says it. """; return 1',
        decorated: '@cache\ndef cached(n: int):\n    return (\n        n\n    )',
        overloaded: 'def over(a):\n    return a',
        method: 'def run(self):\n    return 1',
        property: '@property\ndef size(self):\n    return put_z',
        imported: 'def imported(a):  # one\n    return a',
        installed: undefined,
        long: ['def long():', ...Array.from({ length: 29 }, (_, i) => `    print(${i})`), '...'].join('\n'),
        builtin: undefined,
    };

    const state = parseAndGetTestState(code, undefined, 'first').state;
    const actual = Object.fromEntries(
        Object.keys(expected).map((name) => [name, getHoverSource(getHoverText(state, name))])
    );
    assert.deepStrictEqual(actual, expected);
});

test('hover says which shapes in the code of a function are confirmed', () => {
    const code = `
// @filename: pyrightconfig.json
//// { "shapeSeparator": "space" }

// @filename: torch/__init__.pyi
//// class Tensor: ...
//// def randn(*size: int) -> Tensor: ...

// @filename: test.py
//// import torch
//// def f(make):
////     whole = torch.randn(5, 8)  # [5 8]
////     none = make()  # [5 8]
////     return whole
//// [|/*call*/f|](1)
`;
    const state = parseAndGetTestState(code).state;
    const marker = state.getMarkerByName('call');
    const hover = new HoverProvider(
        state.program,
        marker.fileUri,
        state.convertOffsetToPosition(marker.fileName, marker.position),
        'markdown',
        CancellationToken.None,
        /* showConfirmedShapes */ true
    ).getHover();
    const value = (hover!.contents as MarkupContent).value.replace(/\u00a0/g, '~');
    assert.ok(
        value.endsWith(
            '```python-confirmed-shapes\ndef f(make):\n    whole = torch.randn(5, 8)  # [5 8]    \n    none = make()  # [5 8]\n    return whole\n```'
        ),
        value
    );
});

// The second python block of a hover: the variable's source.
function getHoverSource(hover: string): string | undefined {
    return hover.split('```python\n')[2]?.split('\n```')[0];
}

function getHoverText(state: TestState, markerName: string): string {
    const marker = state.getMarkerByName(markerName);
    const position = state.convertOffsetToPosition(marker.fileName, marker.position);
    const hover = new HoverProvider(
        state.program,
        marker.fileUri,
        position,
        'markdown',
        CancellationToken.None
    ).getHover();
    assert.ok(hover, `expected hover result for marker ${markerName}`);
    assert.ok(MarkupContent.is(hover.contents), `expected MarkupContent for marker ${markerName}`);
    return hover.contents.value;
}

function getHoverSignatureLine(hover: string): string {
    const lines = hover.split('\n');
    assert.ok(lines.length >= 2, `unexpected hover format: ${hover}`);
    return lines[1];
}
