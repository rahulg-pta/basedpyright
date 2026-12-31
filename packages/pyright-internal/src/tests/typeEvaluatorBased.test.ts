import assert from 'assert';
import { BasedConfigOptions, ConfigOptions } from '../common/configOptions';
import { DiagnosticRule } from '../common/diagnosticRules';
import { pythonVersion3_8, pythonVersion3_14, pythonVersion3_15 } from '../common/pythonVersion';
import { Uri } from '../common/uri/uri';
import { UriEx } from '../common/uri/uriUtils';
import { resolveSampleFilePath, typeAnalyzeSampleFiles, validateResults, validateResultsButBased } from './testUtils';

test('reportUnreachable', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportUnreachable = 'error';
    const analysisResults = typeAnalyzeSampleFiles(['unreachable1.py'], configOptions);
    validateResultsButBased(analysisResults, {
        errors: [78, 89, 106, 110, 118, 126, 135].map((line) => ({ code: DiagnosticRule.reportUnreachable, line })),
        infos: [{ line: 95 }, { line: 98 }],
        hints: [{ line: 102 }],
    });
});

test('reportUnreachable TYPE_CHECKING', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportUnreachable = 'error';
    configOptions.diagnosticRuleSet.reportUnnecessaryComparison = 'error';
    const analysisResults = typeAnalyzeSampleFiles(['unreachable2.py'], configOptions);

    //TODO: should type checking unreachable blocks still always be reported with the unreachable hint?????
    validateResultsButBased(analysisResults, {});
});

test('unreachable assert_never', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportUnreachable = 'error';
    const analysisResults = typeAnalyzeSampleFiles(['unreachableAssertNever.py'], configOptions);

    validateResultsButBased(analysisResults, {
        errors: [
            { code: DiagnosticRule.reportUnreachable, line: 7 },
            { code: DiagnosticRule.reportUnreachable, line: 12 },
            { code: DiagnosticRule.reportUnreachable, line: 17 },
        ],
    });
});

test('default typeCheckingMode=recommended', () => {
    // there's a better test for this in `config.test.ts` which tests it in a more complete way.
    // the logic for loading the config seems very convoluted and messy. the default typeCheckingMode
    // seems to be determined multiple times. and there was an upstream change that broke our defaulting
    // to "all" which went undetected by this test, because it was being changed to "standard" later on.
    // i'm keeping both tests just in case, because i don't really get why it gets set multiple times.
    // maybe this one effects something else
    const configOptions = new BasedConfigOptions(Uri.empty());
    const analysisResults = typeAnalyzeSampleFiles(['unreachable1.py'], configOptions);
    validateResultsButBased(analysisResults, {
        warnings: [
            ...[78, 89, 106, 110, 118, 126, 135].map((line) => ({ code: DiagnosticRule.reportUnreachable, line })),
            { line: 19, code: DiagnosticRule.reportUnknownParameterType },
            { line: 33, code: DiagnosticRule.reportUnknownParameterType },
            { line: 33, code: DiagnosticRule.reportInvalidAbstractMethod },
            { line: 102, code: DiagnosticRule.reportUnusedVariable },
            { line: 113, code: DiagnosticRule.reportUnknownParameterType },
            { line: 114, code: DiagnosticRule.reportUnnecessaryIsInstance },
            { line: 115, code: DiagnosticRule.reportUnknownVariableType },
            { line: 121, code: DiagnosticRule.reportUnknownParameterType },
            { line: 122, code: DiagnosticRule.reportUnnecessaryIsInstance },
            { line: 123, code: DiagnosticRule.reportUnknownVariableType },
            { line: 133, code: DiagnosticRule.reportUnnecessaryComparison },
        ],
        errors: [
            { line: 16, code: DiagnosticRule.reportUninitializedInstanceVariable },
            { line: 113, code: DiagnosticRule.reportMissingTypeArgument },
            { line: 121, code: DiagnosticRule.reportMissingTypeArgument },
        ],
        infos: [{ line: 95 }, { line: 98 }],
    });
});

test('reportPrivateLocalImportUsage', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportPrivateLocalImportUsage = 'error';
    //TODO: typeAnalyzeSampleFiles should probably do this by default
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_implicit_re_export'));
    const analysisResults = typeAnalyzeSampleFiles(['based_implicit_re_export/baz.py'], configOptions);
    validateResultsButBased(analysisResults, {
        errors: [
            {
                line: 0,
                code: DiagnosticRule.reportPrivateLocalImportUsage,
                message: '"a" is not exported from module "asdf.bar"\n  Import from "asdf.foo" instead',
            },
            {
                line: 0,
                code: DiagnosticRule.reportPrivateLocalImportUsage,
                message: '"b" is not exported from module "asdf.bar"\n  Import from "asdf.foo" instead',
            },
        ],
    });
});

test('reportInvalidCast', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportInvalidCast = 'error';
    const analysisResults = typeAnalyzeSampleFiles(['cast.py'], configOptions);
    validateResultsButBased(analysisResults, {
        errors: [
            { code: DiagnosticRule.reportInvalidCast, line: 4 },
            { code: DiagnosticRule.reportInvalidCast, line: 5 },
        ],
    });
});

test('subscript context manager types on 3.8', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_8;
    const analysisResults = typeAnalyzeSampleFiles(['subscript_check.py'], configOptions);
    const message =
        'Subscript for class "AbstractContextManager" will generate runtime exception; enclose type expression in quotes';
    validateResultsButBased(analysisResults, {
        errors: [
            { code: DiagnosticRule.reportIndexIssue, line: 7, message },
            { code: DiagnosticRule.reportIndexIssue, line: 9, message },
        ],
    });
});

describe('narrowing type vars using their bounds', () => {
    test('enabled', () => {
        const configOptions = new ConfigOptions(Uri.empty());
        configOptions.diagnosticRuleSet.reportUnusedParameter = 'none';
        configOptions.diagnosticRuleSet.strictGenericNarrowing = true;
        const analysisResults = typeAnalyzeSampleFiles(['typeNarrowingUsingBounds.py'], configOptions);
        validateResultsButBased(analysisResults, {
            errors: [],
            infos: [
                { line: 124, message: 'Type of "f" is "<subclass of Callable and staticmethod[..., object]>"' },
                { line: 152, message: 'Type of "value" is "<subclass of Callable and Bar>"' },
            ],
        });
    });
    test('disabled', () => {
        const configOptions = new ConfigOptions(Uri.empty());
        configOptions.diagnosticRuleSet.reportUnusedParameter = 'none';
        configOptions.diagnosticRuleSet.strictGenericNarrowing = false;
        const analysisResults = typeAnalyzeSampleFiles(['typeNarrowingUsingBoundsDisabled.py'], configOptions);
        validateResultsButBased(analysisResults, {});
    });
});

test('`reportUnusedFunction` on `@final` classes', () => {
    const configOptions = new BasedConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportImplicitOverride = 'none';
    const analysisResults = typeAnalyzeSampleFiles(['reportUnusedFunction_final.py'], configOptions);
    validateResultsButBased(analysisResults, {
        warnings: [
            { line: 5, code: DiagnosticRule.reportUnusedFunction },
            { line: 6, code: DiagnosticRule.reportUnusedFunction },
            { line: 11, code: DiagnosticRule.reportUnusedFunction },
            { line: 21, code: DiagnosticRule.reportUnusedFunction },
        ],
    });
});

describe('uninitialized variable checking with init method calling', () => {
    test('uninitialized', () => {
        const configOptions = new BasedConfigOptions(Uri.empty());
        const analysisResults = typeAnalyzeSampleFiles(['uninitializedVariableBased1.py'], configOptions);
        validateResultsButBased(analysisResults, {
            errors: [{ line: 8, code: DiagnosticRule.reportUninitializedInstanceVariable }],
        });
    });
    test('initialized', () => {
        const configOptions = new BasedConfigOptions(Uri.empty());
        const analysisResults = typeAnalyzeSampleFiles(['uninitializedVariableBased2.py'], configOptions);
        validateResultsButBased(analysisResults, {
            errors: [],
        });
    });
});

test('`allowedUntypedLibraries` on overloaded functions', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportUnknownMemberType = 'error';
    //TODO: typeAnalyzeSampleFiles should probably do this by default
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_overloaded_functions_module_name'));

    let analysisResults = typeAnalyzeSampleFiles(['based_overloaded_functions_module_name/foobar.py'], configOptions);
    validateResultsButBased(analysisResults, {
        errors: [
            {
                line: 2,
                code: DiagnosticRule.reportUnknownMemberType,
                message:
                    'Type of "baz" is partially unknown\n  Type of "baz" is "Overload[(a: int, b: Unknown) -> int, (a: str, b: Unknown) -> str]"',
            },
        ],
    });

    configOptions.diagnosticRuleSet.allowedUntypedLibraries = ['foo'];
    analysisResults = typeAnalyzeSampleFiles(['based_overloaded_functions_module_name/foobar.py'], configOptions);
    validateResultsButBased(analysisResults, {});
});

test('`reportInvalidTypeVarUse`', () => {
    const configOptions = new BasedConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportUnusedParameter = 'none';
    const analysisResults = typeAnalyzeSampleFiles(['typeVarBased.py'], configOptions);
    validateResultsButBased(analysisResults, {
        warnings: [
            {
                line: 0,
                code: DiagnosticRule.reportInvalidTypeVarUse,
                message: 'TypeVar "T" appears only once in generic function signature\n  Use "Never" instead',
            },
            {
                line: 1,
                code: DiagnosticRule.reportInvalidTypeVarUse,
                message: 'TypeVar "T" appears only once in generic function signature\n  Use "Never" instead',
            },
            {
                line: 2,
                code: DiagnosticRule.reportInvalidTypeVarUse,
                message: 'TypeVar "T" appears only once in generic function signature\n  Use "object" instead',
            },
        ],
    });
});

describe('dataclass_transform', () => {
    test('skip_replace', () => {
        const configOptions = new ConfigOptions(Uri.empty());
        configOptions.diagnosticRuleSet.enableBasedFeatures = true;
        const analysisResults = typeAnalyzeSampleFiles(['based_dataclass_skip_replace/sample.py'], configOptions);
        validateResultsButBased(analysisResults, {
            errors: [
                {
                    code: DiagnosticRule.reportCallIssue,
                    line: 28,
                    message: 'No parameter named "z"',
                },
                {
                    code: DiagnosticRule.reportAttributeAccessIssue,
                    line: 39,
                    message:
                        'Cannot access attribute "__replace__" for class "B"\n' +
                        '  Attribute "__replace__" is unknown',
                },
                {
                    code: DiagnosticRule.reportAttributeAccessIssue,
                    line: 50,
                    message:
                        'Cannot access attribute "__replace__" for class "C"\n' +
                        '  Attribute "__replace__" is unknown',
                },
                {
                    code: DiagnosticRule.reportAttributeAccessIssue,
                    line: 62,
                    message:
                        'Cannot access attribute "__replace__" for class "D"\n' +
                        '  Attribute "__replace__" is unknown',
                },
                {
                    code: DiagnosticRule.reportAssignmentType,
                    line: 74,
                    message:
                        'Type "Box[int]" is not assignable to declared type "Box[bool]"\n' +
                        '  "Box[int]" is not assignable to "Box[bool]"\n' +
                        '    Type parameter "T@Box" is covariant, but "int" is not a subtype of "bool"\n' +
                        '      "int" is not assignable to "bool"',
                },
            ],
        });
    });
    test('returns a callable protocol', () => {
        // test for an issue that was fixed upstream but didn't have a test. see https://github.com/microsoft/pyright/issues/11015
        const configOptions = new ConfigOptions(Uri.empty());
        const analysisResults = typeAnalyzeSampleFiles(['dataclass_transform_callable_protocol.py'], configOptions);
        validateResultsButBased(analysisResults, {});
    });
    test('changes return type to something else', () => {
        // when the function decorated with `@dataclass_transform` is annotated as returning a different type, we want to ignore it
        // because `dataclass_transform`'s purpose is to transform the decorated class into a dataclass, not some other type.
        // ideally this should be an error, but pydantic (and presumably other libraries that use dataclass_transform) depend on
        // the behavior prior to pyright 1.1.407, which fixed the scenario in the 'returns a callable protocol' test but broke this one.
        // in basedpyright we modify the logic to fix the original issue without introducing a breaking change.
        const configOptions = new ConfigOptions(Uri.empty());
        const analysisResults = typeAnalyzeSampleFiles(
            ['based_dataclass_transform_changes_return_type.py'],
            configOptions
        );
        validateResultsButBased(analysisResults, {});
    });
});

test('enableBasedFeatures', () => {
    const analysisResults = typeAnalyzeSampleFiles(['enable_based_features.py']);
    validateResultsButBased(analysisResults, {
        errors: [
            {
                code: DiagnosticRule.reportGeneralTypeIssues,
                line: 4,
                message:
                    'Argument "skip_replace" is not supported by dataclass_transform\n' +
                    '  set the `enableBasedFeatures` configuration option to `true` to enable this feature',
            },
        ],
    });
});

test('self cannot have default value', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.reportSelfClsDefault = 'error';
    const analysisResults = typeAnalyzeSampleFiles(['based_self_default.py'], configOptions);
    validateResultsButBased(analysisResults, {
        errors: [
            {
                code: DiagnosticRule.reportSelfClsDefault,
                line: 6,
                message: 'Parameter "self" must not have a default value',
            },
            {
                code: DiagnosticRule.reportSelfClsDefault,
                line: 9,
                message: 'Parameter "self" must not have a default value',
            },
            {
                code: DiagnosticRule.reportSelfClsDefault,
                line: 13,
                message: 'Parameter "cls" must not have a default value',
            },
        ],
    });
});

test('frozendict with literal keys', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_15;
    const analysisResults = typeAnalyzeSampleFiles(['based_frozendict.py'], configOptions);
    validateResults(analysisResults, 8);
});

test('dict with literal keys', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_15;
    configOptions.diagnosticRuleSet.strictDictionaryInference = true;
    const analysisResults = typeAnalyzeSampleFiles(['based_dict_entries.py'], configOptions);
    validateResults(analysisResults, 8);
});

test('SimpleNamespace attributes', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    const analysisResults = typeAnalyzeSampleFiles(['based_simple_namespace.py'], configOptions);
    validateResults(analysisResults, 7);
});

test('a dict, frozendict or SimpleNamespace inside a return annotation keeps the returned shapes', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    const analysisResults = typeAnalyzeSampleFiles(['based_shaped_return_nested.py'], configOptions);
    validateResults(analysisResults, 1);
});

test('dict or frozendict return annotation bounds the returned shape', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_15;
    const analysisResults = typeAnalyzeSampleFiles(['based_dict_return_shape.py'], configOptions);
    validateResults(analysisResults, 6);
});

test('frozendict from the frozendict package', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_frozendict_pypi'));
    const analysisResults = typeAnalyzeSampleFiles(['based_frozendict_pypi/sample.py'], configOptions);
    validateResults(analysisResults, 1);
});

test('torch nn.ModuleDict with literal keys', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_moduledict'));
    const analysisResults = typeAnalyzeSampleFiles(['based_moduledict/sample.py'], configOptions);
    validateResults(analysisResults, 2);
});

test("torch's untyped internals don't make its tensor returns Any | Tensor", () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_torch_untyped'));
    const analysisResults = typeAnalyzeSampleFiles(['based_torch_untyped/sample.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('calling a torch nn.Module checks the call against its forward', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_moduledict'));
    const analysisResults = typeAnalyzeSampleFiles(['based_moduledict/module_call.py'], configOptions);
    validateResults(analysisResults, 2);
});

test('a shape comment gives tensors a shape: x = f()  # [B T]', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_moduledict'));
    const analysisResults = typeAnalyzeSampleFiles(['based_moduledict/tensor_shapes.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('tensor shapes worked out from operations: logp[-1], x.sum(-1), a - b, x[1:]', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    // Comments that override what the code gives, on purpose.
    configOptions.diagnosticRuleSet.reportShapeMismatch = 'none';
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/sample.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('tensor shapes of operations that return two tensors: topk, max(dim), sort', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/topk.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('tensor shapes through layers, from sizes and through einops', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/layers.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('project dims ([tool.basedpyright.dims]) name sizes in every file; a docstring `dims:` overrides them', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    configOptions.diagnosticRuleSet.dims = {
        B: 'batch_size',
        T: 'block_size',
        E: 'n_embed',
        nh: 'n_head',
        hs: 'head_size = E/nh',
        X: 'n_ctx',
    };
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/project_dims.py'], configOptions);
    // The one wrong size in call_sizes.
    validateResults(analysisResults, 1);
    assert.match(analysisResults[0].errors[0].message, /"\[B, 3, 64, 64\]" disagrees .* \[B, 3, 32, 32\] \(64 vs 32\)/);
});

test('tensor dtypes: bool and long tensors show it before the shape (Tensor bool[T, T])', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    // Comments that override what the code gives, on purpose.
    configOptions.diagnosticRuleSet.reportShapeMismatch = 'none';
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/dtypes.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('numpy arrays take shapes: reshape, astype, comments, torch.from_numpy', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/numpy_arrays.py'], configOptions);
    validateResults(analysisResults, 0);
});

test("numpy's functions: arrays from sizes, np.f(a), rng.f(size), numpy's own axis rules, rows of an array", () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/numpy_functions.py'], configOptions);
    validateResults(analysisResults, 0);
});

test("a numpy array's dtype from the tensor it comes from (x.byte().numpy()) or from a comment", () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/numpy_dtypes.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('shapes in containers: [[S]] on lists, {str: [S]} on dicts, shared shapes, argument comments, norm, several tensor indices, diagonal, exact division (Dh/2), chunk, unflatten, outer', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const analysisResults = typeAnalyzeSampleFiles(['based_tensor_shapes/collections.py'], configOptions);
    validateResults(analysisResults, 0);
});

test('shapeSeparator "space": every shape prints with spaces; reportShapeCommentStyle finds comments with commas', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'space';
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));

    // Off by default.
    const offResults = typeAnalyzeSampleFiles(['based_tensor_shapes/shape_style.py'], configOptions);
    validateResults(offResults, 0);
    assert.deepStrictEqual(
        offResults[0].infos.filter((info) => info.getRule() === DiagnosticRule.reportShapeCommentStyle),
        []
    );

    configOptions.diagnosticRuleSet.reportShapeCommentStyle = 'information';
    const results = typeAnalyzeSampleFiles(['based_tensor_shapes/shape_style.py'], configOptions);
    const lines = results[0].infos
        .filter((info) => info.getRule() === DiagnosticRule.reportShapeCommentStyle)
        .map((info) => `${info.range.start.line + 1}:${info.range.start.character}-${info.range.end.character} ${info.message}`);
    assert.deepStrictEqual(lines, [
        '9:15-23 Shape comment "[B, T]" is in the other style: shapeSeparator is "space"',
        '13:36-52 Shape comment "long[B, T + 1]" is in the other style: shapeSeparator is "space"',
        '22:15-34 Shape comment "[B T D], [B, T]" is in the other style: shapeSeparator is "space"', // one element is enough
        '31:22-30 Shape comment "[B, T]" is in the other style: shapeSeparator is "space"', // a parameter's comment
        '34:9-15 Shape comment "[B, T]" is in the other style: shapeSeparator is "space"', // a docstring's `out:` line
        '40:9-15 Shape comment "[B, T]" is in the other style: shapeSeparator is "space"', // a top comment line
        '46:12-18 Shape comment "[B, T]" is in the other style: shapeSeparator is "space"', // several names
    ]);
});

test('without shapeSeparator the fork shows no shapes', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const results = typeAnalyzeSampleFiles(['based_tensor_shapes/no_shape_style.py'], configOptions);
    validateResults(results, 0);
});

test('reportShapeMismatch: a shape comment that disagrees with the code', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));
    const results = typeAnalyzeSampleFiles(['based_tensor_shapes/shape_checks.py'], configOptions);
    const lines = results[0].errors
        .filter((error) => error.getRule() === DiagnosticRule.reportShapeMismatch)
        .map((error) => `${error.range.start.line + 1}: ${error.message}`);
    assert.deepStrictEqual(lines, [
        '16: Shape comment "[B, T, D]" disagrees with the code: the fork works out [B, T, 1] (D vs 1)',
        '17: Shape comment "[B, T, D]" disagrees with the code: the fork works out [B, T] (3 dims vs 2)',
        '18: Shape comment "[2, 4]" disagrees with the code: the fork works out [2, 3] (4 vs 3)',
        '19: Shape comment "[B, T, V]" disagrees with the code: the fork works out [B, T, D] (V vs D)',
        '20: Shape comment "long[B, T, D]" disagrees with the code: the fork works out bool[B, T, D] (long vs bool)',
        '21: Shape comment "[B, T, D]" disagrees with the code: the fork works out [[B, T, D]] ([[B, T, D]] is not one tensor)',
        '38: Shape comment "[B, D]" disagrees with the code: the fork works out [B, T, D] (2 dims vs 3)',
        '44: Shape comment "[B, T]" disagrees with the code: the fork works out [B, T, D] (2 dims vs 3)',
        '66: Shape comment "[B, T]" disagrees with the code: the fork works out [2, T+1] (T vs T+1)',
        '76: Shape comment "[bool[1, T]]" disagrees with the code: the fork works out [long[1, T]] (bool vs long)',
        '91: Shape comment "[3, D]" disagrees with the code: the fork works out [3, D/2] (D vs D/2)',
        '92: Shape comment "[3, D]" disagrees with the code: the fork works out [3, 3*(D/2)] (D vs 3*(D/2))',
        '108: Shape comment "[3, D]" disagrees with the code: the fork works out [3, D+1] (D vs D+1)',
        '109: Shape comment "[3, D]" disagrees with the code: the fork works out [3, D/H] (D vs D/H)',
        '125: Shape comment "[B, 3, 64, 64]" disagrees with the code: the fork works out [B, 3, SIZE, SIZE] (64 vs SIZE=32)',
        '127: Shape comment "[4, 3, 32, 32]" disagrees with the code: the fork works out [B, 3, SIZE, SIZE] (4 vs B=1)',
        '141: Shape comment "[4, 3, 32, 32]" disagrees with the code: the fork works out [B, 3, SIZE, SIZE] (4 vs B=1)',
        '142: Shape comment "[1, 3, 32, 32]" disagrees with the code: the fork works out [B, 3, 32, 32] (1 vs B)',
        '153: Shape comment "[3, 4]" disagrees with the code: the fork works out np.float64[3, 4] (a numpy array: write np)',
        '154: Shape comment "np[B, T]" disagrees with the code: the fork works out [B, T] (a tensor, not a numpy array)',
        '155: Shape comment "np.uint8[3, 4]" disagrees with the code: the fork works out np.float64[3, 4] (uint8 vs float64)',
        '166: Shape comment "[B, T, V]" disagrees with the code: the fork works out [B, T] (3 dims vs 2)',
    ]);

    // Without a shape style, no shapes and no checks.
    configOptions.diagnosticRuleSet.shapeSeparator = undefined;
    const offResults = typeAnalyzeSampleFiles(['based_tensor_shapes/shape_checks.py'], configOptions);
    assert.strictEqual(offResults[0].errors.filter((e) => e.getRule() === DiagnosticRule.reportShapeMismatch).length, 0);
});

test('reportRedundantShapeComment: a shape comment the fork works out anyway', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.diagnosticRuleSet.shapeSeparator = 'comma';
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_tensor_shapes'));

    // Off by default.
    const offResults = typeAnalyzeSampleFiles(['based_tensor_shapes/redundant.py'], configOptions);
    assert.deepStrictEqual(
        offResults[0].infos.filter((info) => info.getRule() === DiagnosticRule.reportRedundantShapeComment),
        []
    );

    configOptions.diagnosticRuleSet.reportRedundantShapeComment = 'information';
    const results = typeAnalyzeSampleFiles(['based_tensor_shapes/redundant.py'], configOptions);
    const lines = results[0].infos
        .filter((info) => info.getRule() === DiagnosticRule.reportRedundantShapeComment)
        .map((info) => `${info.range.start.line + 1}:${info.range.start.character}-${info.range.end.character} ${info.message}`);
    assert.deepStrictEqual(lines, [
        '5:31-42 Shape comment "[B, T, V]" can be removed: the shape is worked out without it', // from randn's sizes
        '6:32-43 Shape comment "[B, T, V]" can be removed: the shape is worked out without it',
        '7:23-32 Shape comment "[B T V]" can be removed: the shape is worked out without it', // spaces or commas
        '8:22-30 Shape comment "[B, V]" can be removed: the shape is worked out without it',
        '11:39-52 Shape comment "each [T, V]" can be removed: the shape is worked out without it', // one shape for both names
        '12:34-53 Shape comment "[B, T, V], [T, V]" can be removed: the shape is worked out without it',
        '13:40-53 Shape comment "each [T, V]" can be removed: the shape is worked out without it', // a generator's elements
        '19:4-17 Shape comment "[B, T]" can be removed: the shape is worked out without it', // an `out:` line
        '31:20-28 Shape comment "[B, T]" can be removed: the shape is worked out without it', // after the signature's colon
        '37:29-41 Shape comment "long[B, T]" can be removed: the shape is worked out without it', // the same dtype
        '38:23-34 Shape comment "[B, T, V]" can be removed: the shape is worked out without it', // no dtype written: the shape's enough
        '47:34-39 Shape comment "[C]" can be removed: the shape is worked out without it', // an argument's comment (not [Q, B, T, E]: a count)
        '54:36-46 Shape comment "[[T, V]]" can be removed: the shape is worked out without it', // a list's elements (not `L * [[T, V]]`: a count)
        '61:22-30 Shape comment "[B, T]" can be removed: the shape is worked out without it', // a return's comment
        '66:20-33 Shape comment "[B, T], [T]" can be removed: the shape is worked out without it', // element by element
        '71:25-38 Shape comment "each [B, T]" can be removed: the shape is worked out without it', // (not 75: no x shape; not 80: a marker)
        '86:25-33 Shape comment "[B, T]" can be removed: the shape is worked out without it', // a dict entry's comment (not 87: no shape)
    ]);
});

test('plt.subplots(n, m) with a known shape gives an array of Axes', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    configOptions.projectRoot = UriEx.file(resolveSampleFilePath('based_matplotlib'));
    const analysisResults = typeAnalyzeSampleFiles(['based_matplotlib/sample.py'], configOptions);
    validateResults(analysisResults, 1);
});

test('float ** float is float, or complex for literal numbers that make one', () => {
    const configOptions = new ConfigOptions(Uri.empty());
    configOptions.defaultPythonVersion = pythonVersion3_14;
    const analysisResults = typeAnalyzeSampleFiles(['based_float_power.py'], configOptions);
    validateResults(analysisResults, 0);
});
