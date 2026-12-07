# Check model definitions

`bilt check` finds Bilt models in a project and runs the checks Bilt already performs when systems, equations, transforms and implementations are constructed. It also checks source for misuse of Bilt's internal API. It does not need numerical inputs or a configuration file.

Run from the model project:

```shell
uv run bilt check
uv run bilt check .
uv run bilt check src/
uv run bilt check myproject/
```

By default it scans the selected directory for Python files that directly use Bilt's public decorators (`@system`, `@equation`, `@transform`) or `Implementation(...)`, including aliases imported from `bilt`. It imports **only candidate modules**, not every file in the project. Both ordinary package layouts and `src/` layouts work. Directories such as `tests`, `benchmarks`, `scripts`, build directories and virtual environments are skipped by default.

You can optionally add modules that cannot be discovered by inspection, or exclude files, using the consumer project's `pyproject.toml`:

```toml
[tool.bilt.check]
exclude = ["myproject/generated/**"]
modules = ["myproject.dynamic_models"]
# recursive = true  # default for explicitly listed packages
```

The optional `modules` list **adds to automatic discovery**. Repeated `--module` arguments override that list, but still include automatically discovered models. Use `--config` to select a different `pyproject.toml`.

## Public API checks

The checker inspects all selected Python source files, including files that use models without defining them.

| Code | Meaning |
| --- | --- |
| BILT101 | Private Bilt import or namespace |
| BILT102 | Private attribute on a recognised Bilt object |
| BILT103 | Reserved model metadata |
| BILT104 | Internal implementation method |
| BILT105 | Internal backend method |
| BILT106 | Obsolete quantity, tensor or number constructor |
| BILT107 | Obsolete tensor axis API name |
| BILT108 | Suspicious unresolved `.domain.dims` access (non-fatal warning) |
| BILT109 | Tensor runtime check on an explicitly mixed quantity/tensor parameter (non-fatal warning) |

BILT108 warns about unresolved `.domain.dims` access in a file that imports Bilt. The same finding requires manual review in `bilt migrate`; neither command assumes the receiver is a tensor.

BILT109 shares the explicit mixed-parameter recognition used by migration. It asks users to review whether both tensor carriers are intended; it does not flag arbitrary untyped or unitless predicates. Direct shape dispatch without explicit mixed evidence remains a migration review item, not an automatic rewrite.

Use `2.0 * meter` rather than `Quantity(2.0, meter)`, and `tensor(value)` rather than `Tensor.scalar(value)`. The public quantity and tensor protocols are annotations, not constructors. Legacy `Quantity | QuantityTensor` annotations remain supported.

Evaluate models through declared system fields within implementation and backend contexts. If a feature is not available publicly, do not bypass the system interface.

The source checks recognise direct imports, aliases, simple assignments, annotations and straightforward imports and re-export chains between selected files. They are not a complete Python type checker: dynamic dispatch, arbitrary factories and complex re-exports may escape detection. Ordinary methods on unrelated objects are not rejected merely because their names match internal Bilt methods.

## Migrate the old quantity and tensor API

See the [0.5 migration guide](getting-started/migrate-0.5.md) for the recommended upgrade workflow, API changes and manual review examples.

```shell
uv run bilt migrate .
uv run bilt migrate . --write
# Optional: format migrated files with Ruff installed in the project environment
uv run bilt migrate . --write --format
uv run bilt check .
```

Both commands use the same project source selection, default directory exclusions and `[tool.bilt.check].exclude` patterns. Only `check` validates `modules` and `recursive`. Use `--config` with either command to select an alternative configuration. Explicitly target a Python file or a normally skipped directory to migrate it. Symlinked files are skipped, and both commands reject an explicitly selected symlink.

The first command previews a unified diff without writing files. The second applies safe source edits. Use `--format` on the initial preview or write to format changed files with Ruff, if installed. The migration validates AST equivalence after formatting; it does not format unchanged files. Explicitly approved obsolete quantity and tensor imports are removed when their last apparent reference disappears, except for ambiguous or protected imports.
BILT106 and the constructor migration rules share lexical reference analysis and obsolete API definitions. The checker can also recognise references re-exported by selected project files; migration does not automatically rewrite cross-module aliases. Unsupported constructor calls, including `Number(...)`, require manual review rather than guessing the intended value. The migration uses the shared source migration framework with the quantity and tensor axis rule sets. It does not import your models. It handles positional and ordered keyword quantity constructors, direct tensor constructors, scalar tensor factories, pointwise unions (including multiline unions without comments), and tensor annotations with directly imported physical dimensions. Required public imports are added automatically, using a fresh alias if necessary.
BILT107 and the axis migration share the same qualified rename specification. Direct imports and known Bilt objects are recognised, including simple assignments and domain property chains. Physical unit dimensions, NumPy APIs and unrelated objects are left alone. Explicit aliases are preserved, and an old local name may be retained as an alias if a clean rename is not safe. Direct isinstance guards on visible local names and parameters provide evidence inside their true branches; direct assertions and negative guards with a single unconditional return or raise narrow subsequent accesses until reassignment or an ambiguous control-flow join. Ordered named tensor arguments are converted to positional arguments; conflicting, reordered or unpacked keyword arguments require manual review. Unresolved `.domain.dims` chains in files importing Bilt are reported for review, not automatically rewritten. Dynamic attribute access, other unresolved object types and cross-module aliases may need manual updates.

The old Tensor class included dimensioned tensors; the new Tensor protocol is unitless. For unchanged parameters explicitly annotated with a union of Tensor and Quantity or QuantityTensor, the migration widens builtin isinstance checks to `(Tensor, QuantityTensor)`. Other runtime tensor checks remain manual review items: a bare Tensor annotation or an untyped value does not establish the intended classification. Ambiguous expressions, reordered quantity keywords and commented expressions also remain for review.
Ordinary functions and async functions can be migrated using lexical scope information from Python's symbol table. Stable, unconditional imports are recognised; shadowed names, mutable globals, closure bindings and conditional imports are not assumed to refer to Bilt. Direct quantity unions in annotations may use unique, unshadowed imports from a recognised module-level `typing.TYPE_CHECKING` guard. This type-only evidence is not used for executable expressions. Names potentially rebound by loops or exception-handling constructs are treated as unknown at ambiguous control-flow boundaries; unaffected bindings and explicit imports within a suite can still be recognised. Uncommented multiline calls, nested constructor calls, ordinary comprehension bodies and lambdas with stable global imports are migrated. Comprehension targets and lambda parameters cannot accidentally resolve to shadowed imports. Class-suite comprehensions, ambiguous closure aliases, comments inside calls and conservatively retained imports may still need manual cleanup. Review the diff and run the model tests afterwards.
Exit status 1 means that manual review or a source error remains; 2 means the target is invalid.

## Run with prek

Add a local hook to your project's `prek.toml`:

```toml
[[repos]]
repo = "local"

[[repos.hooks]]
id = "bilt-check"
name = "Check Bilt models"
entry = "uv run bilt check ."
language = "system"
pass_filenames = false
always_run = true
```

The hook uses the project's environment, where Bilt and the model's dependencies are installed. Run `prek run bilt-check --all-files` to try it.

## Scope and limitations

Discovery is based on Python source, not a complete static analysis. It recognises direct Bilt imports and aliases, but can miss re-exported decorators, dynamically created models or model factories requiring execution. Add such modules explicitly when needed. A module imported successfully is **not a guarantee** that a factory inside it was executed.

Imports execute module-level Python code. For recognised top-level Bilt definitions, a failed definition does not prevent independent later definitions from being checked. Definitions depending on a failed one are reported as skipped. The recovery mechanism is intentionally limited to recognised top-level declarations; nested Python code and unrelated Python errors retain normal behaviour. Bilt checks definitions constructed by imports, including dimensional consistency, declarations and subsystem wiring. It does not invoke transforms with dummy values, perform numerical evaluation, test structural solvability or infer tensor domains without inputs. Some checks remain runtime-dependent.

Files with Python syntax errors encountered during discovery are reported rather than silently ignored. No Bilt models found is a failure, not a successful check.

Exit status: `0` for success, `1` for model or source errors, `2` for invalid CLI usage or configuration.

Direct calls to stable, undecorated synchronous module helpers with explicit Bilt return annotations also provide object evidence. Imported helpers with explicit supported return annotations are also recognised through the project index. Generators and ambiguous return types are not inferred by the migration.

Both commands analyse project dependencies even when a single file is selected, but report findings only for selected sources.
