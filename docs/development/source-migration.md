# Source migration framework

Bilt's internal migration engine is independent of individual API changes. A migration
consists of an ordered tuple of rules, each inspecting an expression or import statement in its lexical
context and optionally proposing a replacement or a manual-review diagnostic.

Rules are callables accepting `(node, context)`, described by `MigrationRule` in `bilt._tooling.migrate.engine`.
The context supplies import and alias resolution and owns a `SourceEditor` (`context.editor`).
The editor supplies source spans and nested edit composition. The context reserves
collision-free import aliases; the engine handles dry runs, file discovery and write mode.
It does not import or execute the source being migrated. Rewrites are validated with the Python parser.

The framework is internal. The public `bilt migrate` command currently applies
quantity/tensor and axis migration rules for Bilt 0.5; see the
[upgrade guide](../getting-started/migrate-0.5.md). Tests exercise the generic
engine independently of these Bilt-specific rules, including an illustrative
non-Bilt API rename.

Scope resolution is deliberately conservative and is not a complete type checker.
Rules should require explicit evidence before rewriting expressions and leave
ambiguous changes for review. Preserve comments and evaluation order, and test
idempotence and shadowing for each rule.

## Optional source cleanup

A migration may register a `CleanupOptions` policy and pass it to
`migrate_source` or `migrate`. Explicitly list fully qualified imports that
are safe to remove. Only imports whose last apparent reference disappeared
during the migration are eligible. Pre-existing unused imports, explicit
re-exports, commented imports, quoted references, package initialisers and
modules using dynamic namespace access are conservatively retained. This is
not a whole-project unused-import analysis.

A caller may also supply a source formatter. The engine rejects formatting
that changes the Python AST. Neither an external formatter nor additional
dependencies are required by the framework. Cleanup runs only on changed
source with no outstanding migration notes.

## Expression generation

Use `context.editor.replace_binary(node, left, "*", right)` to construct a binary
operation from two source expressions. The helper composes nested edits and
checks candidate expressions against a fully grouped reference AST. It removes
parentheses only if the operand grouping and enclosing Python syntax are
unchanged. This preserves evaluation order even for overloaded arithmetic and
non-associative operators.

For other already-rendered expressions, `context.editor.replace_expression(node,
replacement)` applies the same contextual grouping check. Both helpers retain
the engine's existing comment protection and manual-review diagnostics. No
source is executed and no formatter dependency is required.


## Advisory review

An optional `review(original, migrated)` callback runs after rewriting and
cleanup, even when no edits were needed. It returns source-located notes without
changing source. Shape review uses a read-only lexical visitor, not a source editor.
Unlike notes raised by an unsuccessful rewrite, these findings
do not suppress safe cleanup or formatting. Review locations refer to the
candidate migrated source (the output in preview mode). The CLI returns a nonzero
status when review items remain, including in write mode.

The quantity migration flags direct magnitude access at scalar return or selected
NumPy boundaries when there is local evidence of a quantity (an annotation,
preceding assertion, or a negative tensor check in the enclosing branch).
A quantity runtime check alone is not a review item. Direct scalar-unit
construction preserves scalar magnitude typing and does not require a review.
Newly unused approved imports retained by cleanup are also flagged.
Review remaining shape-sensitive findings according to the intended shape;
do not automatically insert casts, scalar conversions or reductions. Retained
import findings describe the current rewrite, not pre-existing unused imports.
These syntactic checks are intentionally incomplete: run the project's type
checker, linter and regression tests after migration. A zero review count is
not proof of semantic equivalence.

## Qualified API renames

`ApiRenames` describes qualified symbols, members and keyword arguments.
`RenameApiRule` applies the same matches that the API checker reports.
Both use the shared object visitor, which distinguishes references from
inferred kinds and follows explicitly known factories and properties.
Unresolved union members prevent single-kind inference.

Identifier edits retain surrounding formatting. For unaliased imports, a
clean local rename is attempted only for a stable module import without
collisions, shadowing, quoted references or dynamic namespace access.
Otherwise, the old local name is preserved as an alias. Explicit aliases
and package initialiser exports are preserved. Implicit cross-module
re-exports outside package initialisers are not analysed.

Project migration uses a source-only index of the original project files to resolve local imports and explicit return annotations. A selected file or directory limits edits, not the dependency analysis; excluded files and ignored directories remain outside the index unless explicitly selected. Source files are never imported or executed by migration.

The shared object analysis recognises direct, stable Bilt system declarations and explicit non-generic `type` aliases. It distinguishes system constructors from instances and annotation-only aliases from runtime callables. Only declared fields with identifiable kinds supply evidence; scalar-or-tensor unions do not establish tensor shape. Inheritance, unknown decorators and dynamic class bodies remain outside this analysis.

The shared guard analysis supports recognised `isinstance` checks on local values and declared system fields, negation and conservative compound conditions. Temporary field evidence is discarded at potentially mutating calls, writes and complex control-flow boundaries. Explicit fixed-length tuple/list assignments propagate individual bindings; arbitrary iterable unpacking and unrecognised properties are not inferred.

A stable undecorated module helper annotated as `object` can supply system evidence when its only return is a direct call to a recognised system constructor or annotated factory, preceded only by simple local assignments or docstrings. Unknown or shadowed factories, alternative returns and decorated functions remain unresolved. Materialising axis names with `tuple(str(axis) for axis in known_domain.axes)` preserves guarded field evidence; arbitrary projections and calls do not. Shape-independent quantities receive a specific review message rather than an inferred tensor domain.

Cleanup reuses the lexical index to identify stable `TYPE_CHECKING` imports. An unused approved type-only import can be removed when the only dynamic access is runtime `getattr`; runtime imports, quoted references, explicit exports and other dynamic namespace access remain protected. Retained unused imports with identifiable cleanup blockers are reported on subsequent runs as well as the first pass. Imports used only in postponed annotations are not automatically moved under `TYPE_CHECKING`: runtime annotation inspection may require them. Ruff remains an optional AST-preserving formatter, not a general-purpose unsafe import fixer.

At a direct `-> float` return with recognised quantity evidence, or a direct `numpy.broadcast_to` return in an explicitly selected non-tensor branch with known quantity evidence, migration can wrap the magnitude in `float(...)`. This uses the existing scalar conversion contract (non-scalar arrays raise rather than flattening). Unknown receivers, shadowed builtins and ambiguous NumPy comparisons remain reviewable. The migration does not introduce a new runtime API or insert assertions that could disappear under optimization.
