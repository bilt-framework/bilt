# Preview feature lifecycle

## Compatibility and validation

Preview APIs may change or be withdrawn before graduation. Opt-in does not
indicate that a physical model has been validated. Preview implementations
must pass normal CI, document supported cases and limitations, and explicitly
reject unsupported cases. Existing supported modelling behaviour should not
change when previews are disabled.

A feature graduates by an explicit release decision, not automatically when
a particular version is reached. At graduation the ordinary API no longer
requires opt-in. Where applicable, the old keyword argument and named context
remain accepted for a documented transition period; the release notes explain
when they may be removed. An abandoned feature may be removed with release
notes identifying the change.

## Documentation lifecycle

Keep experimental API signatures, opt-in examples, limitations and worked
examples in this section, not in the stable API reference or user guide.
Stable pages may link to this section without documenting experimental
behaviour. This section is present in each versioned documentation channel
and is separate from the release candidate site at `/preview/`.

When a feature graduates, move its validated documentation and examples into
the stable sections, update navigation and links, remove obsolete opt-in
instructions, and document any transition compatibility. When a feature is
withdrawn, remove its page, overview entry, navigation entry, and incoming
references in the same change. Do not remove or rewrite stable API material
unless that API itself changes. Update references to the new documentation
location directly; do not retain placeholder pages. Run the normal documentation
checks and strict build for either transition.

