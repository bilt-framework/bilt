import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { executionFailures } from "./check-docs-execution.mjs";

test("detect embedded executable Python tracebacks, including highlighted output", () => {
  const directory = mkdtempSync(join(tmpdir(), "bilt-doc-execution-"));
  try {
    const nested = join(directory, "preview-features");
    mkdirSync(nested);
    const bad = join(nested, "index.html");
    writeFileSync(bad, '<pre><span>Traceback</span> (most recent call last):\nFile "/tmp/site/.venv/lib/python3.15/site-packages/markdown_exec/_internal/formatters/python.py"\nModuleNotFoundError: No module named examples</pre>');
    writeFileSync(join(directory, "index.html"), "<pre>Traceback (most recent call last):\nAn intentional example of a user error</pre>");
    assert.deepEqual(executionFailures(directory), [bad]);
    writeFileSync(bad, "<pre>All checks passed</pre>");
    assert.deepEqual(executionFailures(directory), []);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});
