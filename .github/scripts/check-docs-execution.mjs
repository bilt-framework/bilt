// Reject execution errors embedded in rendered Markdown examples.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

export function executionFailures(directory) {
  const failures = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      failures.push(...executionFailures(path));
    } else if (entry.isFile() && entry.name.endsWith(".html")) {
      const html = readFileSync(path, "utf8");
      // Markdown-exec may syntax-highlight the traceback; remove markup
      // before matching its formatter path and Python traceback heading.
      const plain = html.replace(/<[^>]*>/g, "");
      if (plain.includes("Traceback (most recent call last):") &&
          (plain.includes("markdown_exec/_internal/formatters/") ||
           plain.includes("markdown_exec\\_internal\\formatters\\"))) {
        failures.push(path);
      }
    }
  }
  return failures;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const failures = executionFailures(process.argv[2]);
  if (failures.length) {
    console.error("Executable documentation failures:\n" + failures.join("\n"));
    process.exitCode = 1;
  }
}
