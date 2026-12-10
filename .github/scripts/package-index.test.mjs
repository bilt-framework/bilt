import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { generateIndex } from "./package-index.mjs";
import { wheelNames } from "./release-assets.mjs";

const repo = "bilt-framework/bilt";
const hash = "a".repeat(64);
const wheel = (version, tag = version) => ({
  name: `bilt-${version}-cp315-abi3-manylinux_2_28_x86_64.whl`,
  browser_download_url: `https://github.com/${repo}/releases/download/${tag}/bilt-${version}-cp315-abi3-manylinux_2_28_x86_64.whl`,
  digest: `sha256:${hash}`,
  state: "uploaded",
});
const complete = (version, tag = version) => wheelNames(tag).map(name => ({
  ...wheel(version, tag), name, browser_download_url: `https://github.com/${repo}/releases/download/${tag}/${name}`,
}));
const release = (tag, assets, extra = {}) => ({ tag_name: tag, draft: false, prerelease: false, assets, ...extra });

test("index contains published stable and prerelease wheels across all API pages, with hashes", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "bilt-index-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  generateIndex([
    [release("0.4.0", [...complete("0.4.0"), { name: "source.tar.gz", state: "uploaded" }])],
    [release("0.4.1", complete("0.4.1")),
      release("0.5.0rc1", complete("0.5.0rc1"), { prerelease: true }),
      release("v0.5.0rc2", complete("0.5.0rc2", "v0.5.0rc2"), { prerelease: true }),
      release("0.5.0rc3", complete("0.5.0rc3"), { draft: true, prerelease: true }),
      release("0.5.0", complete("0.5.0"), { draft: true }),
      release("0.5.1", complete("0.5.1").slice(0, 3)),
      release("0.6.0rc1", [{ ...wheel("0.6.0rc1"), state: "new" }], { prerelease: true })],
  ], dir, repo);
  assert.match(readFileSync(join(dir, "index.html"), "utf8"), /href="bilt\/"/);
  const html = readFileSync(join(dir, "bilt", "index.html"), "utf8");
  for (const asset of [wheel("0.4.0"), wheel("0.4.1"), wheel("0.5.0rc1"), wheel("0.5.0rc2", "v0.5.0rc2")]) {
    assert.ok(html.includes(asset.browser_download_url + "#sha256=" + hash));
    assert.ok(html.includes(asset.name));
  }
  for (const excluded of [wheel("0.5.0rc3").name, wheel("0.5.0").name, wheel("0.6.0rc1").name, wheel("0.5.1").name, "source.tar.gz"]) {
    assert.ok(!html.includes(excluded));
  }
});

test("empty index is valid; missing hashes and foreign URLs fail", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "bilt-index-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  generateIndex([[]], dir, repo);
  assert.ok(!readFileSync(join(dir, "bilt", "index.html"), "utf8").includes(".whl"));
  assert.throws(() => generateIndex([[release("0.4.0", [{ ...wheel("0.4.0"), digest: null }])]], dir, repo), /digest/);
  assert.throws(() => generateIndex([[release("0.4.0", [{ ...wheel("0.4.0"), browser_download_url: "https://example.org/x" }])]], dir, repo), /URL/);
});

test("prerelease wheels must match the release tag and asset URL", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "bilt-index-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  assert.throws(() => generateIndex([[release("0.5.0rc1", [wheel("0.5.0")], { prerelease: true })]], dir, repo), /version/);
  assert.throws(() => generateIndex([[release("0.5.0rc1", [wheel("0.5.0rc1", "0.5.0rc2")], { prerelease: true })]], dir, repo), /URL/);
  assert.throws(() => generateIndex([[release("0.5.0rc1", [{ ...wheel("0.5.0rc1"), digest: null }], { prerelease: true })]], dir, repo), /digest/);
});

test("conflicting duplicate wheel filenames fail", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "bilt-index-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  assert.throws(() => generateIndex([[
    release("0.5.0rc1", complete("0.5.0rc1"), { prerelease: true }),
    release("v0.5.0rc1", complete("0.5.0rc1", "v0.5.0rc1"), { prerelease: true }),
  ]], dir, repo), /Duplicate wheel filename/);
});
