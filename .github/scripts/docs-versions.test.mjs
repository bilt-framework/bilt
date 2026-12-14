import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { configureDocs, configureHome, installationFor, selectVersions, versionManifest, versionNotice, writeStableRedirects } from "./docs-versions.mjs";

const platforms = ["manylinux_2_28_x86_64", "macosx_10_12_x86_64", "macosx_11_0_arm64", "win_amd64"];
const release = (tag, options = {}) => ({
  tag_name: tag, draft: false, prerelease: /(?:a|b|rc)\d+$/.test(tag),
  assets: platforms.map(platform => ({
    name: "bilt-" + tag.replace(/^v/, "") + "-cp315-abi3-" + platform + ".whl",
    state: "uploaded", digest: "sha256:" + "a".repeat(64),
  })),
  ...options,
});

test("select highest complete stable and newer prerelease by numeric version across pages", () => {
  const incomplete = release("0.6.0");
  incomplete.assets.pop();
  const versions = selectVersions([
    [release("0.4.9"), release("0.4.10"), incomplete, release("0.7.0rc1", { draft: true })],
    [release("0.5.0rc2"), release("v0.5.0rc10"), release("0.4.11rc1", { assets: [] })],
  ]);
  assert.deepEqual(versions.map(({ kind, ref, path }) => ({ kind, ref, path })), [
    { kind: "stable", ref: "refs/tags/0.4.10", path: "0.4.10/" },
    { kind: "preview", ref: "refs/tags/v0.5.0rc10", path: "preview/" },
    { kind: "dev", ref: "HEAD", path: "dev/" },
  ]);
});

test("omit preview after stable promotion; reject missing complete stable", () => {
  assert.deepEqual(selectVersions([[release("0.5.0"), release("0.5.0rc1")]]).map(v => v.kind), ["stable", "dev"]);
  assert.throws(() => selectVersions([[release("0.5.0rc1")]]), /No published stable/);
  const broken = release("0.5.0");
  broken.assets[0].digest = null;
  assert.throws(() => selectVersions([[broken]]), /No published stable/);
});

test("mike selector preserves navigation and site name and uses versioned canonical URLs", () => {
  const versions = selectVersions([[release("0.4.1"), release("0.5.0rc1")]]);
  const config = '[project]\nsite_name = "Bilt"\nsite_url = "https://bilt-framework.github.io/bilt/"\nnav = [\n    { "Home" = "index.md" },\n]\n';
  const preview = configureDocs(config, versions[1]);
  assert.match(preview, /site_name = "Bilt"/);
  assert.match(preview, /site_url = "https:\/\/bilt-framework.github.io\/bilt\/preview\/"/);
  assert.ok(preview.includes('nav = [\n    { "Home" = "index.md" },\n]'));
  assert.doesNotMatch(preview, /Stable 0\.4\.1|Development \(main\)/);
  assert.match(preview, /\[project\.extra\.version\]\nprovider = "mike"\ndefault = "stable"/);
  assert.match(versionNotice(versions[2]), /Unreleased development documentation/);
  const withoutPreview = selectVersions([[release("0.4.1")]]);
  assert.doesNotMatch(configureDocs(config, withoutPreview[0]), /\/preview\//);
});

test("installation example matches the documentation channel", () => {
  const versions = selectVersions([[release("0.4.1"), release("0.5.0rc1")]]);
  const source = '## 1. Set up a project\n\nuv add bilt --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt\n';
  assert.equal(installationFor(versions[0], source), source);
  assert.match(installationFor(versions[1], source), /uv add "bilt==0.5.0rc1"/);
  assert.match(installationFor(versions[2], source), /uv add "git\+https:\/\/github.com\/bilt-framework\/bilt.git"/);
});

test("real tutorial preserves the correct primary installation in every channel", () => {
  const versions = selectVersions([[release("0.4.1"), release("0.5.0rc10")]]);
  const source = readFileSync(new URL("../../docs/getting-started/first-model.md", import.meta.url), "utf8");
  const primary = text => text.match(/^uv add .+$/m)?.[0];
  const wheelOptions = "--index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt";
  assert.equal(primary(installationFor(versions[0], source)), "uv add bilt " + wheelOptions);
  const preview = installationFor(versions[1], source);
  assert.equal(primary(preview), 'uv add "bilt==0.5.0rc10" ' + wheelOptions);
  assert.match(preview, /\*\*Preview:\*\*/);
  const dev = installationFor(versions[2], source);
  assert.equal(primary(dev), 'uv add "git+https://github.com/bilt-framework/bilt.git"');
  assert.match(dev, /\*\*Development:\*\*/);
  assert.doesNotMatch(dev, /^uv add bilt --index/m);
});

test("publish exact stable versions from the archival baseline and retain channels", () => {
  const versions = selectVersions([[release("0.4.9"), release("0.5.0"), release("0.5.1"), release("0.6.0"), release("0.7.0rc1")]]);
  assert.deepEqual(versions.map(v => v.path), ["0.6.0/", "0.5.1/", "0.5.0/", "preview/", "dev/"]);
  assert.deepEqual(versionManifest(versions), [
    { version: "0.6.0", title: "Stable 0.6.0", aliases: ["stable"] },
    { version: "0.5.1", title: "0.5.1", aliases: [] },
    { version: "0.5.0", title: "0.5.0", aliases: [] },
    { version: "preview", title: "Preview 0.7.0rc1", aliases: [] },
    { version: "dev", title: "Development (main)", aliases: [] },
  ]);
  const source = readFileSync(new URL("../../docs/getting-started/first-model.md", import.meta.url), "utf8");
  assert.match(installationFor(versions[2], source), /uv add "bilt==0.5.0"/);
  assert.match(versionNotice(versions[2]), /older release/);
  assert.doesNotMatch(versionNotice(versions[2]), /Other versions|0\.5\.1/);
});

test("stable alias and legacy deep links redirect without overwriting version pages", () => {
  const root = mkdtempSync(join(tmpdir(), "bilt-docs-redirect-test-"));
  try {
    mkdirSync(join(root, "0.5.0", "guide"), { recursive: true });
    writeFileSync(join(root, "0.5.0", "index.html"), "version home");
    writeFileSync(join(root, "0.5.0", "guide", "index.html"), "version guide");
    writeStableRedirects(root, "0.5.0/");
    assert.match(readFileSync(join(root, "index.html"), "utf8"), /location\.replace\("0\.5\.0\/index\.html" \+ location\.search \+ location\.hash\)/);
    assert.ok(readFileSync(join(root, "guide", "index.html"), "utf8").includes("../0.5.0/guide/index.html"));
    assert.ok(readFileSync(join(root, "stable", "guide", "index.html"), "utf8").includes("../../0.5.0/guide/index.html"));
    assert.equal(readFileSync(join(root, "0.5.0", "guide", "index.html"), "utf8"), "version guide");
    assert.throws(() => writeStableRedirects(root, "0.5.0/"), /collides/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("tagged homepages no longer describe the removed navigation links", () => {
  const versions = selectVersions([[release("0.5.0"), release("0.6.0")]]);
  const legacy = "Match the documentation to your installed Bilt version. The root site follows the latest stable release; the preview channel is available for a newer published release candidate; the development channel follows `main`. The site navigation identifies the active channel and links to other available versions. Consult the corresponding Git tag for older pinned versions.";
  const home = configureHome("# Bilt\n\n" + legacy + "\n", versions[1]);
  assert.match(home, /older release/);
  assert.match(home, /version selector in the header/);
  assert.doesNotMatch(home, /site navigation|Other versions|Git tag/);
});
