// Build the stable, preview and development documentation from isolated Git worktrees.
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

const baseUrl = "https://bilt-framework.github.io/bilt/";

// Keep this in sync with the release-wheels.yml matrix.
const platforms = ["manylinux_2_28_x86_64", "macosx_10_12_x86_64", "macosx_11_0_arm64", "win_amd64"];

function parseTag(tag) {
  const match = /^v?(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$/.exec(tag);
  if (!match) return null;
  const [, major, minor, patch, phase, serial] = match;
  return {
    version: tag.replace(/^v/, ""),
    order: [Number(major), Number(minor), Number(patch), { a: 0, b: 1, rc: 2 }[phase] ?? 3, Number(serial ?? 0)],
    prerelease: Boolean(phase),
  };
}

function compare(a, b) {
  for (let i = 0; i < a.order.length; i++) {
    if (a.order[i] !== b.order[i]) return a.order[i] - b.order[i];
  }
  return 0;
}

function completeWheels(release, version) {
  return platforms.every(platform => release.assets.some(asset =>
    asset.name === "bilt-" + version + "-cp315-abi3-" + platform + ".whl" &&
    asset.state === "uploaded" && /^sha256:[a-f0-9]{64}$/.test(asset.digest ?? "")
  ));
}

export function selectVersions(pages) {
  const releases = pages.flat().filter(release => !release.draft).flatMap(release => {
    const parsed = parseTag(release.tag_name);
    if (!parsed || parsed.prerelease !== release.prerelease || !completeWheels(release, parsed.version)) return [];
    return [{ ...parsed, tag: release.tag_name }];
  }).sort((a, b) => compare(b, a));
  const stable = releases.find(release => !release.prerelease);
  if (!stable) throw new Error("No published stable release with a complete wheel set");
  const preview = releases.find(release => release.prerelease && compare(release, stable) > 0);
  // 0.5.0 is the first supported archival baseline. Older releases may not
  // have the Zensical configuration or executable documentation build contract.
  const archived = releases.filter(release => !release.prerelease && release !== stable &&
    compare(release, { order: [0, 5, 0, 3, 0] }) >= 0);
  return [
    { kind: "stable", label: "Stable " + stable.version, version: stable.version, ref: "refs/tags/" + stable.tag, path: stable.version + "/" },
    ...archived.map(release => ({ kind: "archive", label: release.version, version: release.version, ref: "refs/tags/" + release.tag, path: release.version + "/" })),
    ...(preview ? [{ kind: "preview", label: "Preview " + preview.version, version: preview.version, ref: "refs/tags/" + preview.tag, path: "preview/" }] : []),
    { kind: "dev", label: "Development (main)", ref: "HEAD", path: "dev/" },
  ];
}

// Use Zensical's mike-compatible header selector without modifying navigation.
export function configureDocs(config, current) {
  if (!/^site_name\s*=/m.test(config) || !/^site_url\s*=/m.test(config)) {
    throw new Error("Unsupported Zensical configuration");
  }
  return config
    .replace(/^site_url\s*=.*$/m, "site_url = " + JSON.stringify(baseUrl + current.path))
    + '\n[project.extra.version]\nprovider = "mike"\ndefault = "stable"\n';
}

export function versionNotice(current) {
  const status = current.kind === "dev" ? "Unreleased development documentation. APIs may change."
    : current.kind === "preview" ? "Release candidate documentation. APIs may change before the stable release."
      : current.kind === "archive" ? "Documentation for an older release. Install the matching package version."
      : "Documentation for the latest stable package.";
  return "**" + current.label + "** — " + status;
}

export function installationFor(current, source) {
  const command = "uv add bilt --index bilt=https://bilt-framework.github.io/bilt/packages/ --no-build-package bilt";
  if (current.kind === "stable") return source;
  if (!source.includes(command)) throw new Error("Default installation command not found in first-model.md");
  const replacement = current.kind !== "dev"
    ? command.replace("uv add bilt", 'uv add "bilt==' + current.version + '"')
    : 'uv add "git+https://github.com/bilt-framework/bilt.git"';
  const note = current.kind === "preview"
    ? "**Preview:** pin this release candidate explicitly. Ordinary stable installation may select an older API."
    : current.kind === "archive" ? "**Archived release:** pin this version to match the documentation."
    : "**Development:** install from GitHub (requires a [Rust toolchain](https://www.rust-lang.org/tools/install)). The stable wheel may not provide the API described here.";
  return source.replace(command, replacement).replace("## 1. Set up a project\n", "## 1. Set up a project\n\n" + note + "\n");
}

// The Zensical theme reads the same manifest that mike publishes. The
// existing Pages artifact pipeline remains the sole deployment mechanism.
export function versionManifest(versions) {
  return versions.map(current => ({
    version: current.path.slice(0, -1),
    title: current.label,
    aliases: current.kind === "stable" ? ["stable"] : [],
  }));
}

// Retain old unversioned URLs and the stable alias, including deep links.
// Use relative targets so a local artifact preview also works.
export function redirectPage(target) {
  const escaped = target.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
  return '<!doctype html><html lang="en"><head><meta charset="utf-8">' +
    '<meta name="robots" content="noindex"><link rel="canonical" href="' + escaped + '">' +
    '<script>location.replace(' + JSON.stringify(target).replaceAll("<", "\\u003c") +
    ' + location.search + location.hash)</script>' +
    '<meta http-equiv="refresh" content="0; url=' + escaped + '">' +
    '</head><body><a href="' + escaped + '">Go to stable documentation</a></body></html>\n';
}

export function writeStableRedirects(staged, stablePath) {
  const source = join(staged, stablePath);
  const pages = readdirSync(source, { recursive: true, withFileTypes: true })
    .filter(entry => entry.isFile() && entry.name.endsWith(".html"));
  for (const entry of pages) {
    const original = join(entry.parentPath, entry.name);
    const page = relative(source, original);
    for (const prefix of ["", "stable"]) {
      const destination = join(staged, prefix, page);
      if (existsSync(destination)) throw new Error("Stable redirect collides with " + destination);
      mkdirSync(dirname(destination), { recursive: true });
      const target = relative(dirname(destination), original).split(sep).map(encodeURIComponent).join("/");
      writeFileSync(destination, redirectPage(target));
    }
  }
}

// Older tagged homepages still describe the removed navigation-based selector.
export function configureHome(source, current) {
  if (!source.startsWith("# Bilt\n")) throw new Error("Unexpected documentation homepage");
  const legacy = "Match the documentation to your installed Bilt version. The root site follows the latest stable release; the preview channel is available for a newer published release candidate; the development channel follows `main`. The site navigation identifies the active channel and links to other available versions. Consult the corresponding Git tag for older pinned versions.";
  return source
    .replace(legacy, "Use the version selector in the header to choose documentation matching your installed Bilt version.")
    .replace("The version links in the site navigation also work without JavaScript.\n", "")
    .replace("# Bilt\n", "# Bilt\n\n" + versionNotice(current) + "\n");
}

function run(command, args, cwd) {
  execFileSync(command, args, { cwd, stdio: "inherit" });
}

function buildVersion(root, temporary, output, current, versions) {
  const source = join(temporary, current.kind);
  run("git", ["worktree", "add", "--detach", source, current.ref], root);
  try {
    const config = join(source, "zensical.toml");
    writeFileSync(config, configureDocs(readFileSync(config, "utf8"), current));
    const home = join(source, "docs", "index.md");
    writeFileSync(home, configureHome(readFileSync(home, "utf8"), current));
    const tutorial = join(source, "docs", "getting-started", "first-model.md");
    writeFileSync(tutorial, installationFor(current, readFileSync(tutorial, "utf8")));
    run("rustup", ["toolchain", "install"], source);
    run("uv", ["sync", "--locked", "--no-dev", "--extra", "jax", "--group", "docs", "--all-packages"], source);
    // Use the current build wrapper even for released worktrees that predate it.
    run("uv", ["run", "--no-sync", "python", join(root, "scripts", "build_docs.py")], source);
    if (existsSync(join(source, "scripts", "check_docs_rendering.py"))) {
      run("uv", ["run", "--no-sync", "python", "scripts/check_docs_rendering.py"], source);
    }
    const site = join(source, "site");
    run("node", [join(root, ".github", "scripts", "check-docs-execution.mjs"), site], source);
    if (!existsSync(join(site, "index.html"))) throw new Error("Missing built documentation for " + current.label);
    for (const reserved of ["dev", "preview", "stable", "packages", "versions.json", ...versions.map(version => version.path.slice(0, -1))]) {
      if (existsSync(join(site, reserved))) throw new Error("Documentation output uses reserved path: " + reserved);
    }
    const destination = join(output, current.path);
    mkdirSync(destination, { recursive: true });
    cpSync(site, destination, { recursive: true });
  } finally {
    run("git", ["worktree", "remove", "--force", source], root);
  }
}

function buildSite(pages, output) {
  const root = process.cwd();
  const temporary = mkdtempSync(join(tmpdir(), "bilt-docs-"));
  const versions = selectVersions(pages);
  try {
    // Stage the entire site before replacing the output directory.
    const staged = join(temporary, "site");
    for (const version of versions) {
      console.log("Building " + version.label + " from " + version.ref);
      buildVersion(root, temporary, staged, version, versions);
    }
    writeStableRedirects(staged, versions[0].path);
    writeFileSync(join(staged, "versions.json"), JSON.stringify(versionManifest(versions), null, 2) + "\n");
    rmSync(output, { recursive: true, force: true });
    cpSync(staged, output, { recursive: true });
  } finally {
    rmSync(temporary, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  buildSite(JSON.parse(readFileSync(0, "utf8")), resolve("site"));
}
