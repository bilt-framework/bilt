// Publish immutable release wheels, or verify their presence in the public index.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const platforms = ["manylinux_2_28_x86_64", "macosx_10_12_x86_64", "macosx_11_0_arm64", "win_amd64"];
const indexUrl = "https://bilt-framework.github.io/bilt/packages/bilt/";

export function wheelNames(tag) {
  if (!/^v?\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$/.test(tag)) throw new Error("Unsupported release tag: " + tag);
  const version = tag.replace(/^v/, "");
  return platforms.map(platform => "bilt-" + version + "-cp315-abi3-" + platform + ".whl");
}

export function planUploads(tag, local, remote) {
  const expected = wheelNames(tag);
  if (local.length !== expected.length || !expected.every(name => local.some(asset => asset.name === name))) {
    throw new Error("Expected exactly the four release wheels for " + tag);
  }
  const uploads = [];
  for (const asset of local) {
    const existing = remote.find(item => item.name === asset.name);
    if (!existing) {
      uploads.push(asset.name);
    } else if (existing.state !== "uploaded" || !/^sha256:[a-f0-9]{64}$/.test(existing.digest ?? "") ||
      existing.digest !== asset.digest) {
      throw new Error("Refusing to replace existing release asset: " + asset.name);
    }
  }
  return uploads;
}

function gh(args) {
  return execFileSync("gh", args, { encoding: "utf8" });
}

function releases() {
  const repo = process.env.GITHUB_REPOSITORY;
  return JSON.parse(gh(["api", "--paginate", "--slurp", "repos/" + repo + "/releases?per_page=100"])).flat();
}

function findRelease(tag) {
  return releases().find(release => release.tag_name === tag);
}

function releaseAssets(release) {
  const repo = process.env.GITHUB_REPOSITORY;
  return JSON.parse(gh(["api", "--paginate", "--slurp", "repos/" + repo + "/releases/" + release.id + "/assets?per_page=100"])).flat();
}

export function isPrerelease(tag) {
  wheelNames(tag); // validate the tag before any release mutation
  return /(?:a|b|rc)\d+$/.test(tag);
}

export function newestCompleteStable(pages) {
  const candidates = pages.flat().filter(release =>
    !release.draft && !release.prerelease && /^v?\d+\.\d+\.\d+$/.test(release.tag_name) &&
    wheelNames(release.tag_name).every(name => release.assets.some(asset =>
      asset.name === name && asset.state === "uploaded" && /^sha256:[a-f0-9]{64}$/.test(asset.digest ?? "")
    ))
  );
  const parts = tag => tag.replace(/^v/, "").split(".").map(Number);
  return candidates.sort((a, b) => {
    const x = parts(a.tag_name), y = parts(b.tag_name);
    return y[0] - x[0] || y[1] - x[1] || y[2] - x[2];
  })[0]?.tag_name;
}

function publish(tag, directory) {
  const local = readdirSync(directory).filter(name => name.endsWith(".whl")).map(name => ({
    name, digest: "sha256:" + createHash("sha256").update(readFileSync(join(directory, name))).digest("hex"),
  }));
  const prerelease = isPrerelease(tag);
  // Validate the complete local wheel set before creating even a draft.
  planUploads(tag, local, []);
  let release = findRelease(tag);
  if (!release) {
    gh(["release", "create", tag, "--verify-tag", "--draft", "--generate-notes",
      ...(prerelease ? ["--prerelease"] : [])]);
    release = findRelease(tag);
    if (!release?.draft) throw new Error("Expected a newly created draft: " + tag);
  }
  if (!release.draft && release.prerelease !== prerelease) {
    throw new Error("Published release type does not match tag: " + tag);
  }
  // Validate every existing wheel before uploading anything.
  const uploads = planUploads(tag, local, releaseAssets(release));
  if (uploads.length) {
    // No --clobber: a concurrent upload must fail rather than overwrite.
    execFileSync("gh", ["release", "upload", tag, ...uploads.map(name => join(directory, name))], { stdio: "inherit" });
  } else {
    console.log("All four release wheels already exist with identical digests.");
  }
  if (planUploads(tag, local, releaseAssets(release)).length) throw new Error("Release is missing uploaded wheels");
  if (release.draft) {
    // Draft assets are not publicly downloadable; publish only once the entire
    // tested set is present. Defer the latest badge until public verification.
    gh(["release", "edit", tag, "--draft=false", "--prerelease=" + prerelease, "--latest=false"]);
  }
}

function markLatest(tag) {
  if (isPrerelease(tag)) return;
  const all = releases();
  if (newestCompleteStable(all) !== tag) {
    console.log("Not promoting a release older than the newest complete stable release.");
    return;
  }
  gh(["release", "edit", tag, "--latest"]);
}

export function expectedLinks(tag, assets, repository) {
  return wheelNames(tag).map(name => {
    const asset = assets.find(item => item.name === name);
    if (!asset || asset.state !== "uploaded" || !/^sha256:[a-f0-9]{64}$/.test(asset.digest ?? "")) {
      throw new Error("Missing uploaded release wheel or digest: " + name);
    }
    const url = new URL(asset.browser_download_url);
    if (url.origin !== "https://github.com" ||
      decodeURIComponent(url.pathname) !== "/" + repository + "/releases/download/" + tag + "/" + name ||
      url.search || url.hash || url.username || url.password) throw new Error("Unexpected wheel URL: " + name);
    return url.href + "#sha256=" + asset.digest.slice(7);
  });
}

export function checkIndex(html, links) {
  for (const link of links) {
    if (!html.includes('href="' + link + '"')) throw new Error("Public package index missing " + link);
  }
}

async function verify(tag) {
  const release = findRelease(tag);
  if (!release || release.draft) throw new Error("Expected a published release: " + tag);
  const links = expectedLinks(tag, releaseAssets(release), process.env.GITHUB_REPOSITORY);
  // Pages/CDN propagation can lag behind a successful deployment.
  for (let attempt = 1; attempt <= 20; attempt++) {
    try {
      const response = await fetch(indexUrl + "?release=" + encodeURIComponent(tag) + "&attempt=" + attempt, {
        cache: "no-store", signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      checkIndex(await response.text(), links);
      console.log("All four release links and SHA256 digests verified.");
      return;
    } catch (error) {
      if (attempt === 20) throw error;
      console.log("Index not ready: " + error.message);
      await new Promise(resolve => setTimeout(resolve, 30000));
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , command, tag, directory] = process.argv;
  if (command === "publish") publish(tag, directory);
  else if (command === "verify") await verify(tag);
  else if (command === "latest") markLatest(tag);
  else throw new Error("Expected publish, verify or latest");
}
