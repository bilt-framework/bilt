// Generate a PEP 503 package index from GitHub release assets.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { wheelNames } from "./release-assets.mjs";

const escapeHtml = (value) =>
  value.replaceAll("&", "&amp;").replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;").replaceAll(">", "&gt;");

const page = (title, links) =>
  `<!doctype html>\n<html><head><meta charset="utf-8"><title>${title}</title></head>\n<body>\n${links.join("\n")}\n</body></html>\n`;

export function generateIndex(pages, output, repository) {
  const wheels = new Map();
  for (const release of pages.flat()) {
    if (release.draft) continue;
    const releaseWheels = new Map();
    for (const asset of release.assets) {
      if (asset.state !== "uploaded" || !/^bilt-[A-Za-z0-9_.+-]+\.whl$/.test(asset.name)) continue;
      // Wheel filenames carry the version used by Python package resolvers.
      // Follow the release workflow's tag convention (an optional v prefix).
      const version = release.tag_name?.replace(/^v/, "");
      if (!version || asset.name.split("-")[1] !== version) {
        throw new Error(`Wheel version does not match release tag: ${asset.name}`);
      }
      const url = new URL(asset.browser_download_url);
      const expectedPath = `/${repository}/releases/download/${release.tag_name}/${asset.name}`;
      if (url.origin !== "https://github.com" ||
          decodeURIComponent(url.pathname) !== expectedPath ||
          url.username || url.password || url.search || url.hash) {
        throw new Error(`Unexpected asset URL for ${asset.name}`);
      }
      if (!/^sha256:[a-f0-9]{64}$/.test(asset.digest ?? "")) {
        throw new Error(`Missing SHA256 digest for ${asset.name}`);
      }
      const href = `${url.href}#sha256=${asset.digest.slice(7)}`;
      if (releaseWheels.has(asset.name) && releaseWheels.get(asset.name) !== href) {
        throw new Error(`Duplicate wheel filename: ${asset.name}`);
      }
      releaseWheels.set(asset.name, href);
    }
    if (!releaseWheels.size || !wheelNames(release.tag_name).every(name => releaseWheels.has(name))) continue;
    for (const [name, href] of releaseWheels) {
      if (wheels.has(name) && wheels.get(name) !== href) throw new Error(`Duplicate wheel filename: ${name}`);
      wheels.set(name, href);
    }
  }
  const links = [...wheels.entries()].sort(([a], [b]) => a.localeCompare(b))
    .map(([name, href]) => `<a href="${escapeHtml(href)}">${escapeHtml(name)}</a><br>`);
  mkdirSync(join(output, "bilt"), { recursive: true });
  writeFileSync(join(output, "index.html"), page("Package index", ['<a href="bilt/">bilt</a>']));
  writeFileSync(join(output, "bilt", "index.html"), page("Links for bilt", links));
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  generateIndex(JSON.parse(readFileSync(0, "utf8")), process.argv[2], process.env.GITHUB_REPOSITORY);
}
