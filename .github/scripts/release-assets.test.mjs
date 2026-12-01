import { test } from "node:test";
import assert from "node:assert/strict";
import { checkIndex, expectedLinks, planUploads, wheelNames } from "./release-assets.mjs";

const tag = "0.5.0rc1";
const repo = "bilt-framework/bilt";
const wheels = wheelNames(tag).map(name => ({
  name, state: "uploaded", digest: "sha256:" + "a".repeat(64),
  browser_download_url: "https://github.com/" + repo + "/releases/download/" + tag + "/" + name,
}));

test("publish only missing wheels; retry identical assets without replacing them", () => {
  assert.deepEqual(planUploads(tag, wheels, []), wheelNames(tag));
  assert.deepEqual(planUploads(tag, wheels, wheels.slice(0, 2)), wheelNames(tag).slice(2));
  assert.deepEqual(planUploads(tag, wheels, wheels), []);
});

test("reject different or unfinished existing assets and incorrect local versions or platforms", () => {
  for (const changes of [{ digest: "sha256:" + "b".repeat(64) }, { digest: null }, { state: "new" }]) {
    assert.throws(() => planUploads(tag, wheels, [{ ...wheels[0], ...changes }]), /Refusing to replace/);
  }
  assert.throws(() => planUploads(tag, wheels.slice(1), []), /four release wheels/);
  assert.throws(() => planUploads(tag, [{ ...wheels[0], name: wheels[0].name.replace(tag, "0.5.0") }, ...wheels.slice(1)], []), /four release wheels/);
  assert.deepEqual(wheelNames("v" + tag), wheelNames(tag));
});

test("verify all four public index links and their release digests", () => {
  const links = expectedLinks(tag, wheels, repo);
  const html = links.map(link => '<a href="' + link + '">wheel</a>').join("\n");
  assert.doesNotThrow(() => checkIndex(html, links));
  assert.throws(() => checkIndex(html.replace(links[0], "https://example.org"), links), /missing/);
  assert.throws(() => expectedLinks(tag, wheels.slice(1), repo), /Missing uploaded/);
  assert.throws(() => expectedLinks(tag, [{ ...wheels[0], browser_download_url: "https://example.org/wheel" }, ...wheels.slice(1)], repo), /Unexpected wheel URL/);
});
