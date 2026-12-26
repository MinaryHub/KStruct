// node --test android/test/viewer.test.mjs        (Node 20 or later, no packages)
// The viewer without a screen: reading files, numbers, the camera and picking.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync, gzipSync } from "node:zlib";

import { FileProblem, general, open, parse } from "../app/src/main/assets/viewer/format.js";
import { LANGUAGES } from "../app/src/main/assets/viewer/texts.js";
import { pick, View } from "../app/src/main/assets/viewer/view.js";

const assets = new URL("../app/src/main/assets/", import.meta.url);
const bytes = (data) => data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
const example = (language) => bytes(readFileSync(new URL(`example-${language}.ksr`, assets)));
const problem = (kind) => (error) => error instanceof FileProblem && error.kind === kind;

test("the examples open, in both languages", async () => {
  for (const language of ["ko", "en"]) {
    const { header, model } = await open(example(language));
    assert.equal(header.language, language);
    assert.ok(header.disclaimer);
    assert.equal(model.parts.length, 5);
    assert.equal(model.things.length, 2);
    assert.equal(model.partOf(model.triangles.length / 3 - 1), model.parts[4].name);
    const field = header.results[0].states[0].fields[0];
    const values = model.array(field.values);
    const top = Math.max(...values);
    // the PC's text at the marked node is the value stored there
    const mark = field.marks[0];
    assert.equal(values[mark.node], top);
    assert.ok(mark.text.includes(general(top)), `${mark.text}: ${general(top)}`);
  }
});

test("files that are none of ours, newer or damaged are told apart", async () => {
  await assert.rejects(open(new ArrayBuffer(0)), problem("foreign"));
  await assert.rejects(open(bytes(Buffer.from("PK\x03\x04 a zip file"))), problem("foreign"));
  await assert.rejects(open(bytes(gzipSync("some other text"))), problem("foreign"));
  await assert.rejects(open(example("ko").slice(0, 5000)), problem("damaged"));
  const raw = gunzipSync(new Uint8Array(example("ko")));
  const changed = (change) => {
    const copy = Buffer.from(raw);
    change(copy);
    return bytes(copy);
  };
  assert.throws(() => parse(changed((d) => d.write("KSTRUCT2"))), problem("newer"));
  const version = raw.indexOf('"version": 1');
  assert.throws(() => parse(changed((d) => d.write("9", version + 11))), problem("newer"));
  assert.throws(() => parse(bytes(raw.subarray(0, raw.length / 2))), problem("damaged"));
  // a triangle that points outside the list of corners would crash the graphics driver
  const length = raw.readUInt32LE(8);
  const header = JSON.parse(raw.subarray(12, 12 + length).toString());
  const at = 12 + length + header.mesh.triangles.at;
  assert.throws(() => parse(changed((d) => d.writeUInt32LE(4e9, at))), problem("damaged"));
});

test("numbers read as on the PC (Python's .4g)", () => {
  const cases = {
    0: "0", 1.985: "1.985", 8.4017: "8.402", 1.53: "1.53", 235: "235", 1234.4: "1234", 9999.6: "1e+04",
    123456: "1.235e+05", 0.00012346: "0.0001235", 0.000012346: "1.235e-05", "-12.3456": "-12.35", 1e9: "1e+09",
  };
  for (const [value, text] of Object.entries(cases)) assert.equal(general(Number(value)), text);
  assert.equal(general(26.04, 2), "26");
});

/** A box from the origin to (4, 2, 1): 8 nodes, no doubled corners. */
const points = Float32Array.from([0, 1, 2, 3, 4, 5, 6, 7].flatMap((i) => [i & 1 ? 4 : 0, i & 2 ? 2 : 0, i & 4 ? 1 : 0]));
const box = {
  points,
  corners: Uint32Array.from([0, 1, 2, 3, 4, 5, 6, 7]),
  triangles: Uint32Array.from([
    0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5,
  ]),
};

function phone(inset = { top: 8, bottom: 60 }) {
  const view = new View();
  Object.assign(view, { width: 390, height: 360, inset });
  view.setBox([0, 0, 0], [4, 2, 1]);
  view.reset();
  return view;
}
const corner = (i) => [...points.subarray(3 * i, 3 * i + 3)];

test("everything fits between the tools and the colour bar, from any side", () => {
  for (const [yaw, pitch] of [[0.8, 0.6], [0, 0], [1.6, 0], [2, Math.PI / 2], [4, -1.2], [5, -Math.PI / 2]]) {
    const view = phone();
    Object.assign(view, { yaw, pitch });
    view.fit();
    const seen = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => view.toScreen(corner(i)));
    assert.ok(seen.every(([x, y]) => x > 0 && x < 390 && y > 8 && y < 300), `${yaw} ${pitch}`);
    const spread = (k) => Math.max(...seen.map((p) => p[k])) - Math.min(...seen.map((p) => p[k]));
    assert.ok(spread(0) > 0.7 * 390 || spread(1) > 0.7 * 292, "not needlessly far away");
  }
});

test("a finger picks what is drawn under it", () => {
  const view = phone();
  // the standard view stands at the front right above: nearest is the corner (4, 2, 1)
  const [x, y] = view.toScreen([4, 2, 1]);
  assert.equal(pick(box, points, view.ray(x, y + 1)).node, 7);
  assert.equal(pick(box, points, view.ray(2, 300)), null);
  // the top is hit from above, the bottom from below, at the same place on the screen
  for (const [pitch, z] of [[Math.PI / 2, 1], [-Math.PI / 2, 0]]) {
    view.pitch = pitch;
    view.fit();
    const at = view.toScreen([3.7, 1.9, z]);
    const { node } = pick(box, points, view.ray(...at));
    assert.deepEqual(corner(node), [4, 2, z]);
  }
});

test("turning, moving and zooming follow the fingers", () => {
  const view = phone();
  const before = view.toScreen([2, 1, 0.5]);
  view.shift(30, -20);
  const moved = view.toScreen([2, 1, 0.5]);
  assert.ok(Math.abs(moved[0] - before[0] - 30) < 0.5 && Math.abs(moved[1] - before[1] + 20) < 0.5);
  // the point between the fingers stays there
  const ray = view.ray(100, 120);
  const reach = view.distance;
  const place = [0, 1, 2].map((k) => ray.from[k] + reach * ray.along[k]);
  view.zoom(2, 100, 120);
  const [x, y] = view.toScreen(place);
  assert.ok(Math.hypot(x - 100, y - 120) < 0.5, `${x} ${y}`);
  assert.ok(Math.abs(view.distance - reach / 2) < 1e-9);
  view.turn(100, 1e6);
  assert.equal(view.pitch, Math.PI / 2); // not over the top
  view.zoom(1e9);
  assert.ok(view.distance > 0);
});

test("both languages have the same texts", () => {
  const { ko, en } = LANGUAGES;
  assert.deepEqual(Object.keys(en), Object.keys(ko));
  for (const key of Object.keys(ko)) {
    assert.equal(typeof en[key], typeof ko[key]);
    const holes = (text) => [...String(text).matchAll(/\{\w+\}/g)].map(String).sort();
    assert.deepEqual(holes(en[key]), holes(ko[key]), key);
    assert.ok(!/[가-힣]/.test(String(en[key])), key);
  }
  const page = readFileSync(new URL("viewer/index.html", assets), "utf8");
  const code = readFileSync(new URL("viewer/app.js", assets), "utf8");
  const used = [...page.matchAll(/data-(?:text|label)="(\w+)"/g), ...code.matchAll(/\bt\("(\w+)"/g)].map((m) => m[1]);
  for (const key of used) assert.ok(key in ko, key);
});
