// The camera: where it stands, what it sees, and which triangle lies under a finger.
// Z is up; the camera circles around `target`.

const FOV = Math.tan((15 * Math.PI) / 180); // half of 30 degrees, vertically
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const add = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];

export class View {
  constructor() {
    this.width = 1;
    this.height = 1;
    this.inset = { top: 0, bottom: 0 }; // pixels covered by the colour bar and the tools
    this.box = { low: [0, 0, 0], high: [1, 1, 1] };
    this.reset();
  }

  /** The standard view from the front right above, with everything in it. */
  reset() {
    this.yaw = Math.PI / 4;
    this.pitch = Math.atan(Math.SQRT1_2);
    this.fit();
  }

  /** Low and high corners of what has to be seen. */
  setBox(low, high) {
    this.box = { low, high };
    this.radius = Math.hypot(...add(high, low, -1)) / 2 || 1;
    this.centre = [0, 1, 2].map((k) => (low[k] + high[k]) / 2);
  }

  axes() {
    const { yaw, pitch } = this;
    const back = [
      Math.cos(pitch) * Math.cos(yaw),
      Math.cos(pitch) * Math.sin(yaw),
      Math.sin(pitch),
    ];
    const right = [-Math.sin(yaw), Math.cos(yaw), 0];
    return { back, right, up: cross(back, right) };
  }

  /** Stand as close as shows the whole box, from the direction looked at now. */
  fit() {
    this.setBox(this.box.low, this.box.high);
    const { back, right, up } = this.axes();
    const free = Math.max(0.2, 1 - (this.inset.top + this.inset.bottom) / this.height);
    const tall = FOV * free * 0.94;
    const wide = (FOV * 0.94 * this.width) / this.height;
    let distance = 0;
    for (let i = 0; i < 8; i++) {
      const corner = [0, 1, 2].map((k) => (i & (1 << k) ? this.box.high : this.box.low)[k]);
      const r = add(corner, this.centre, -1);
      distance = Math.max(
        distance,
        dot(r, back) + Math.abs(dot(r, right)) / wide,
        dot(r, back) + Math.abs(dot(r, up)) / tall,
      );
    }
    this.target = [...this.centre];
    this.distance = distance || 1;
  }

  turn(dx, dy) {
    this.yaw -= dx * 0.009;
    this.pitch = Math.min(Math.PI / 2, Math.max(-Math.PI / 2, this.pitch + dy * 0.009));
  }

  /** Move the picture by (dx, dy) pixels. */
  shift(dx, dy) {
    const size = (2 * FOV * this.distance) / this.height;
    const { right, up } = this.axes();
    this.target = add(add(this.target, right, -dx * size), up, dy * size);
  }

  /** factor > 1: closer. (x, y) is the pixel that stays where it is. */
  zoom(factor, x = this.width / 2, y = this.height / 2) {
    const before = this.distance;
    this.distance = Math.min(20 * this.radius, Math.max(0.05 * this.radius, before / factor));
    const kept = 1 - this.distance / before;
    const [px, py] = this.#plane(x, y, before);
    const { right, up } = this.axes();
    this.target = add(add(this.target, right, px * kept), up, py * kept);
  }

  /** The point of the plane through the target seen at a pixel, along right and up. */
  #plane(x, y, distance) {
    const nx = (2 * x) / this.width - 1;
    const ny = 1 - (2 * y) / this.height - this.#raise();
    return [(nx * FOV * distance * this.width) / this.height, ny * FOV * distance];
  }

  /** How far the middle of the free area lies above the middle of the canvas (-1..1). */
  #raise() {
    return (this.inset.bottom - this.inset.top) / this.height;
  }

  eye() {
    return add(this.target, this.axes().back, this.distance);
  }

  /** World -> clip space, column by column. */
  matrix() {
    const { back, right, up } = this.axes();
    const eye = this.eye();
    const away = Math.hypot(...add(eye, this.centre, -1));
    const near = Math.max(away - 1.5 * this.radius, 0.005 * this.radius);
    const far = away + 1.5 * this.radius;
    const sx = this.height / this.width / FOV;
    const sy = 1 / FOV;
    const a = -(far + near) / (far - near);
    const b = (-2 * far * near) / (far - near);
    const raise = this.#raise();
    const out = new Float32Array(16);
    for (let k = 0; k < 4; k++) {
      const x = k < 3 ? right[k] : -dot(right, eye);
      const y = k < 3 ? up[k] : -dot(up, eye);
      const z = k < 3 ? back[k] : -dot(back, eye);
      out[4 * k] = sx * x;
      out[4 * k + 1] = sy * y - raise * z;
      out[4 * k + 2] = a * z + (k === 3 ? b : 0);
      out[4 * k + 3] = -z;
    }
    return out;
  }

  /** Pixel of a point, or null when it is behind the camera. */
  toScreen(point) {
    const m = this.matrix();
    const at = (row) => m[row] * point[0] + m[4 + row] * point[1] + m[8 + row] * point[2] + m[12 + row];
    const w = at(3);
    if (w <= 0) return null;
    return [((at(0) / w + 1) / 2) * this.width, ((1 - at(1) / w) / 2) * this.height];
  }

  /** The line of sight through a pixel. */
  ray(x, y) {
    const { back, right, up } = this.axes();
    const [px, py] = this.#plane(x, y, 1);
    return { from: this.eye(), along: add(add(add([0, 0, 0], back, -1), right, px), up, py) };
  }
}

/** The front-most triangle on a line of sight: {triangle, node} (the node of the triangle
 *  nearest to the point hit), or null. `at`: the drawn position of every node. */
export function pick(model, at, { from, along }) {
  const { triangles: t, corners } = model;
  let best = Infinity;
  let found = null;
  for (let i = 0; i < t.length; i += 3) {
    const a = corners[t[i]] * 3, b = corners[t[i + 1]] * 3, c = corners[t[i + 2]] * 3;
    const ux = at[b] - at[a], uy = at[b + 1] - at[a + 1], uz = at[b + 2] - at[a + 2];
    const vx = at[c] - at[a], vy = at[c + 1] - at[a + 1], vz = at[c + 2] - at[a + 2];
    const px = along[1] * vz - along[2] * vy;
    const py = along[2] * vx - along[0] * vz;
    const pz = along[0] * vy - along[1] * vx;
    const det = ux * px + uy * py + uz * pz;
    if (det === 0) continue;
    const sx = from[0] - at[a], sy = from[1] - at[a + 1], sz = from[2] - at[a + 2];
    const u = (sx * px + sy * py + sz * pz) / det;
    if (u < 0 || u > 1) continue;
    const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux;
    const v = (along[0] * qx + along[1] * qy + along[2] * qz) / det;
    if (v < 0 || u + v > 1) continue;
    const far = (vx * qx + vy * qy + vz * qz) / det;
    if (far <= 0 || far >= best) continue;
    best = far;
    found = { triangle: i / 3, abc: [a, b, c] };
  }
  if (!found) return null;
  const hit = add(from, along, best);
  const away = (n) => Math.hypot(at[n] - hit[0], at[n + 1] - hit[1], at[n + 2] - hit[2]);
  const near = found.abc.reduce((p, q) => (away(q) < away(p) ? q : p));
  return { triangle: found.triangle, node: near / 3 };
}
