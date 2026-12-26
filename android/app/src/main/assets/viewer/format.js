// Reader of the result file written by src/kstruct/report/phone.py (layout described there).

export const MAGIC = "KSTRUCT1";
export const VERSION = 1;

/** kind: "foreign" (not a result file), "newer" (needs a newer app), "damaged". */
export class FileProblem extends Error {
  constructor(kind) {
    super(kind);
    this.kind = kind;
  }
}

const TYPES = { f4: Float32Array, u4: Uint32Array, u1: Uint8Array };

async function gunzip(buffer) {
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

/** The bytes of a .ksr file -> {header, model} ready to draw. */
export async function open(buffer) {
  const head = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  if (head[0] !== 0x1f || head[1] !== 0x8b) throw new FileProblem("foreign");
  let raw;
  try {
    raw = await gunzip(buffer);
  } catch {
    throw new FileProblem("damaged");
  }
  return parse(raw);
}

export function parse(raw) {
  const bytes = new Uint8Array(raw);
  const magic = String.fromCharCode(...bytes.subarray(0, MAGIC.length));
  if (magic.slice(0, 7) !== MAGIC.slice(0, 7)) throw new FileProblem("foreign");
  if (magic !== MAGIC) throw new FileProblem("newer");
  try {
    const length = new DataView(raw).getUint32(MAGIC.length, true);
    const start = MAGIC.length + 4 + length;
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(MAGIC.length + 4, start)));
    if (header.version > VERSION) throw new FileProblem("newer");
    const array = (ref) => new TYPES[ref.type](raw, start + ref.at, ref.n);
    return { header, model: new Model(header, array) };
  } catch (problem) {
    if (problem instanceof FileProblem) throw problem;
    throw new FileProblem("damaged");
  }
}

function below(indices, limit) {
  for (const i of indices) if (i >= limit) throw new FileProblem("damaged");
  return indices;
}

/** The surface and its arrays. A *corner* is a node on one face of a part: the arrays of
 *  the drawing are per corner, those of the file per node. */
export class Model {
  constructor(header, array) {
    const mesh = header.mesh;
    this.array = array;
    this.points = array(mesh.points);
    this.nodes = this.points.length / 3;
    this.corners = below(array(mesh.corners), this.nodes);
    this.triangles = below(array(mesh.triangles), this.corners.length);
    this.edges = below(array(mesh.edges), this.nodes);
    this.parts = mesh.parts;
    this.things = mesh.things.map((t) => {
      const points = array(t.points);
      return { name: t.name, points, triangles: below(array(t.triangles), points.length / 3) };
    });
    this.normals = this.#normals();
    for (const result of header.results) {
      for (const state of result.states) {
        for (const field of state.fields) {
          if (field.values.n !== this.nodes || !header.colors[field.colors]) {
            throw new FileProblem("damaged");
          }
        }
        if (state.shape && state.shape.n !== 3 * this.nodes) throw new FileProblem("damaged");
      }
    }
  }

  /** Per-node values (1 or 3 numbers each) spread to the corners. */
  spread(values, width) {
    const out = new Float32Array(this.corners.length * width);
    for (let c = 0; c < this.corners.length; c++) {
      for (let k = 0; k < width; k++) out[c * width + k] = values[this.corners[c] * width + k];
    }
    return out;
  }

  #normals() {
    const out = new Float32Array(this.corners.length * 3);
    const { points: p, corners, triangles: t } = this;
    for (let i = 0; i < t.length; i += 3) {
      const a = corners[t[i]] * 3;
      const b = corners[t[i + 1]] * 3;
      const c = corners[t[i + 2]] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (let k = 0; k < 3; k++) {
        const at = t[i + k] * 3;
        out[at] += nx;
        out[at + 1] += ny;
        out[at + 2] += nz;
      }
    }
    for (let i = 0; i < out.length; i += 3) {
      const n = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
      out[i] /= n;
      out[i + 1] /= n;
      out[i + 2] /= n;
    }
    return out;
  }

  /** Name of the part a triangle belongs to. */
  partOf(triangle) {
    return this.parts.find((p) => triangle >= p.first && triangle < p.first + p.count)?.name ?? "";
  }
}

/** A number as the PC writes it: Python's format(value, ".4g"). */
export function general(value, digits = 4) {
  if (!Number.isFinite(value)) return String(value);
  if (value === 0) return "0";
  const [mantissa, exponent] = value.toExponential(digits - 1).split("e");
  const e = Number(exponent);
  if (e < -4 || e >= digits) {
    const short = mantissa.includes(".") ? mantissa.replace(/\.?0+$/, "") : mantissa;
    return `${short}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
  }
  const fixed = value.toFixed(Math.max(0, digits - 1 - e));
  return fixed.includes(".") ? fixed.replace(/\.?0+$/, "") : fixed;
}
