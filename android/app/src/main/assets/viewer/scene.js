// Draws a result with WebGL 2: the coloured, enlarged shape, its edges, the outline of
// the shape before the load, and the things standing on it.

import { pick, View } from "./view.js";

const SURFACE_VERTEX = `#version 300 es
in vec3 position; in vec3 normal; in vec3 shape; in float value;
uniform mat4 matrix; uniform float scale;
out vec3 v_normal; out vec3 v_place; out float v_value;
void main() {
  vec3 at = position + scale * shape;
  v_normal = normal; v_place = at; v_value = value;
  gl_Position = matrix * vec4(at, 1.0);
}`;
const SURFACE_PIXEL = `#version 300 es
precision highp float;
in vec3 v_normal; in vec3 v_place; in float v_value;
uniform sampler2D colors; uniform vec3 eye;
out vec4 color;
void main() {
  vec3 base = texture(colors, vec2((clamp(v_value, 0.0, 1.0) * 255.0 + 0.5) / 256.0, 0.5)).rgb;
  float facing = abs(dot(normalize(v_normal), normalize(eye - v_place)));
  color = vec4(base * (0.68 + 0.32 * facing) + 0.06 * pow(facing, 24.0), 1.0);
}`;
const LINE_VERTEX = `#version 300 es
in vec3 position; in vec3 shape;
uniform mat4 matrix; uniform float scale;
void main() { gl_Position = matrix * vec4(position + scale * shape, 1.0); }`;
const LINE_PIXEL = `#version 300 es
precision mediump float;
uniform vec4 tint; out vec4 color;
void main() { color = tint; }`;
const THING_VERTEX = `#version 300 es
in vec3 position; uniform mat4 matrix; uniform vec3 offset; out vec3 v_place;
void main() { v_place = position + offset; gl_Position = matrix * vec4(v_place, 1.0); }`;
const THING_PIXEL = `#version 300 es
precision highp float;
in vec3 v_place; uniform vec4 tint; uniform vec3 eye; out vec4 color;
void main() {
  vec3 n = normalize(cross(dFdx(v_place), dFdy(v_place)));
  float facing = abs(dot(n, normalize(eye - v_place)));
  color = vec4(tint.rgb * (0.6 + 0.4 * facing), tint.a);
}`;

export class Scene {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = new View();
    this.scale = 0; // how much of the movement is drawn, times `factor` of the animation
    this.factor = 1;
    this.look = { edge: [0, 0, 0, 1], before: [0.5, 0.5, 0.5, 1], thing: [0.6, 0.66, 0.85, 0.5] };
    this.onDraw = () => {};
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: true });
    if (!gl) throw new Error("webgl");
    this.gl = gl;
    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this.lost = true;
    });
    canvas.addEventListener("webglcontextrestored", () => {
      this.lost = false;
      this.#prepare();
      if (this.model) {
        this.setModel(this.model, false);
        this.setShape(this.shape, this.offsets);
        this.setField(this.field);
      }
    });
    this.#prepare();
  }

  #prepare() {
    this.surface = this.#program(SURFACE_VERTEX, SURFACE_PIXEL);
    this.line = this.#program(LINE_VERTEX, LINE_PIXEL);
    this.thing = this.#program(THING_VERTEX, THING_PIXEL);
    this.buffers = [];
    this.colors = this.gl.createTexture();
  }

  #program(vertex, pixel) {
    const gl = this.gl;
    const program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, pixel]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) {
        throw new Error(gl.getShaderInfoLog(shader));
      }
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    const uniform = {};
    const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) ?? 0;
    for (let i = 0; i < n; i++) {
      const { name } = gl.getActiveUniform(program, i);
      uniform[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniform };
  }

  /** A buffer of floats read by one attribute of a program. */
  #attribute(program, name, width, data = null) {
    const gl = this.gl;
    const buffer = gl.createBuffer();
    this.buffers.push(buffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const where = gl.getAttribLocation(program.program, name);
    gl.enableVertexAttribArray(where);
    gl.vertexAttribPointer(where, width, gl.FLOAT, false, 0, 0);
    return buffer;
  }

  #indices(data) {
    const gl = this.gl;
    const buffer = gl.createBuffer();
    this.buffers.push(buffer);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data, gl.STATIC_DRAW);
  }

  #array(fill) {
    const array = this.gl.createVertexArray();
    this.gl.bindVertexArray(array);
    fill();
    this.gl.bindVertexArray(null);
    return array;
  }

  setModel(model, look = true) {
    const gl = this.gl;
    for (const old of this.buffers) gl.deleteBuffer(old);
    this.buffers = [];
    this.model = model;
    this.surfaceArray = this.#array(() => {
      this.#attribute(this.surface, "position", 3, model.spread(model.points, 3));
      this.#attribute(this.surface, "normal", 3, model.normals);
      this.surfaceShape = this.#attribute(this.surface, "shape", 3);
      this.surfaceValue = this.#attribute(this.surface, "value", 1);
      this.#indices(model.triangles);
    });
    this.edgeArray = this.#array(() => {
      this.#attribute(this.line, "position", 3, model.points);
      this.edgeShape = this.#attribute(this.line, "shape", 3);
      this.#indices(model.edges);
    });
    this.thingArrays = model.things.map((t) =>
      this.#array(() => {
        this.#attribute(this.thing, "position", 3, t.points);
        this.#indices(t.triangles);
      }),
    );
    if (look) {
      const low = [Infinity, Infinity, Infinity];
      const high = [-Infinity, -Infinity, -Infinity];
      for (const points of [model.points, ...model.things.map((t) => t.points)]) {
        for (let i = 0; i < points.length; i++) {
          low[i % 3] = Math.min(low[i % 3], points[i]);
          high[i % 3] = Math.max(high[i % 3], points[i]);
        }
      }
      this.view.setBox(low, high);
      this.view.reset();
    }
  }

  /** shape: movement of every node (or null); offsets: of the things standing on it. */
  setShape(shape, offsets = []) {
    const gl = this.gl;
    this.shape = shape;
    this.offsets = offsets;
    const moved = shape ?? new Float32Array(this.model.points.length);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceShape);
    gl.bufferData(gl.ARRAY_BUFFER, this.model.spread(moved, 3), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.edgeShape);
    gl.bufferData(gl.ARRAY_BUFFER, moved, gl.STATIC_DRAW);
    this.draw();
  }

  /** field: {values, range, colors: 256 RGB steps} */
  setField(field) {
    const gl = this.gl;
    this.field = field;
    const [low, high] = field.range;
    const share = Float32Array.from(field.values, (v) => (high > low ? (v - low) / (high - low) : 0));
    gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceValue);
    gl.bufferData(gl.ARRAY_BUFFER, this.model.spread(share, 1), gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, this.colors);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, field.colors);
    for (const [what, how] of [
      [gl.TEXTURE_MIN_FILTER, gl.LINEAR],
      [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
    ]) {
      gl.texParameteri(gl.TEXTURE_2D, what, how);
    }
    this.draw();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    const density = Math.min(window.devicePixelRatio || 1, 2.5);
    this.canvas.width = Math.round(w * density);
    this.canvas.height = Math.round(h * density);
    this.view.width = w;
    this.view.height = h;
    this.draw();
  }

  /** Draw with the next picture of the screen. */
  draw() {
    this.waiting ??= requestAnimationFrame(() => {
      this.waiting = null;
      this.#render();
      this.onDraw();
    });
  }

  #render() {
    if (!this.model || !this.field || this.lost) return;
    const gl = this.gl;
    const { model, look } = this;
    const matrix = this.view.matrix();
    const eye = this.view.eye();
    const scale = this.scale * this.factor;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    // the surface a little behind its own edges
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.5, 2);
    let { program, uniform } = this.surface;
    gl.useProgram(program);
    gl.uniformMatrix4fv(uniform.matrix, false, matrix);
    gl.uniform3fv(uniform.eye, eye);
    gl.uniform1f(uniform.scale, scale);
    gl.bindTexture(gl.TEXTURE_2D, this.colors);
    gl.bindVertexArray(this.surfaceArray);
    gl.drawElements(gl.TRIANGLES, model.triangles.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    ({ program, uniform } = this.line);
    gl.useProgram(program);
    gl.uniformMatrix4fv(uniform.matrix, false, matrix);
    gl.bindVertexArray(this.edgeArray);
    for (const [tint, by] of this.scale ? [[look.edge, scale], [look.before, 0]] : [[look.edge, 0]]) {
      gl.uniform4fv(uniform.tint, tint);
      gl.uniform1f(uniform.scale, by);
      gl.drawElements(gl.LINES, model.edges.length, gl.UNSIGNED_INT, 0);
    }

    if (model.things.length) {
      ({ program, uniform } = this.thing);
      gl.useProgram(program);
      gl.uniformMatrix4fv(uniform.matrix, false, matrix);
      gl.uniform3fv(uniform.eye, eye);
      gl.uniform4fv(uniform.tint, look.thing);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      model.things.forEach((t, i) => {
        const by = this.offsets[i] ?? [0, 0, 0];
        gl.uniform3fv(uniform.offset, by.map((v) => v * scale));
        gl.bindVertexArray(this.thingArrays[i]);
        // only the front of each thing: first its depth, then its colour
        gl.colorMask(false, false, false, false);
        gl.drawElements(gl.TRIANGLES, t.triangles.length, gl.UNSIGNED_INT, 0);
        gl.colorMask(true, true, true, true);
        gl.depthFunc(gl.EQUAL);
        gl.drawElements(gl.TRIANGLES, t.triangles.length, gl.UNSIGNED_INT, 0);
        gl.depthFunc(gl.LESS);
      });
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  }

  /** Where the nodes are drawn now. */
  positions() {
    const at = Float32Array.from(this.model.points);
    const scale = this.scale * this.factor;
    if (this.shape && scale) for (let i = 0; i < at.length; i++) at[i] += scale * this.shape[i];
    return at;
  }

  /** Pixel of a node, or null. */
  nodeOnScreen(node) {
    const scale = this.scale * this.factor;
    return this.view.toScreen(
      [0, 1, 2].map((k) => {
        const i = 3 * node + k;
        return this.model.points[i] + (this.shape ? scale * this.shape[i] : 0);
      }),
    );
  }

  /** What is drawn at a pixel: {triangle, node} or null. */
  pick(x, y) {
    return pick(this.model, this.positions(), this.view.ray(x, y));
  }
}
