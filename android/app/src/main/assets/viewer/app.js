// The two pages of the app: the start page and a result.
//
// Around it is either the Android app (MainActivity.java), which passes `KStructApp`
// and serves the opened files under /results/, or a plain browser (used for testing),
// where a file is picked with the browser's own dialog.

import { FileProblem, general, open } from "./format.js";
import { Scene } from "./scene.js";
import { language, t } from "./texts.js";

const app = globalThis.KStructApp;
const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)");

for (const el of document.querySelectorAll("[data-text]")) el.textContent = t(el.dataset.text);
for (const el of document.querySelectorAll("[data-label]")) {
  el.setAttribute("aria-label", t(el.dataset.label));
  if (el.tagName === "BUTTON") el.title = t(el.dataset.label);
}
document.documentElement.lang = language;
document.title = t("appName");

/** Keeps a number and its unit on one line. */
const joined = (text) => text.replace(/(\d) (?=(?:[a-zA-Z]{1,3}|°[CF])(?![a-zA-Z]))/g, "$1\u00a0");

function make(tag, text = "", props = {}) {
  const el = Object.assign(document.createElement(tag), props);
  if (text) el.textContent = joined(text);
  return el;
}

/** The simple HTML of the PC's texts (<b>, <br>, a few entities) as nodes. Never as HTML:
 *  a file may come from anybody. */
function rich(text) {
  const out = make("p");
  let into = out;
  const plain = { nbsp: " ", amp: "&", lt: "<", gt: ">", quot: '"', "#x27": "'", "#39": "'" };
  for (const piece of text.split(/(<\/?b>|<br>)/)) {
    if (piece === "<b>") into = out.appendChild(make("b"));
    else if (piece === "</b>") into = out;
    else if (piece === "<br>") into.append(make("br"));
    else into.append(joined(piece.replace(/&(#?\w+);/g, (all, name) => plain[name] ?? all)));
  }
  return out;
}

// --- the start page -----------------------------------------------------------------

$("how").append(...t("how").map((step) => make("li", step)));
if (app) $("version").textContent = `KStruct ${app.version()}`;

function say(problem) {
  $("problem").textContent = problem ? t(problem) : "";
  $("problem").hidden = !problem;
}

function showRecent() {
  const list = app ? JSON.parse(app.recent()) : [];
  $("recentBox").hidden = !list.length;
  $("recent").replaceChildren(
    ...list.map(({ id, name, time }) => {
      const row = make("li");
      const item = make("button", name.replace(/\.ksr$/i, ""), { className: "item" });
      item.append(make("small", new Date(time).toLocaleString(language)));
      item.onclick = () => openId(id);
      const forget = make("button", "×", { className: "icon", title: t("forget") });
      forget.setAttribute("aria-label", `${t("forget")}: ${name}`);
      forget.onclick = () => {
        app.forget(id);
        showRecent();
      };
      row.append(item, forget);
      return row;
    }),
  );
}

function goStart() {
  stopMoving();
  shown = null;
  app?.showing("");
  $("result").hidden = true;
  $("start").hidden = false;
  document.title = t("appName");
  showRecent();
}

/** get: fetches the bytes; id: of the file kept by the Android app. */
async function openFrom(get, id = "") {
  if (busy) return;
  busy = true;
  say(null);
  $("open").textContent = t("loading");
  try {
    showResult(await open(await get()));
    app?.showing(id);
  } catch (error) {
    console.error("KStruct: not opened:", error.kind ?? error);
    if (id) app.forget(id);
    fail(error instanceof FileProblem ? error.kind : "unreadable");
  } finally {
    busy = false;
    $("open").textContent = t("openFile");
  }
}

const bytes = (url) => async () => {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`${url}: ${answer.status}`);
  return answer.arrayBuffer();
};
const openId = (id) => openFrom(bytes(`/results/${id}`), id);

function fail(problem) {
  goStart();
  say(problem);
  scrollTo(0, 0);
}

$("example").onclick = () => openFrom(bytes(`../example-${language}.ksr`));
$("open").onclick = () => {
  if (app) return app.pick();
  const input = make("input", "", { type: "file" });
  input.onchange = () => input.files[0] && openFrom(() => input.files[0].arrayBuffer());
  input.click();
};

/** Called by the Android app. */
globalThis.kstruct = {
  open: openId,
  fail,
  back: () => {
    if (!shown) return false;
    if ($("result").classList.contains("large")) $("size").click();
    else goStart();
    console.info("KStruct: back");
    return true;
  },
};

// --- a result -----------------------------------------------------------------------

let scene = null; // null: no WebGL
let shown = null; // {header, model, result, state, field, tapped}
let shape = "auto"; // "none", "true" or "auto"
let moving = null; // start of the animation, ms
let busy = false;

function showResult({ header, model }) {
  $("start").hidden = true;
  $("result").hidden = false;
  shown = { header, model };
  document.title = header.title;
  $("title").textContent = header.title;
  $("about").textContent = [header.kind, header.date].filter(Boolean).join(" · ");
  $("made").textContent = t("made", { app: `KStruct ${header.app}`, date: header.date });
  $("disclaimer").textContent = header.disclaimer;
  fill($("case"), header.results.map((r) => r.label));
  $("caseBox").hidden = header.results.length < 2;
  if (scene === null) {
    try {
      scene = new Scene($("model"));
      scene.onDraw = placeMarks;
      connect($("model"));
    } catch (error) {
      console.error("KStruct: no 3D view:", error);
      scene = undefined;
      for (const id of ["model", "bar", "tools", "hint", "marks"]) $(id).hidden = true;
      $("noWebgl").hidden = false;
    }
  }
  shape = "auto";
  if (scene) {
    paint();
    scene.resize();
    scene.setModel(model);
  }
  $("sheet").scrollTop = 0;
  $("case").selectedIndex = header.current;
  showCase(header.current);
  if (scene) {
    scene.view.inset = { top: 8, bottom: $("bar").offsetHeight + 16 }; // now it has its texts
    scene.view.reset();
    if (shown.result.relative && !still.matches) $("play").click(); // a mode is a movement
  }
  console.info(`KStruct: shown, ${model.triangles.length / 3} triangles`);
}

function fill(select, labels) {
  select.replaceChildren(...labels.map((label, i) => make("option", label, { value: i })));
}

function showCase(index) {
  const r = shown.header.results[index];
  const before = shown.field?.key;
  shown.result = r;
  $("verdict").dataset.verdict = r.verdict;
  $("headline").textContent = joined(r.headline);
  $("explanation").textContent = joined(r.explanation);
  drawGauge(r.gauge);
  const list = (id, items, one) => {
    $(id).replaceChildren(...items.map(one));
    $(`${id}Box`).hidden = !items.length;
  };
  list("advice", r.advice, (text) => make("li", text));
  list("details", r.details, rich);
  list("notes", r.notes, (text) => make("li", text));
  list("conditions", r.conditions, ({ title, items }) => {
    const block = make("div");
    const rows = make("ul");
    rows.append(...items.map((text) => make("li", text)));
    block.append(make("h3", title), rows);
    return block;
  });
  $("stateTitle").textContent = r.stateTitle;
  fill($("state"), r.states.map((s) => s.label));
  $("stateBox").hidden = r.states.length < 2;
  $("state").selectedIndex = r.state;
  shown.result = r;
  showState(r.state, before);
}

function showState(index, key = shown.field?.key) {
  const state = shown.result.states[index];
  shown.state = state;
  shown.tapped = null;
  const keys = state.fields.map((f) => f.key);
  // what is easiest to read comes first: green holds, red does not
  const first = keys.includes(key) ? key : keys.includes("fos") ? "fos" : keys[0];
  const order = (k) => (["fos", "vm", "disp", "temp"].indexOf(k) + 5) % 5;
  $("fields").replaceChildren(
    ...[...state.fields]
      .sort((a, b) => order(a.key) - order(b.key))
      .map((f) => {
        const chip = make("button", f.label);
        chip.dataset.key = f.key;
        chip.onclick = () => showField(f.key);
        return chip;
      }),
  );
  $("fields").hidden = keys.length < 2;
  if (scene) {
    scene.setShape(state.shape ? shown.model.array(state.shape) : null, state.things);
  }
  showShapes();
  showField(first);
}

function showField(key) {
  const f = shown.state.fields.find((x) => x.key === key);
  shown.field = f;
  for (const chip of $("fields").children) {
    chip.setAttribute("aria-pressed", chip.dataset.key === key);
  }
  if (!scene) return;
  const colors = shown.model.array(shown.header.colors[f.colors]);
  shown.values = shown.model.array(f.values);
  scene.setField({ values: shown.values, range: f.range, colors });
  $("barTitle").textContent = f.title;
  const steps = [];
  for (let i = 0; i <= 16; i++) {
    const at = 3 * Math.min(255, Math.round((i / 16) * 255));
    steps.push(`rgb(${colors[at]} ${colors[at + 1]} ${colors[at + 2]})`);
  }
  $("barColors").style.background = `linear-gradient(90deg, ${steps.join(", ")})`;
  $("barTicks").replaceChildren(...f.ticks.map((text) => make("span", text)));
  $("bar").setAttribute("aria-label", `${f.title}: ${f.ticks[0]} – ${f.ticks.at(-1)}`);
  makeMarks();
}

// --- marks on the model: the ends of the field, and the value tapped ---

function makeMarks() {
  const { field, tapped, values } = shown;
  const list = field.marks.map((m) => ({ node: m.node, text: m.text }));
  $("said").textContent = "";
  if (tapped !== null) {
    const v = values[tapped.node];
    let value = `${general(v)} ${field.unit}`.trim();
    if (field.cap !== null && v >= field.cap * (1 - 1e-6)) value = t("orMore", { value });
    const part = shown.model.parts.length > 1 ? `${shown.model.partOf(tapped.triangle)} · ` : "";
    list.push({ node: tapped.node, text: part + value, tapped: true });
    $("said").textContent = `${field.label}: ${part}${value}`;
  }
  $("marks").replaceChildren(
    ...list.map((m) => {
      const el = make("div", "", { className: m.tapped ? "mark tapped" : "mark" });
      el.append(make("span", m.text));
      el.dataset.node = m.node;
      return el;
    }),
  );
  scene.draw();
}

const meets = (a, b) =>
  a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];

/** Put the marks on their nodes. A label stands above its point, or below it where
 *  another label or point is in the way. */
function placeMarks() {
  const { width, height } = scene.view;
  const marks = [...$("marks").children].map((el) => {
    const at = shown && scene.nodeOnScreen(Number(el.dataset.node));
    const inside = at && at[0] > 0 && at[0] < width && at[1] > 0 && at[1] < height;
    el.style.visibility = inside ? "visible" : "hidden";
    return inside && { el, at };
  });
  const taken = [];
  for (const mark of marks) {
    if (!mark) continue;
    const { el, at } = mark;
    const label = el.firstChild;
    const wide = label.offsetWidth;
    const tall = label.offsetHeight;
    const left = Math.min(Math.max(at[0] - wide / 2, 4), width - wide - 4);
    const others = marks
      .filter((m) => m && m !== mark)
      .map((m) => [m.at[0] - 9, m.at[1] - 9, 18, 18])
      .concat(taken);
    const above = [left, at[1] - 10 - tall, wide, tall];
    const below = [left, at[1] + 10, wide, tall];
    const crowd = (box) => others.filter((other) => meets(box, other)).length;
    const low = above[1] < 4 || crowd(below) < crowd(above);
    el.style.transform = `translate(${at[0]}px, ${at[1]}px)`;
    label.style.setProperty("--slide", `${left - at[0]}px`);
    el.classList.toggle("low", low);
    taken.push(low ? below : above);
  }
}

// --- how much of the deformation is drawn ---

function showShapes() {
  const { state, result } = shown;
  $("shapeBox").hidden = !state.shape || !scene;
  $("play").hidden = !state.shape || !scene;
  if (!state.shape) stopMoving();
  const kinds = result.relative
    ? [["none", "shapeNone"], ["auto", "shapeOn"]]
    : [["none", "shapeNone"], ["true", "shapeTrue"], ["auto", "shapeAuto"]];
  if (result.relative && shape === "true") shape = "auto";
  $("shapes").replaceChildren(
    ...kinds.map(([kind, text]) => {
      const chip = make("button", t(text));
      chip.setAttribute("aria-pressed", kind === shape);
      chip.onclick = () => {
        shape = kind;
        if (kind === "none") stopMoving();
        showShapes();
      };
      return chip;
    }),
  );
  const scale = !state.shape || shape === "none" ? 0 : shape === "true" ? 1 : state.scale;
  const times = scale >= 10 ? Math.round(scale).toLocaleString(language) : general(scale, 2);
  $("shapeNote").textContent =
    !scale || result.relative ? "" : t(shape === "true" ? "shapeTrueNote" : "shapeNote", { n: times });
  if (scene) {
    scene.scale = scale;
    scene.draw();
  }
}

function stopMoving() {
  moving = null;
  if (scene) scene.factor = 1;
  $("play").setAttribute("aria-pressed", false);
  $("play").title = t("play");
  $("play").setAttribute("aria-label", t("play"));
}

function move(now) {
  if (moving === null || !shown) return;
  const phase = ((now - moving) / 1000) * 3; // one swing in about two seconds
  scene.factor = shown.result.relative ? Math.sin(phase) : (1 - Math.cos(phase)) / 2;
  scene.draw();
  requestAnimationFrame(move);
}

$("play").onclick = () => {
  if (moving !== null) {
    stopMoving();
    scene.draw();
    return;
  }
  if (shape === "none") {
    shape = "auto";
    showShapes();
  }
  moving = performance.now();
  $("play").setAttribute("aria-pressed", true);
  $("play").title = t("stop");
  $("play").setAttribute("aria-label", t("stop"));
  requestAnimationFrame(move);
};
stopMoving();

// --- the safety factor on its scale (as ui/widgets.SafetyGauge on the PC) ---

function drawGauge(gauge) {
  $("gauge").hidden = !gauge;
  if (!gauge) return;
  const { value, target, text } = gauge;
  const span = 2 * Math.max(target, 1);
  const at = (v) => 100 * Math.min(Math.max(v / span, 0), 1);
  const row = (name, ...inside) => {
    const el = make("div", "", { className: name });
    el.append(...inside);
    return el;
  };
  const zone = (from, to, tone) => {
    const el = make("i");
    el.style.cssText = `width: ${at(to) - at(from)}%; background: var(--${tone})`;
    return el;
  };
  const placed = (tag, words, x) => {
    const el = make(tag, words);
    el.style.left = `${x}%`;
    return el;
  };
  const number = placed("span", text, at(value));
  number.style.setProperty("--slide", `${-at(value)}%`);
  const limits = [placed("span", t("gaugeTarget", { n: general(target) }), at(target))];
  if (target > 1.05) limits.unshift(placed("span", t("gaugeLimit"), at(1)));
  $("gauge").setAttribute("aria-label", `${text}, ${t("gaugeTarget", { n: general(target) })}`);
  $("gauge").replaceChildren(
    row("number", number),
    row("zones", zone(0, 1, "fail"), zone(1, Math.max(target, 1), "warn"), zone(target, span, "ok")),
    row("needle", placed("i", "", at(value))),
    row("limits", ...limits),
  );
  spread(limits);
}

/** Captions close to each other: moved apart until both can be read. */
function spread(captions) {
  if (captions.length < 2) return;
  const [a, b] = captions.map((c) => c.getBoundingClientRect());
  const over = a.right + 10 - b.left;
  if (a.width && over > 0) {
    captions[0].style.marginLeft = `${-over / 2}px`;
    captions[1].style.marginLeft = `${over / 2}px`;
  }
}

// --- fingers, mouse and keys ---

function connect(canvas) {
  const down = new Map();
  let tap = null; // where a finger went down, as long as it may become a tap
  let last = 0; // time of the tap before, for the double tap
  const place = (e) => {
    const box = canvas.getBoundingClientRect();
    return [e.clientX - box.left, e.clientY - box.top];
  };
  const pinch = () => {
    const [a, b] = [...down.values()];
    return { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, wide: Math.hypot(a[0] - b[0], a[1] - b[1]) };
  };
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    down.set(e.pointerId, place(e));
    tap = down.size === 1 ? place(e) : null;
  };
  canvas.onpointermove = (e) => {
    const before = down.get(e.pointerId);
    if (!before) return;
    const now = place(e);
    if (tap && Math.hypot(now[0] - tap[0], now[1] - tap[1]) < 8) return;
    if (tap) down.set(e.pointerId, now);
    else if (down.size === 1) {
      const [dx, dy] = [now[0] - before[0], now[1] - before[1]];
      if (e.shiftKey || e.buttons === 4) scene.view.shift(dx, dy);
      else scene.view.turn(dx, dy);
      down.set(e.pointerId, now);
    } else if (down.size === 2) {
      const was = pinch();
      down.set(e.pointerId, now);
      const is = pinch();
      scene.view.shift(is.x - was.x, is.y - was.y);
      if (was.wide > 0) scene.view.zoom(is.wide / was.wide, is.x, is.y);
    }
    tap = null;
    $("hint").classList.add("done");
    scene.draw();
  };
  const up = (e) => {
    down.delete(e.pointerId);
    if (!tap || e.type !== "pointerup") return;
    const now = performance.now();
    if (now - last < 300) {
      last = 0;
      scene.view.reset();
      scene.draw();
    } else {
      last = now;
      touch(...tap);
    }
    tap = null;
  };
  canvas.onpointerup = up;
  canvas.onpointercancel = up;
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      scene.view.zoom(Math.exp(-e.deltaY * 0.0015), ...place(e));
      scene.draw();
    },
    { passive: false },
  );
}

function touch(x, y) {
  $("hint").classList.add("done");
  const hit = scene.pick(x, y);
  shown.tapped = hit;
  makeMarks();
  if (hit) console.info(`KStruct: value, ${$("said").textContent}`);
}

$("whole").onclick = () => {
  scene.view.fit();
  scene.draw();
};
$("size").onclick = () => {
  const large = $("result").classList.toggle("large");
  $("size").setAttribute("aria-pressed", large);
  nameSize(large);
};
function nameSize(large) {
  $("size").title = t(large ? "smaller" : "bigger");
  $("size").setAttribute("aria-label", $("size").title);
}
nameSize(false);
$("back").onclick = goStart;
$("case").onchange = () => showCase($("case").selectedIndex);
$("state").onchange = () => showState($("state").selectedIndex);

/** Colours of the lines from the style sheet (light or dark). */
function paint() {
  const css = getComputedStyle(document.documentElement);
  const rgb = (name, alpha = 1) => {
    const hex = css.getPropertyValue(name).trim();
    return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).concat(alpha);
  };
  scene.look.edge = [0.09, 0.13, 0.17, 1];
  scene.look.before = rgb("--muted");
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (scene) {
    paint();
    scene.draw();
  }
});

new ResizeObserver(() => {
  if (!scene || !shown || !$("model").clientWidth) return;
  const { width, height } = scene.view;
  scene.resize();
  scene.view.inset.bottom = $("bar").offsetHeight + 16;
  const { width: w, height: h } = scene.view;
  if (Math.abs(w - width) > 1 || Math.abs(h - height) > 1) scene.view.fit();
}).observe($("model"));

goStart();
// the file the app was started with, or was showing when Android put it to sleep
const waiting = app ? JSON.parse(app.waiting()) : {};
if (waiting.problem) fail(waiting.problem);
else if (waiting.id) openId(waiting.id);
