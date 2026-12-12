// Inpainting Studio: the window itself. One floor, the pipeline as nodes flowing one way, left to right (the sketch,
// design/main- panal.png): Start -> the assets (the 3D model or the picture; the part) -> Place -> Chat. This file: the
// floor (pan, zoom), the nodes in their columns (moved by their title, never into another column), the wires (they may
// join: the model and the part both go into Place), the way chosen (3D model or picture), full screen for a node, the
// menu, and the drawing board.
// The Inpainting page's work (projects, chat, edit, 3D) is in inpainting.js.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const keep = { get: k => { try { return localStorage.getItem(k); } catch { return null; } },
               set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window: not remembered */ } } };

/* ---------------------------------------------------------------- the floor: pan, zoom */
const stage = $("#stage"), world = $("#world"), wires = $("#wires");
const view = { x: 0, y: 0, k: 1 };
// the wires: from -> to (always out on the right of one, in on the left of the other: one direction)
const EDGES = [["node-start", "node-model"], ["node-start", "node-picture"], ["node-start", "node-part"],
               ["node-model", "node-place"], ["node-picture", "node-place"], ["node-part", "node-place"],
               ["node-place", "node-chat"]];
const shown = node => node && !node.hidden;

function place() {
  world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.k})`;
  stage.style.backgroundPosition = `${view.x}px ${view.y}px`;
  stage.style.backgroundSize = `${26 * view.k}px ${26 * view.k}px`;
  drawWires();
}

for (const node of $$(".node")) {
  let saved = null;
  try { saved = JSON.parse(keep.get("studio.place." + node.id) || "null"); } catch { saved = null; }
  node.style.left = (saved ? saved.x : +node.dataset.x) + "px";
  node.style.top = (saved ? saved.y : +node.dataset.y) + "px";
}

let pan = null;
stage.addEventListener("pointerdown", e => {
  if (e.target !== stage && e.target !== world && e.target !== wires) return;  // only the empty floor pans
  pan = { x: e.clientX - view.x, y: e.clientY - view.y };
  stage.classList.add("panning");
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", e => { if (pan) { view.x = e.clientX - pan.x; view.y = e.clientY - pan.y; place(); } });
stage.addEventListener("pointerup", () => { pan = null; stage.classList.remove("panning"); });

stage.addEventListener("wheel", e => {  // on the empty floor the wheel zooms; inside a node it scrolls (or turns the 3D)
  if (e.target !== stage && e.target !== world && e.target !== wires && !e.ctrlKey) return;
  e.preventDefault();
  const r = stage.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = Math.min(1.6, Math.max(0.25, view.k * (e.deltaY < 0 ? 1.1 : 1 / 1.1)));
  view.x = mx - (mx - view.x) * k / view.k; view.y = my - (my - view.y) * k / view.k; view.k = k;
  place();
}, { passive: false });

// a node is moved by its title; it never passes the node before or after it, so the flow stays left to right
for (const node of $$(".node")) {
  const head = $("h2", node);
  let drag = null;
  head.addEventListener("pointerdown", e => {
    if (e.target.closest("button")) return;
    drag = { x: e.clientX, y: e.clientY, left: node.offsetLeft, top: node.offsetTop };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener("pointermove", e => {
    if (!drag) return;
    let left = drag.left + (e.clientX - drag.x) / view.k;
    const col = +node.dataset.col;  // never into the column before or after: the flow stays left to right
    for (const o of $$(".node")) {
      if (!shown(o) || o === node) continue;
      if (+o.dataset.col < col) left = Math.max(left, o.offsetLeft + o.offsetWidth + 60);
      if (+o.dataset.col > col) left = Math.min(left, o.offsetLeft - node.offsetWidth - 60);
    }
    node.style.left = left + "px";
    node.style.top = drag.top + (e.clientY - drag.y) / view.k + "px";
    drawWires();
  });
  head.addEventListener("pointerup", () => {
    if (!drag) return;
    drag = null;
    keep.set("studio.place." + node.id, JSON.stringify({ x: node.offsetLeft, y: node.offsetTop }));
  });
}

function fit() {
  const nodes = $$(".node").filter(shown);
  const left = Math.min(...nodes.map(n => n.offsetLeft)), top = Math.min(...nodes.map(n => n.offsetTop));
  const right = Math.max(...nodes.map(n => n.offsetLeft + n.offsetWidth));
  const bottom = Math.max(...nodes.map(n => n.offsetTop + n.offsetHeight));
  const r = stage.getBoundingClientRect(), pad = 30;
  view.k = Math.min(1, (r.width - 2 * pad) / (right - left), (r.height - 2 * pad) / (bottom - top));
  view.x = (r.width - (right - left) * view.k) / 2 - left * view.k;
  view.y = Math.max(pad, (r.height - (bottom - top) * view.k) / 2) - top * view.k;
  place();
}
$("#fitall").addEventListener("click", fit);
let touched = false;  // once the floor is moved by hand, it is not fitted again by itself
stage.addEventListener("pointerdown", e => { if (e.target === stage || e.target === world || e.target === wires) touched = true; });
stage.addEventListener("wheel", () => { touched = true; }, { passive: true });
addEventListener("resize", () => { if (!touched) fit(); });

/* ---------------------------------------------------------------- wires: out on the right, in on the left */
function portCentre(port) {
  const r = port.getBoundingClientRect(), s = stage.getBoundingClientRect();
  return { x: r.left + r.width / 2 - s.left, y: r.top + r.height / 2 - s.top };
}
function drawWires() {
  const parts = [];
  for (const [from, to] of EDGES) {
    if (!shown($("#" + from)) || !shown($("#" + to))) continue;
    const a = portCentre($(`#${from} .port.out`)), b = portCentre($(`#${to} .port.in`));
    const bend = Math.max(60, (b.x - a.x) / 2);
    parts.push(`<path d="M${a.x},${a.y} C${a.x + bend},${a.y} ${b.x - bend},${b.y} ${b.x - 9},${b.y}"/>`);
    parts.push(`<polygon class="arrow" points="${b.x - 12},${b.y - 7} ${b.x},${b.y} ${b.x - 12},${b.y + 7}"/>`);
  }
  wires.innerHTML = parts.join("");
}
new ResizeObserver(drawWires).observe(world);

/* ---------------------------------------------------------------- the way in: a 3D model or a picture; a node on the whole screen */
function path(way) {  // "model" or "picture": only that asset's window (and its wires) is shown
  for (const node of $$(".node[data-path]")) node.hidden = node.dataset.path !== way;
  for (const b of [$("#pickmodel"), $("#pickmake")]) b.classList.toggle("on", (b.id === "pickmodel") === (way === "model"));
  drawWires();
}
function focus(id) {  // a node brought into the middle of the window
  const node = $("#" + id); if (!shown(node)) return;
  const r = stage.getBoundingClientRect();
  view.x = r.width / 2 - (node.offsetLeft + node.offsetWidth / 2) * view.k;
  view.y = Math.max(20, r.height / 2 - (node.offsetTop + node.offsetHeight / 2) * view.k);
  place();
}
$("#node-chat").addEventListener("pointerdown", () => { const badge = $("#chatbadge"); badge.hidden = true; badge.textContent = ""; });

for (const b of $$(".nodefull")) {
  b.addEventListener("click", () => {
    const node = $("#" + b.dataset.full), on = !node.classList.contains("full");
    for (const n of $$(".node.full")) n.classList.remove("full");
    node.classList.toggle("full", on);
    b.innerHTML = on ? "&#10529;" : "&#9974;";
    b.title = on ? "Back to the floor" : "This node on the whole screen (again: back)";
    setTimeout(drawWires, 50);
  });
}
addEventListener("keydown", e => {
  if (e.key === "Escape" && $(".node.full") && !e.target.closest("input, textarea")) $(".node.full .nodefull").click();
});

/* ---------------------------------------------------------------- the menu and help */
const menu = $("#menu"), menuList = $("#menu-list");
menu.addEventListener("click", () => { menuList.hidden = !menuList.hidden; menu.setAttribute("aria-expanded", String(!menuList.hidden)); });
document.addEventListener("click", e => { if (!e.target.closest(".menu-wrap")) { menuList.hidden = true; menu.setAttribute("aria-expanded", "false"); } });
$("#help").addEventListener("click", () => { menuList.hidden = true; $("#helpbox").showModal(); });
$("#helpclose").addEventListener("click", () => $("#helpbox").close());

/* ---------------------------------------------------------------- the drawing board: pen, highlight, point, box, critique */
const ink = $("#ink"), ctx = ink.getContext("2d"), pins = $("#pins");
let tool = "pen";
const marks = [];  // everything drawn, in order (board coordinates 0..1: the same at every size and zoom)

for (const b of $$(".tool")) {
  b.addEventListener("click", () => {
    tool = b.dataset.tool;
    $$(".tool").forEach(t => t.classList.toggle("on", t === b));
  });
}

function sizeInk() {
  const dpr = devicePixelRatio || 1, w = ink.clientWidth, h = ink.clientHeight;
  if (!w || !h) return;
  ink.width = Math.round(w * dpr); ink.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  redraw();
}
function local(e) {
  const r = ink.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height, p: e.pressure || 0.5 };
}
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function redraw() {
  const w = ink.clientWidth, h = ink.clientHeight;
  ctx.clearRect(0, 0, w, h);
  pins.innerHTML = "";
  let n = 0;
  for (const m of marks) {
    if (m.kind === "pen" || m.kind === "highlight") {
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.strokeStyle = m.kind === "pen" ? css("--ink") : css("--highlight");
      for (let i = 1; i < m.points.length; i++) {
        const a = m.points[i - 1], b = m.points[i];
        ctx.lineWidth = m.kind === "pen" ? 1 + 5 * b.p : 26;  // a drawing tablet's pressure makes the pen thicker
        ctx.beginPath(); ctx.moveTo(a.x * w, a.y * h); ctx.lineTo(b.x * w, b.y * h); ctx.stroke();
      }
    } else if (m.kind === "box") {
      ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2.5; ctx.setLineDash([8, 6]);
      ctx.strokeRect(m.a.x * w, m.a.y * h, (m.b.x - m.a.x) * w, (m.b.y - m.a.y) * h);
      ctx.setLineDash([]);
    } else if (m.kind === "point" || m.kind === "critique") {
      n += 1;
      const pin = document.createElement("div");
      pin.className = "pin"; pin.textContent = n;
      pin.style.left = m.at.x * 100 + "%"; pin.style.top = m.at.y * 100 + "%";
      pins.append(pin);
      if (m.kind === "critique") {
        const note = document.createElement("div");
        note.className = "note";
        note.style.left = m.at.x * 100 + "%"; note.style.top = m.at.y * 100 + "%";
        note.innerHTML = `<p class="who">Critique ${n}</p><textarea placeholder="What would an art critic say here?"></textarea>`;
        const t = $("textarea", note);
        t.value = m.text || "";
        t.addEventListener("input", () => { m.text = t.value; });
        pins.append(note);
      }
    }
  }
}

let current = null;
ink.addEventListener("pointerdown", e => {
  ink.setPointerCapture(e.pointerId);
  const p = local(e);
  if (tool === "pen" || tool === "highlight") current = { kind: tool, points: [p] };
  else if (tool === "box") current = { kind: "box", a: p, b: p };
  else { marks.push({ kind: tool, at: p, text: "" }); redraw(); return; }
  marks.push(current);
});
ink.addEventListener("pointermove", e => {
  if (!current) return;
  const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];  // every sample of a fast pen
  if (current.points) events.forEach(ev => current.points.push(local(ev)));
  else current.b = local(e);
  redraw();
});
ink.addEventListener("pointerup", () => {
  if (current && current.kind === "box") {  // a box from any corner
    const a = current.a, b = current.b;
    current.a = { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y) };
    current.b = { x: Math.max(a.x, b.x), y: Math.max(a.y, b.y) };
  }
  current = null; redraw();
});
$("#undo").addEventListener("click", () => { marks.pop(); redraw(); });
$("#clear").addEventListener("click", () => { marks.length = 0; redraw(); });
addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key === "z" && $("#drawwrap").open && !e.target.closest("input, textarea")) {
    e.preventDefault(); marks.pop(); redraw();
  }
});
new ResizeObserver(sizeInk).observe(ink);

function board(url) {  // the picture the board draws on (the last picture given in the Input)
  const b = $("#board");
  let img = $("img.subject", b);
  if (!img) { img = document.createElement("img"); img.className = "subject"; img.alt = ""; b.prepend(img); }
  img.src = url;
  $("#board-empty").hidden = true;
}

/* ---------------------------------------------------------------- a fault shows in the top bar, not only in the console */
function fault(text) {
  const s = $("#status"); if (!s) return;
  s.textContent = "Fault: " + text; s.className = "error"; s.title = text;
}
addEventListener("error", e => fault(`${e.message} (${(e.filename || "").split("/").pop()}:${e.lineno})`));
addEventListener("unhandledrejection", e => fault(String(e.reason && e.reason.message || e.reason)));

/* ---------------------------------------------------------------- for inpainting.js; start */
$("#drawwrap").addEventListener("toggle", () => { sizeInk(); drawWires(); });
window.studio = { path, focus, board, wires: drawWires, fit };
requestAnimationFrame(() => {
  path("model");
  fit();
  document.fonts?.ready.then(() => { if (!touched) fit(); });
});
