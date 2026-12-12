// Inpainting Studio: the window itself. One floor, the pipeline as nodes flowing one way, left to right (the sketch,
// design/main- panal.png): Start -> the assets (the 3D model or the picture; the part) -> 3 Centre point -> 4 Area
// cube -> 5 Six faces -> 6 Mask -> 7 Make -> Chat. This file: the
// floor (pan, zoom), the nodes in their columns (moved by their title, never into another column), the wires (they may
// join: the model and the part both go into Place), the way chosen (3D model or picture), full screen for a node, the
// menu, and the drawing board.
// The Inpainting page's work (projects, chat, edit, 3D) is in inpainting.js.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const keep = { get: k => { try { return localStorage.getItem(k); } catch { return null; } },
               set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window: not remembered */ } } };

/* ---------------------------------------------------------------- a fault shows in the top bar, not only in the console */
function fault(text) {  // its own place in the top bar: the status line is written again every two seconds
  const s = $("#fault"); if (!s) return;
  s.textContent = "Fault: " + text; s.title = text; s.hidden = false;
}
addEventListener("error", e => fault(`${e.message} (${(e.filename || "").split("/").pop()}:${e.lineno})`));
addEventListener("unhandledrejection", e => fault(String(e.reason && e.reason.message || e.reason)));

/* ---------------------------------------------------------------- the floor: pan, zoom */
const stage = $("#stage"), world = $("#world"), wires = $("#wires");
const view = { x: 0, y: 0, k: 1 };
// the wires: from -> to (always out on the right of one, in on the left of the other: one direction)
const EDGES = [["node-start", "node-model"], ["node-start", "node-picture"], ["node-start", "node-part"],
               ["node-model", "node-place"], ["node-picture", "node-place"], ["node-part", "node-place"],
               ["node-place", "node-cube"], ["node-cube", "node-faces"], ["node-faces", "node-mask"],
               ["node-mask", "node-make"], ["node-make", "node-chat"]];
const shown = node => node && !node.hidden && !node.classList.contains("full");

function place() {
  world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.k})`;
  stage.style.backgroundPosition = `${view.x}px ${view.y}px`;
  stage.style.backgroundSize = `${26 * view.k}px ${26 * view.k}px`;
  drawWires();
}

/* ---------------------------------------------------------------- where the nodes stand: on the grid, 3 cells apart */
const CELL = 26, GAP = 3 * CELL;  // the floor's dots; at least three of them between two nodes (Samy, Dec 1)
const KEY = "studio.place2.";     // (2: the layout of Dec 1 with the gaps; older places are not used)
const snap = v => Math.round(v / CELL) * CELL;
const savedPlace = node => { try { return JSON.parse(keep.get(KEY + node.id) || "null"); } catch { return null; } };

function layout() {  // every node not moved by hand: its column after the one before (+ GAP), stacked down its column
  const cols = [...new Set($$(".node").map(n => +n.dataset.col))].sort((a, b) => a - b);
  let x = CELL;
  for (const c of cols) {
    const nodes = $$(".node").filter(n => +n.dataset.col === c && shown(n));
    let y = CELL, right = x;
    for (const node of nodes) {
      const saved = savedPlace(node);
      const left = saved ? saved.x : x, top = saved ? saved.y : y;
      node.style.left = left + "px"; node.style.top = top + "px";
      y = snap(top + node.offsetHeight) + GAP;
      right = Math.max(right, left + node.offsetWidth);
    }
    if (nodes.length) x = snap(right) + GAP;
  }
  drawWires();
}

function settle(node) {  // after a move by hand: on the grid, out of the other columns, not on top of its neighbours
  let left = snap(node.offsetLeft), top = snap(node.offsetTop);
  const col = +node.dataset.col, others = $$(".node").filter(o => shown(o) && o !== node);
  for (const o of others) {
    if (+o.dataset.col < col) left = Math.max(left, snap(o.offsetLeft + o.offsetWidth) + GAP);
    if (+o.dataset.col > col) left = Math.min(left, snap(o.offsetLeft - node.offsetWidth) - GAP);
  }
  for (const o of others.filter(o => +o.dataset.col === col).sort((a, b) => a.offsetTop - b.offsetTop)) {
    const overlapX = left < o.offsetLeft + o.offsetWidth + GAP && o.offsetLeft < left + node.offsetWidth + GAP;
    const overlapY = top < o.offsetTop + o.offsetHeight + GAP && o.offsetTop < top + node.offsetHeight + GAP;
    if (overlapX && overlapY) top = snap(o.offsetTop + o.offsetHeight) + GAP;  // below it
  }
  node.style.left = left + "px"; node.style.top = top + "px";
  keep.set(KEY + node.id, JSON.stringify({ x: left, y: top }));
  drawWires();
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
    if (e.target.closest("button") || node.classList.contains("full")) return;
    drag = { x: e.clientX, y: e.clientY, left: node.offsetLeft, top: node.offsetTop };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener("pointermove", e => {
    if (!drag) return;
    let left = drag.left + (e.clientX - drag.x) / view.k;
    const col = +node.dataset.col;  // never into the column before or after: the flow stays left to right
    for (const o of $$(".node")) {
      if (!shown(o) || o === node) continue;
      if (+o.dataset.col < col) left = Math.max(left, o.offsetLeft + o.offsetWidth + GAP);
      if (+o.dataset.col > col) left = Math.min(left, o.offsetLeft - node.offsetWidth - GAP);
    }
    node.style.left = left + "px";
    node.style.top = drag.top + (e.clientY - drag.y) / view.k + "px";
    drawWires();
  });
  head.addEventListener("pointerup", () => {
    if (!drag) return;
    drag = null;
    settle(node);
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
const grown = new ResizeObserver(() => { if ($(".node.full")) return; layout(); if (!touched) fit(); });  // until the floor is moved by hand: fitted as the nodes fill
for (const node of $$(".node")) grown.observe(node);
function resetLayout() {
  for (const node of $$(".node")) { try { localStorage.removeItem(KEY + node.id); } catch { /* not remembered anyway */ } }
  layout(); fit();
}

/* ---------------------------------------------------------------- the way in: a 3D model or a picture; a node on the whole screen */
function path(way) {  // "model" or "picture": only that asset's window (and its wires) is shown
  for (const node of $$(".node[data-path]")) node.hidden = node.dataset.path !== way;
  for (const b of [$("#pickmodel"), $("#pickmake")]) b.classList.toggle("on", (b.id === "pickmodel") === (way === "model"));
  layout();
}
function focus(id) {  // a node brought into the middle of the window
  const node = $("#" + id); if (!shown(node)) return;
  const r = stage.getBoundingClientRect();
  view.x = r.width / 2 - (node.offsetLeft + node.offsetWidth / 2) * view.k;
  view.y = Math.max(20, r.height / 2 - (node.offsetTop + node.offsetHeight / 2) * view.k);
  place();
}
$("#node-chat").addEventListener("pointerdown", () => { const badge = $("#chatbadge"); badge.hidden = true; badge.textContent = ""; });

// a node on the whole screen is lifted out of the floor onto the page itself: inside the floor (which is moved and
// zoomed by a transform) "fixed" is not the screen, the node came out scaled and off to one side, and the stacking
// moved its neighbours (Dec 1). Back: into its own place on the floor again, where it was.
let lifted = null;  // {node, button, marker}
function full(node, button) {
  if (lifted) {  // back onto the floor
    const was = lifted; lifted = null;
    was.marker.replaceWith(was.node);
    was.node.classList.remove("full");
    was.button.innerHTML = "&#9974;"; was.button.title = "This node on the whole screen (again: back)";
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    if (was.node === node) { layout(); return; }
  }
  const marker = document.createComment("its place on the floor");
  node.replaceWith(marker);
  document.body.append(node);
  node.classList.add("full");
  button.innerHTML = "&#10529;"; button.title = "Back to the floor (Esc)";
  lifted = { node, button, marker };
  // the real full screen (Samy, Dec 2): the browser's own, no top bar and no tabs; Esc (the browser's) puts it back.
  // Without a click or a key (a #full= link) the browser says no: then the whole page window, as before.
  node.requestFullscreen?.().catch(() => {});
  drawWires();
}
document.addEventListener("fullscreenchange", () => {
  if (!lifted) return;
  if (document.fullscreenElement === lifted.node) { lifted.fs = true; return; }
  // left with the browser's Esc: only the node that had the browser's full screen goes back. The whole window handed
  // from one node to the next (3 -> 4, Dec 7) ends the last one's full screen too: that must not put the new one back.
  if (!document.fullscreenElement && lifted.fs) full(lifted.node, lifted.button);
});
for (const b of $$(".nodefull")) b.addEventListener("click", () => {
  // the node that holds the 3D view (3 Centre point, or 4 Area cube once the points are confirmed): the 3D view alone
  // on the whole screen (Dec 2)
  const fs = $("#" + b.dataset.full)?.contains($("#view")) && $("#viewfull");
  if (fs && !lifted) fs.click(); else full($("#" + b.dataset.full), b);
});
addEventListener("keydown", e => {
  if (e.key === "Escape" && lifted && !e.target.closest("input, textarea")) full(lifted.node, lifted.button);
});

/* ---------------------------------------------------------------- the menu and help */
const menu = $("#menu"), menuList = $("#menu-list");
menu.addEventListener("click", () => { menuList.hidden = !menuList.hidden; menu.setAttribute("aria-expanded", String(!menuList.hidden)); });
document.addEventListener("click", e => { if (!e.target.closest(".menu-wrap")) { menuList.hidden = true; menu.setAttribute("aria-expanded", "false"); } });
$("#help").addEventListener("click", () => { menuList.hidden = true; $("#helpbox").showModal(); });
$("#resetlayout").addEventListener("click", () => { menuList.hidden = true; resetLayout(); });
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

/* ---------------------------------------------------------------- for inpainting.js; start */
$("#drawwrap").addEventListener("toggle", () => { sizeInk(); drawWires(); });
// full(id): that node on the whole screen (the one that had it goes back onto the floor); lifted(): which has it
window.studio = { path, focus, board, wires: drawWires, fit, layout,
                  full: id => { const n = $("#" + id); if (n && (!lifted || lifted.node !== n)) full(n, $(".nodefull", n)); },
                  lifted: () => (lifted ? lifted.node.id : null) };
let booted = false;  // started at the first frame, or after a moment when no frame comes (a tab in the background)
function boot() {
  if (booted) return;
  booted = true;
  path("model");
  layout();
  fit();
  document.fonts?.ready.then(() => { if (!touched) fit(); });
  const asked = new URLSearchParams(location.hash.slice(1)).get("full");  // e.g. #full=node-place: that node on the whole screen
  if (asked && /^[\w-]+$/.test(asked) && $("#" + asked + ".node")) full($("#" + asked), $(`#${asked} .nodefull`));
}
requestAnimationFrame(boot);
setTimeout(boot, 400);
