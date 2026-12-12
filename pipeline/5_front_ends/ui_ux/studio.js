// Inpainting Studio: one window, the pipeline as nodes flowing one way, left to right (as in the sketch,
// design/main- panal.png: the data rows on the left, arrows into the total workflow on the right).
// Placeholders for now: nothing is sent to the pipeline yet.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

/* ---------------------------------------------------------------- the stage: pan, zoom, drag nodes */
const stage = $("#stage"), world = $("#world"), wires = $("#wires");
const view = { x: 0, y: 0, k: 1 };
const ORDER = ["node-input", "node-edit", "node-output"];  // the one direction: each feeds the next

function place() {
  world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.k})`;
  stage.style.backgroundPosition = `${view.x}px ${view.y}px`;
  stage.style.backgroundSize = `${26 * view.k}px ${26 * view.k}px`;
  drawWires();
}

for (const node of $$(".node")) {
  node.style.left = node.dataset.x + "px";
  node.style.top = node.dataset.y + "px";
}

let pan = null;
stage.addEventListener("pointerdown", e => {
  if (e.target !== stage && e.target !== world) return;
  pan = { x: e.clientX - view.x, y: e.clientY - view.y };
  stage.classList.add("panning");
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", e => {
  if (!pan) return;
  view.x = e.clientX - pan.x; view.y = e.clientY - pan.y; place();
});
stage.addEventListener("pointerup", () => { pan = null; stage.classList.remove("panning"); });

stage.addEventListener("wheel", e => {
  if (e.target.closest("textarea, #board")) return;
  e.preventDefault();
  const r = stage.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = Math.min(2, Math.max(0.3, view.k * (e.deltaY < 0 ? 1.1 : 1 / 1.1)));
  view.x = mx - (mx - view.x) * k / view.k; view.y = my - (my - view.y) * k / view.k; view.k = k;
  place();
}, { passive: false });

// a node is moved by its title; it may not pass the node before or after it, so the flow stays left to right
for (const node of $$(".node")) {
  const head = $("h2", node);
  let drag = null;
  head.addEventListener("pointerdown", e => {
    drag = { x: e.clientX, y: e.clientY, left: node.offsetLeft, top: node.offsetTop };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener("pointermove", e => {
    if (!drag) return;
    let left = drag.left + (e.clientX - drag.x) / view.k;
    const i = ORDER.indexOf(node.id);
    const before = i > 0 ? $("#" + ORDER[i - 1]) : null, after = i < ORDER.length - 1 ? $("#" + ORDER[i + 1]) : null;
    if (before) left = Math.max(left, before.offsetLeft + before.offsetWidth + 60);
    if (after) left = Math.min(left, after.offsetLeft - node.offsetWidth - 60);
    node.style.left = left + "px";
    node.style.top = drag.top + (e.clientY - drag.y) / view.k + "px";
    drawWires();
  });
  head.addEventListener("pointerup", () => { drag = null; });
}

function fit() {
  const nodes = $$(".node");
  const left = Math.min(...nodes.map(n => n.offsetLeft)), top = Math.min(...nodes.map(n => n.offsetTop));
  const right = Math.max(...nodes.map(n => n.offsetLeft + n.offsetWidth));
  const bottom = Math.max(...nodes.map(n => n.offsetTop + n.offsetHeight));
  const r = stage.getBoundingClientRect(), pad = 40;
  view.k = Math.min(1.2, (r.width - 2 * pad) / (right - left), (r.height - 2 * pad) / (bottom - top));
  view.x = (r.width - (right - left) * view.k) / 2 - left * view.k;
  view.y = (r.height - (bottom - top) * view.k) / 2 - top * view.k;
  place();
}
$("#fit").addEventListener("click", fit);
addEventListener("resize", fit);

/* ---------------------------------------------------------------- wires: always out on the right, in on the left */
function portCentre(port) {
  const r = port.getBoundingClientRect(), s = stage.getBoundingClientRect();
  return { x: r.left + r.width / 2 - s.left, y: r.top + r.height / 2 - s.top };
}
function drawWires() {
  const parts = [];
  for (let i = 0; i < ORDER.length - 1; i++) {
    const a = portCentre($(`#${ORDER[i]} .port.out`)), b = portCentre($(`#${ORDER[i + 1]} .port.in`));
    const bend = Math.max(60, (b.x - a.x) / 2);
    parts.push(`<path d="M${a.x},${a.y} C${a.x + bend},${a.y} ${b.x - bend},${b.y} ${b.x - 9},${b.y}"/>`);
    parts.push(`<polygon class="arrow" points="${b.x - 12},${b.y - 7} ${b.x},${b.y} ${b.x - 12},${b.y + 7}"/>`);
  }
  wires.innerHTML = parts.join("");
}

/* ---------------------------------------------------------------- 1 input: rows of data + prompt */
const rows = $("#rows");
function addRow() {
  const row = $("#row-template").content.firstElementChild.cloneNode(true);
  const file = $("input[type=file]", row), data = $(".data", row);
  file.addEventListener("change", () => {
    const f = file.files[0];
    if (!f) return;
    data.classList.add("filled");
    $("span", data).textContent = f.name.length > 10 ? f.name.slice(0, 9) + "…" : f.name;
    if (f.type.startsWith("image/")) {
      const url = URL.createObjectURL(f);
      data.style.backgroundImage = `url("${url}")`;
      showOnBoard(url);
    }
  });
  $(".remove", row).addEventListener("click", () => { if ($$(".row", rows).length > 1) row.remove(); drawWires(); });
  rows.append(row);
  drawWires();
}
$("#add-row").addEventListener("click", addRow);
addRow();

function showOnBoard(url) {  // the first picture given is what the board edits
  const board = $("#board");
  let img = $("img.subject", board);
  if (!img) { img = document.createElement("img"); img.className = "subject"; board.prepend(img); }
  img.src = url;
  $("#board-empty").hidden = true;
}

/* ---------------------------------------------------------------- 2 edit: pen, highlight, point, box, critique */
const ink = $("#ink"), ctx = ink.getContext("2d"), pins = $("#pins");
let tool = "pen";
const marks = [];  // everything drawn, in order (for undo, and later: sent with the prompt)

for (const b of $$(".tool")) {
  b.addEventListener("click", () => {
    tool = b.dataset.tool;
    $$(".tool").forEach(t => t.classList.toggle("on", t === b));
  });
}

function sizeInk() {
  const r = ink.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  ink.width = Math.round(r.width * dpr); ink.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  redraw();
}
function local(e) {  // board coordinates, 0..1 (the same for every size and zoom)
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
  e.stopPropagation();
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
  if ((e.ctrlKey || e.metaKey) && e.key === "z" && !e.target.closest("input, textarea")) { e.preventDefault(); marks.pop(); redraw(); }
});
new ResizeObserver(sizeInk).observe(ink);

/* ---------------------------------------------------------------- start */
requestAnimationFrame(() => { sizeInk(); fit(); });
