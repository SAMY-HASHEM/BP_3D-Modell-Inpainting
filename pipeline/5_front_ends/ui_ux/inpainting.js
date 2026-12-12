// The Inpainting page's work in the Studio (moved from web/inpainting.html, Dec 1): the projects, the chat, the edit of a
// part (the request, the AI's points and cubes, Make it) and the live 3D view. The window itself is studio.js.
// Every address is relative to the server's root (index.html's <base href="../">).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const $ = s => document.querySelector(s);
const h = (tag, attrs = {}, ...kids) => { const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : e.setAttribute(k, v);
  for (const k of kids) e.append(k); return e; };
function toast(text, actions = [], ms = 9000) {  // a short note at the bottom: what just happened, maybe with Undo
  let box = document.getElementById("toasts");
  if (!box) { box = h("div", { id: "toasts", role: "status", "aria-live": "polite" }); document.body.append(box); }
  const t = h("div", { class: "toast" }, h("span", {}, text));
  for (const [label, fn] of actions) t.append(h("button", { type: "button", onclick: () => { t.remove(); fn(); } }, label));
  t.append(h("button", { type: "button", class: "x", "aria-label": "Close", title: "Close", onclick: () => t.remove() }, "✕"));
  box.append(t); while (box.children.length > 3) box.firstChild.remove();
  setTimeout(() => t.remove(), ms);
}
const store = { get: k => { try { return localStorage.getItem(k); } catch { return null; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch {} } };

$("#devbtn").onclick = () => window.open("structure", "_blank");  // the pipeline map (pipeline_structure/), in its own tab

// ---- the 3D environment
const view = $("#view");
let renderer;  // without WebGL (an old browser, a remote desktop) the 3D says so and everything else still works
try {
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
} catch (e) {
  const canvas = document.createElement("canvas");
  renderer = { domElement: canvas, setSize() {}, setPixelRatio() {}, setAnimationLoop() {}, render() {} };
  setTimeout(() => { $("#empty").innerHTML = "This browser cannot show 3D (no WebGL).<br>The rest of the Studio works."; }, 0);
}
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1d21);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
camera.position.set(0, 1, 4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.zoomToCursor = true;
controls.zoomSpeed = 0.5;  // half the usual step per wheel notch: it zoomed too much (Samy, Dec 12)  // the wheel zooms into the spot under the mouse, not the middle of the view (Samy, Dec 7)
scene.add(new THREE.HemisphereLight(0xfff4e0, 0x2a2015, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(2, 4, 3); scene.add(sun);
const grid = new THREE.GridHelper(10, 40, 0x3d434b, 0x272b31); scene.add(grid);
const parts = new THREE.Group(); scene.add(parts);
const loader = new GLTFLoader();
const LOADS = new Map();  // the models downloading now: url -> {name, got, total, error} (loading())
const loaded = {};  // part id -> {url, object, home: its own position, on}
let sideBySide = true, chosenLayout = false;  // with a base body the parts start assembled on it

function resize() {  // the node's own size (not the floor's zoom of it): the 3D stays sharp when the floor zooms
  const w = view.clientWidth, h = view.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); if (typeof wake === "function") wake(); }
new ResizeObserver(resize).observe(view);
// drawn only when something changes (a VoxHammer model has about a million faces: drawing it 60 times a second while
// nothing moved made the page lag, Dec 1): while it is turned, zoomed or a cube is moved, and for a moment after
// (the camera glides to a stop); otherwise twice a second, for what changes by itself (a model arriving, a layer shown)
let busyUntil = 0, lastDraw = 0;
let fitR = 1;  // the shown models' size (fit() sets it): how near and far the camera may go
function clipRange() {
  const dist = camera.position.distanceTo(controls.target);
  const near = Math.max(fitR * 1e-4, Math.min(dist / 200, fitR / 50)), far = dist + fitR * 20;
  if (Math.abs(near - camera.near) > near * 0.05 || Math.abs(far - camera.far) > far * 0.05) {
    camera.near = near; camera.far = far; camera.updateProjectionMatrix(); }
}
const SPIN = { on: false, last: 0, perTurn: 20 };  // R: a turn around the model every 20 s (by the clock, not per frame)
function spinStep(now) {
  if (!SPIN.on) return;
  const dt = Math.min(0.1, (now - SPIN.last) / 1000); SPIN.last = now;
  const off = camera.position.clone().sub(controls.target);
  off.applyAxisAngle(new THREE.Vector3(0, 1, 0), (2 * Math.PI / SPIN.perTurn) * dt);
  camera.position.copy(controls.target).add(off); camera.lookAt(controls.target); wake(200);
}
const wake = (ms = 600) => { busyUntil = Math.max(busyUntil, performance.now() + ms); };
controls.addEventListener("change", () => wake());
for (const ev of ["pointerdown", "pointermove", "wheel", "keydown"]) view.addEventListener(ev, () => wake(), { passive: true });
renderer.setAnimationLoop(now => {
  if (typeof walkStep === "function") walkStep(now);
  spinStep(now);
  clipRange();
  const moving = controls.update();
  if (!moving && now > busyUntil && now - lastDraw < 500 && !bonesOn) return;
  if (bonesOn) followBones();
  if (typeof followEdit === "function") followEdit();
  renderer.render(scene, camera); lastDraw = now;
});

function arrange() {  // side by side (each part on the floor, in order) or each where it was made
  let x = 0; const ids = Object.keys(loaded).sort();
  for (const id of ids) { const o = loaded[id].object; o.visible = loaded[id].on; o.position.copy(loaded[id].home); }
  for (const id of ids) { const o = loaded[id].object; o.scale.setScalar(1); o.quaternion.identity(); }
  if (sideBySide) {
    for (const id of ids) { const o = loaded[id].object; if (!o.visible) continue;
      const box = boxOf(o), size = box.getSize(new THREE.Vector3());
      o.position.x += x - box.min.x; o.position.y -= box.min.y; o.position.z -= (box.min.z + box.max.z) / 2; x += size.x + 0.15; }
    parts.position.x = -x / 2;
  } else {  // Assembled: every layer where its place.json says, on the A-pose model (all pictures share its frame)
    parts.position.x = 0;
    const ref = loaded["00_apose"] || loaded["01_base_body"];
    if (ref) {
      const bb = boxOf(ref.object);
      const H = bb.max.y - bb.min.y, C = bb.getCenter(new THREE.Vector3());
      for (const id of ids) { const p = loaded[id], o = p.object; if (p === ref || !p.place || p.place.whole) continue;
        const box = boxOf(o), size = box.getSize(new THREE.Vector3()), c = box.getCenter(new THREE.Vector3());
        const k = p.place.h * H / Math.max(size.y, 1e-6); o.scale.setScalar(k);
        o.position.x += C.x + p.place.cx * H - c.x * k; o.position.y += C.y - p.place.cy * H - c.y * k; o.position.z += C.z - c.z * k;
        // depth: its front lined up with the A-pose's front at the same height (the box centre is pulled back by
        // capes and wings: demon's mannequin stood behind her, Nov 24)
        const nb = boxOf(o), y0 = nb.min.y + 0.4 * (nb.max.y - nb.min.y), y1 = nb.min.y + 0.6 * (nb.max.y - nb.min.y);
        const mine = frontDepth(o, y0, y1), theirs = frontDepth(ref.object, y0, y1);
        if (mine !== null && theirs !== null) o.position.z += theirs - mine; }
    }
  }
  if (!sideBySide) for (const id of ids) { const p = loaded[id]; if (!p.manual) continue;  // moved by hand: exactly there
    p.object.position.fromArray(p.manual.position); p.object.quaternion.fromArray(p.manual.quaternion); p.object.scale.fromArray(p.manual.scale); }
  $("#empty").style.display = ids.length ? "none" : "";
  if (bonesOn) bones();
}
function frontDepth(object, lo, hi) {  // how far forward (+z: glTF faces +z) the surface reaches between heights lo and hi
  const zs = [], v = new THREE.Vector3();
  object.updateMatrixWorld(true);
  object.traverse(m => { if (!m.isMesh) return; const pos = m.geometry.attributes.position, step = Math.max(1, Math.floor(pos.count / 30000));
    for (let i = 0; i < pos.count; i += step) { v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld); if (v.y >= lo && v.y <= hi) zs.push(v.z); } });
  if (!zs.length) return null;
  zs.sort((a, b) => a - b); return zs[Math.floor(zs.length * 0.9)];
}
function boxOf(object) {  // the box of what is drawn: a model with its own skeleton measured through its bones (the
  // quick box of a skinned mesh is its unskinned bind pose: Cyberpunk Robot came out far too big or small, Nov 29)
  let skinned = false;
  object.updateWorldMatrix(true, true);  // with its parents: the group of parts moves when they are laid out side by side,
  // and its stale place put the view about one model to the side (Dec 12)
  object.traverse(m => { if (m.isSkinnedMesh) { skinned = true; m.skeleton.update(); } });
  return new THREE.Box3().setFromObject(object, skinned);
}
function fit() {  // the models that are shown (a hidden one does not pull the view off to its side)
  const box = new THREE.Box3(); for (const o of parts.children) if (o.visible) box.union(boxOf(o));
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
  const d = r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.9;
  controls.target.copy(c); camera.position.set(c.x, c.y + r * 0.25, c.z + d); fitR = r; controls.minDistance = r * 0.12; controls.maxDistance = d * 3;  // close enough for detail, never into it or a dot (Dec 12) clipRange(); camera.updateProjectionMatrix();
}
$("#fit").onclick = fit;
function layoutIs() {  // the layout icon: lit when the parts are assembled
  const b = $("#layout"); b.classList.toggle("on", !sideBySide);
  b.setAttribute("aria-label", sideBySide ? "Side by side now: click to assemble" : "Assembled now: click for side by side");
  b.title = b.getAttribute("aria-label") + " (L)"; }
$("#layout").onclick = () => { chosenLayout = true; sideBySide = !sideBySide; layoutIs(); arrange(); fit(); };

let shown = 0;  // which project the 3D view shows: goes up at every switch, so a load still under way for the old project is thrown away
function clear3d() {  // the 3D view empty: every model, the skeleton, the move tool, one by one
  shown++; LOADS.clear(); loading("", undefined);  // another project: its downloads' bars go
  if (typeof spShown !== "undefined") { spShown = ""; spWant = null; }  // the simple panel sets the new project's view afresh
  if (typeof dropEdit === "function" && typeof EDIT !== "undefined") dropEdit();
  if (typeof gizmo !== "undefined") gizmo.detach(); selected = null; $("#modes").classList.remove("show");
  for (const id in loaded) { const o = loaded[id].object; parts.remove(o);
    o.traverse(m => { if (m.isMesh) { m.geometry?.dispose(); for (const mat of [].concat(m.material)) { for (const k in mat) mat[k]?.isTexture && mat[k].dispose(); mat.dispose?.(); } } });
    delete loaded[id]; }
  parts.clear();
  for (const b of boneViews.splice(0)) { scene.remove(b.helper); for (const s of b.balls) scene.remove(s); }
  oneAt = null; $("#onebyone").classList.remove("show"); $("#one").classList.remove("on");
  legend(); arrange(); seen = -1; lastKey = "";
}
let FULL = store.get("studio.full") === "1";  // Full detail: the models themselves, not their light copies (D)
const viewUrl = url => url && !FULL ? url + (url.includes("?") ? "&" : "?") + "light=1" : url;
function show3d(part, epoch = shown) {  // a part's model: loaded once per new file (its address has the file's time)
  if (epoch !== shown) return;
  const url = viewUrl(part.files.model), have = loaded[part.id];  // a light copy (~150 000 faces): the view stays smooth
  if (!url) { if (have) { parts.remove(have.object); delete loaded[part.id]; arrange(); } return; }
  if (have && have.url === url) { if (JSON.stringify(have.place) !== JSON.stringify(part.place)) { have.place = part.place; arrange(); } return; }
  loading(url, part.name || part.id, 0, 0);
  loader.load(url, g => {
    loading(url);
    if (epoch !== shown || loaded[part.id] !== have) return;  // another project by now, or a newer file came first
    if (have) parts.remove(have.object);
    loaded[part.id] = { url, object: g.scene, home: g.scene.position.clone(), on: have ? have.on : !(SIMPLE && spWant) || spWant.includes(part.id), name: part.name,
                        place: part.place, manual: part.manual || null, opacity: have ? have.opacity : 1 };
    // every material set solid (or to the see-through the layer had) as soon as it is loaded: a file's own material
    // marked see-through was drawn in the wrong order and parts of the model were not seen until the Skeleton
    // button set the materials again (Samy, Dec 2); a skinned mesh is never left out by the camera's culling (its
    // bounds are those of the raw pose, not of the pose drawn)
    opacity(loaded[part.id], loaded[part.id].opacity);
    g.scene.traverse(m => { if (m.isSkinnedMesh) m.frustumCulled = false; });
    restOf(g.scene);
    setTimeout(poseTab, 0);
    parts.add(g.scene);
    if (!chosenLayout && loaded["01_base_body"] && Object.keys(loaded).length > 1 && sideBySide) { sideBySide = false; layoutIs(); }
    arrange(); legend(); if (loaded[part.id].on && (!have || SIMPLE)) { fit(); setTimeout(fit, 250); }  // again once placed and laid out
    let faces = 0;
    for (const id in loaded) loaded[id].object.traverse(m => { if (m.isMesh && m.geometry) faces += (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3; });
    renderer.setPixelRatio(faces > 400000 ? 1 : Math.min(devicePixelRatio, 2)); resize(); wake(1000);
  }, xhr => loading(url, part.name || part.id, xhr.loaded, xhr.total),
  e => { console.warn("could not load", url, e); loading(url, part.name || part.id, -1, 0, String(e && e.message || e)); });
}
function opacity(p, v) {  // see-through: 1 = solid
  p.opacity = v;
  p.object.traverse(m => { if (!m.isMesh) return; for (const mat of [].concat(m.material)) {
    mat.transparent = v < 1; mat.opacity = v; mat.depthWrite = v >= 1; mat.needsUpdate = true; } });
}
function legend() {
  const el = $("#legend"); el.replaceChildren();
  for (const id of Object.keys(loaded).sort()) { const p = loaded[id];
    const slider = h("input", { type: "range", min: "0.1", max: "1", step: "0.05", title: "See-through", "aria-label": "See-through " + p.name });
    slider.value = p.opacity ?? 1; slider.oninput = () => opacity(p, +slider.value);
    el.append(h("span", { class: "layer" + (p.on ? "" : " off") + (selected === id ? " sel" : "") },
      h("span", { class: "lname", title: "Show or hide", onclick: () => { p.on = !p.on; arrange(); legend(); } }, `${id.slice(0, 2)} ${p.name}`),
      slider,
      h("button", { type: "button", title: "Move, turn or scale it by hand", onclick: () => select(id) }, "Move"))); }
}
// ---- one part at a time: ◀ ▶ go through them, the others hidden
let oneAt = null;
function showOne(step) {
  const ids = Object.keys(loaded).sort(); if (!ids.length) return;
  let i = Math.max(0, ids.indexOf(oneAt)); i = (i + step + ids.length) % ids.length; oneAt = ids[i];
  for (const id of ids) loaded[id].on = id === oneAt;
  $("#partname").textContent = `${oneAt.slice(0, 2)} ${loaded[oneAt].name}  (${i + 1}/${ids.length})`;
  arrange(); legend(); fit();
}
$("#one").onclick = () => { const on = !$("#onebyone").classList.contains("show");
  $("#onebyone").classList.toggle("show", on); $("#one").classList.toggle("on", on);
  if (on) { oneAt = oneAt || Object.keys(loaded).sort()[0]; showOne(0); }
  else { for (const id in loaded) loaded[id].on = true; oneAt = null; arrange(); legend(); fit(); } };
$("#prevpart").onclick = () => showOne(-1);
$("#nextpart").onclick = () => showOne(1);
// ---- the skeleton of a rigged part: its bones as lines and a ball at every joint, drawn through the body
let bonesOn = false; const boneViews = [];
const ball = new THREE.SphereGeometry(1, 12, 8);
const ballMat = new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true });
function bones() {
  for (const b of boneViews.splice(0)) { scene.remove(b.helper); for (const s of b.balls) scene.remove(s); }
  if (!bonesOn) return;
  for (const id in loaded) { const p = loaded[id]; if (!p.on) continue;
    const list = []; p.object.traverse(o => { if (o.isBone) list.push(o); });
    if (!list.length) continue;
    const helper = new THREE.SkeletonHelper(p.object); helper.material.depthTest = false; helper.material.linewidth = 2; helper.renderOrder = 10; scene.add(helper);
    const size = boxOf(p.object).getSize(new THREE.Vector3()).y || 1;
    const balls = list.map(bone => { const s = new THREE.Mesh(ball, ballMat); s.scale.setScalar(size * 0.008); s.renderOrder = 11; s.userData.bone = bone; scene.add(s); return s; });
    boneViews.push({ helper, balls }); }
}
function followBones() { const v = new THREE.Vector3(); for (const b of boneViews) for (const s of b.balls) {
  s.position.copy(s.userData.bone.getWorldPosition(v));
  if (typeof POSE !== "undefined" && POSE.bone === s.userData.bone && s.material !== ballHot) { POSE.ball = s; s.material = ballHot; } } }
// ---- the joints posed as in Blender (Samy, Dec 2): with the skeleton shown, click a ball (the joint is chosen), Tab
// (pose mode), R: the joint turns with the mouse around the view's axis; X, Y or Z: around that axis (again: free);
// a click or Enter keeps it, Esc or a right click puts it back. Reset pose: every joint as it was. Seen only here:
// the model's file does not change.
const ballHot = new THREE.MeshBasicMaterial({ color: 0xf5d250, depthTest: false, transparent: true });
const POSE = { bone: null, ball: null, mode: false, turn: null, moved: new Set() };
function poseHint() {
  const el = $("#posehint"); if (!el) return;
  const name = POSE.bone ? (POSE.bone.name || "joint") : "";
  if (!bonesOn) { el.hidden = true; return; }
  el.hidden = false;
  if (POSE.turn) {
    const deg = Math.round(POSE.turn.angle * 180 / Math.PI);
    el.innerHTML = `<b>R</b> ${name}: ${deg}°${POSE.turn.axis ? " around " + POSE.turn.axis.toUpperCase() : ""} · X/Y/Z: axis · click or Enter: keep · Esc: back`;
  } else if (POSE.mode) el.innerHTML = `<b>Pose mode</b> · ${name || "click a joint"} · R: rotate · Tab: leave`;
  else el.innerHTML = name ? `<b>${name}</b> chosen · Tab: pose mode` : "Click a joint (a ball) to choose it";
}
function chooseBall(s) {
  if (POSE.ball && POSE.ball !== s) POSE.ball.material = ballMat;
  POSE.ball = s; POSE.bone = s ? s.userData.bone : null;
  if (s) s.material = ballHot;
  poseHint(); wake();
}
// a click near a ball chooses it (the balls are small: the nearest within 16 pixels on the screen)
renderer.domElement.addEventListener("pointerup", e => {
  if (!bonesOn || POSE.turn || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5 || EDIT.adding) return;
  const r = renderer.domElement.getBoundingClientRect(), v = new THREE.Vector3();
  let best = null, dist = 16;
  for (const b of boneViews) for (const s of b.balls) {
    v.copy(s.position).project(camera);
    const d = Math.hypot((v.x + 1) / 2 * r.width - (e.clientX - r.left), (1 - v.y) / 2 * r.height - (e.clientY - r.top));
    if (d < dist) { dist = d; best = s; }
  }
  if (best) chooseBall(best);
});
let mouse = [0, 0];
addEventListener("pointermove", e => {
  mouse = [e.clientX, e.clientY];
  if (!POSE.turn) return;
  const t = POSE.turn, a = Math.atan2(e.clientY - t.cy, e.clientX - t.cx);
  t.angle = -(a - t.a0);  // the screen's y goes down: as the mouse goes round counter-clockwise, so does the joint
  turnBone(); poseHint();
});
function turnBone() {
  const t = POSE.turn, bone = POSE.bone;
  const axis = t.axis ? new THREE.Vector3(+(t.axis === "x"), +(t.axis === "y"), +(t.axis === "z"))
                      : camera.getWorldDirection(new THREE.Vector3()).negate();  // the view's axis, as Blender's R
  const delta = new THREE.Quaternion().setFromAxisAngle(axis, t.angle);
  const world = delta.multiply(t.startWorld);  // the joint's new turn in the world, then in its parent's space
  const parent = bone.parent ? bone.parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
  bone.quaternion.copy(parent.invert().multiply(world));
  wake();
}
function startTurn() {
  const bone = POSE.bone; if (!bone) return;
  if (!bone.userData.rest) bone.userData.rest = bone.quaternion.clone();
  const r = renderer.domElement.getBoundingClientRect(), p = bone.getWorldPosition(new THREE.Vector3()).project(camera);
  const cx = r.left + (p.x + 1) / 2 * r.width, cy = r.top + (1 - p.y) / 2 * r.height;
  POSE.turn = { start: bone.quaternion.clone(), startWorld: bone.getWorldQuaternion(new THREE.Quaternion()), cx, cy,
                a0: Math.atan2(mouse[1] - cy, mouse[0] - cx), angle: 0, axis: null };
  controls.enabled = false; poseHint();
}
function endTurn(keep) {
  if (!POSE.turn) return;
  if (!keep) POSE.bone.quaternion.copy(POSE.turn.start); else POSE.moved.add(POSE.bone);
  POSE.turn = null; controls.enabled = true; $("#posereset").hidden = !POSE.moved.size; poseHint(); wake();
}
addEventListener("keydown", e => {
  if (!bonesOn || e.target.closest?.("input, textarea, select")) return;
  const k = e.key.toLowerCase();
  if (POSE.turn) {
    if (["x", "y", "z"].includes(k)) { POSE.turn.axis = POSE.turn.axis === k ? null : k; turnBone(); poseHint(); e.preventDefault(); }
    else if (k === "enter") { endTurn(true); e.preventDefault(); }
    else if (k === "escape") { endTurn(false); e.preventDefault(); }
    return;
  }
  if (k === "tab" && POSE.bone) { POSE.mode = !POSE.mode; poseHint(); e.preventDefault(); return; }
  if (k === "r" && POSE.mode && POSE.bone && !selected) { startTurn(); e.preventDefault(); }
});
addEventListener("pointerdown", e => {  // while turning: a click keeps it, a right click puts it back
  if (!POSE.turn) return;
  e.preventDefault(); e.stopPropagation(); endTurn(e.button === 0);
}, { capture: true });
addEventListener("contextmenu", e => { if (POSE.turn) e.preventDefault(); });
// ---- common poses (a side tab, Dec 2): each arm (and for X each leg) aimed, upper part then lower part. The joints
// are found by their names (our rig: upper_arm_l; an uploaded model: L_Arm_Upper_019, ...), left and right by where
// the shoulders really are; the front is +z (glTF).
function limbs(root) {
  const all = []; root.traverse(o => { if (o.isBone) all.push(o); });
  const side = n => /(^|[_.\s-])(l|left)([_.\s-]|\d|$)/i.test(n) || /^l_/i.test(n) || /left/i.test(n) ? "l"
                  : /(^|[_.\s-])(r|right)([_.\s-]|\d|$)/i.test(n) || /^r_/i.test(n) || /right/i.test(n) ? "r" : null;
  const find = (s, test) => all.find(b => side(b.name) === s && !/roll|twist|end/i.test(b.name) && test(b.name.toLowerCase()));
  const out = {};
  for (const s of ["l", "r"]) out[s] = {
    upperArm: find(s, n => /arm/.test(n) && /upper|up/.test(n) && !/fore|lower/.test(n)),
    lowerArm: find(s, n => (/arm/.test(n) && /lower|fore/.test(n)) || /forearm/.test(n)),
    hand: find(s, n => /hand/.test(n) && !/middle|index|ring|pinky|little|thumb/.test(n)),
    upperLeg: find(s, n => (/leg/.test(n) && /upper|up/.test(n)) || /thigh/.test(n)),
    lowerLeg: find(s, n => (/leg/.test(n) && /lower/.test(n)) || /shin|calf/.test(n)),
    foot: find(s, n => /foot/.test(n)) };
  return out;
}
function aim(bone, next, dir) {  // the bone turned so that it points (towards next) along dir (world)
  if (!bone || !next) return;
  if (!bone.userData.rest) bone.userData.rest = bone.quaternion.clone();
  bone.updateWorldMatrix(true, true);
  const from = next.getWorldPosition(new THREE.Vector3()).sub(bone.getWorldPosition(new THREE.Vector3())).normalize();
  const turn = new THREE.Quaternion().setFromUnitVectors(from, dir.clone().normalize());
  const world = turn.multiply(bone.getWorldQuaternion(new THREE.Quaternion()));
  const parent = bone.parent ? bone.parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
  bone.quaternion.copy(parent.invert().multiply(world));
  bone.updateWorldMatrix(false, true);
  POSE.moved.add(bone);
}
const POSES = {  // the arm's direction (x: outwards to its own side, y: up, z: forward), and the legs' (X only)
  A: { arm: [Math.SQRT1_2, -Math.SQRT1_2, 0] }, T: { arm: [1, 0, 0] }, X: { arm: [Math.SQRT1_2, Math.SQRT1_2, 0], leg: [0.34, -0.94, 0] },
  I: { arm: [0.08, -1, 0] }, F: { arm: [0, 0, 1] }, U: { arm: [0.08, 1, 0] } };
function setPose(name) {
  for (const id in loaded) {
    const root = loaded[id].object, L = limbs(root);
    if (!L.l.upperArm && !L.r.upperArm) continue;
    for (const b of POSE.moved) if (b.userData.rest) b.quaternion.copy(b.userData.rest);  // from the rest pose
    root.updateWorldMatrix(true, true);
    if (name === "rest") continue;
    const P = POSES[name];
    for (const s of ["l", "r"]) {
      const limb = L[s], sh = limb.upperArm && limb.upperArm.getWorldPosition(new THREE.Vector3());
      const other = L[s === "l" ? "r" : "l"].upperArm, oth = other && other.getWorldPosition(new THREE.Vector3());
      const out = sh && oth ? Math.sign(sh.x - oth.x) || (s === "l" ? 1 : -1) : (s === "l" ? 1 : -1);  // its own side
      const arm = new THREE.Vector3(P.arm[0] * out, P.arm[1], P.arm[2]);
      aim(limb.upperArm, limb.lowerArm, arm); aim(limb.lowerArm, limb.hand, arm);
      const leg = P.leg ? new THREE.Vector3(P.leg[0] * out, P.leg[1], P.leg[2]) : null;
      if (leg) { aim(limb.upperLeg, limb.lowerLeg, leg); aim(limb.lowerLeg, limb.foot, leg); }
    }
  }
  if (name === "rest") POSE.moved.clear();
  $("#posereset").hidden = !POSE.moved.size; wake(1000);
}
$("#posetabbtn").onclick = () => { $("#poselist").hidden = !$("#poselist").hidden; };
for (const b of document.querySelectorAll("[data-pose]")) b.onclick = () => setPose(b.dataset.pose);
function poseTab() {  // shown when a model has arms to pose
  let has = false;
  for (const id in loaded) { const L = limbs(loaded[id].object); if (L.l.upperArm || L.r.upperArm) has = true; }
  $("#posetab").hidden = !has;
}
$("#posereset").onclick = () => {
  for (const b of POSE.moved) if (b.userData.rest) b.quaternion.copy(b.userData.rest);
  POSE.moved.clear(); $("#posereset").hidden = true; wake();
};
$("#bones").onclick = () => { bonesOn = !bonesOn; $("#bones").classList.toggle("on", bonesOn);
  if (!bonesOn) { endTurn(false); chooseBall(null); POSE.mode = false; }
  for (const id in loaded) opacity(loaded[id], bonesOn ? Math.min(loaded[id].opacity ?? 1, 0.45) : 1);
  bones(); legend();
  if (bonesOn && !boneViews.length) alert("No part here has a skeleton yet."); };

// ---- moving a layer by hand (saved as its manual.json; Reset goes back to the automatic place)
const gizmo = new TransformControls(camera, renderer.domElement);
scene.add(gizmo.getHelper ? gizmo.getHelper() : gizmo);
gizmo.addEventListener("dragging-changed", e => { controls.enabled = !e.value; if (!e.value) saveHand(); });
let selected = null;
function select(id) {
  selected = id && loaded[id] ? id : null;
  if (selected) { if (sideBySide) { sideBySide = false; layoutIs(); arrange(); }
                  gizmo.attach(loaded[selected].object); } else gizmo.detach();
  $("#modes").classList.toggle("show", !!selected); legend();
}
for (const b of document.querySelectorAll("#modes [data-mode]")) b.onclick = () => {
  gizmo.setMode(b.dataset.mode); for (const o of document.querySelectorAll("#modes [data-mode]")) o.classList.toggle("on", o === b); };
addEventListener("keydown", e => { if (!selected || e.target.closest?.("textarea,input")) return;
  const k = { w: "translate", e: "rotate", r: "scale" }[e.key.toLowerCase()]; if (k) document.querySelector(`#modes [data-mode=${k}]`).click();
  if (e.key === "Escape") select(null); });
$("#done").onclick = () => select(null);
$("#reset").onclick = async () => { if (!selected) return; const p = loaded[selected]; p.manual = null;
  try { await api("api/place", { project: current, id: selected, manual: null }); } catch (e) { alert(e.message); }
  arrange(); gizmo.attach(p.object); };
async function saveHand() {
  if (!selected) return; const o = loaded[selected].object;
  const manual = { position: o.position.toArray(), quaternion: o.quaternion.toArray(), scale: o.scale.toArray() };
  loaded[selected].manual = manual;
  try { await api("api/place", { project: current, id: selected, manual }); } catch (e) { alert(e.message); }
}
function syncChecks() {}

// ---- the Inpainting page half: a chat, one step at a time
let current = null, seen = -1, lastKey = "";
const LABEL = { make_pictures: "Make it", remake_pictures: "Make it again", make_3d: "Good, make it 3D", skip: "Skip this part", replan: "Plan the parts again", restart: "Start again from step 1" };
async function api(path, body) {
  // a button that sends something shows it at once (a spinner, not pressed twice) until the server has answered:
  // nothing in the Studio may look dead after a click (Samy, Dec 7: the golden rules, informative feedback)
  const b = body ? document.activeElement?.closest?.("button") : null, was = b ? b.disabled : false;
  if (b) { b.classList.add("pending"); b.disabled = true; }
  if (body) document.body.classList.add("sending");
  try {
    const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const data = await r.json(); if (!r.ok) throw new Error(data.error || r.statusText); return data;
  } finally {
    if (b) { b.classList.remove("pending"); b.disabled = was; }
    if (body) document.body.classList.remove("sending");
  }
}
function rich(text) {  // **bold** and line breaks, nothing else
  const out = h("div"); text.split(/(\*\*[^*]+\*\*)/).forEach(t => out.append(t.startsWith("**") && t.endsWith("**") ? h("b", {}, t.slice(2, -2)) : t));
  return out;
}
function pic(url, caption) {
  const img = h("img", { src: url, alt: caption, loading: "eager" });
  const wide = () => { if (img.naturalWidth > 1.4 * img.naturalHeight) { img.parentElement?.classList.add("wide"); img.parentElement?.parentElement?.classList.add("haswide"); } };
  img.addEventListener("load", wide); requestAnimationFrame(() => img.complete && wide());
  img.onclick = () => { $("#zoom img").src = url; $("#zoom").style.display = "flex"; };
  const cap = h("figcaption", {}, caption);
  if (/^#\d+$/.test(caption)) {  // #N: click to name this picture in your message
    cap.classList.add("tag"); cap.title = "Click to name this picture in your message";
    cap.onclick = () => { const box = $("#input"); box.value = (box.value ? box.value.replace(/\s*$/, " ") : "") + caption + " "; box.focus(); };
  }
  return h("figure", {}, img, cap);
}
$("#zoom").onclick = () => $("#zoom").style.display = "none";
function promptEditor(part) {
  const saved = h("span", { class: "saved" }, "saved");
  const box = h("textarea", { "aria-label": "Prompt", "data-id": part.id }); box.value = part.prompt || "";
  box.addEventListener("change", async () => {
    try { await api("api/part", { project: current, id: part.id, field: "prompt", value: box.value });
          saved.className = "saved show"; setTimeout(() => saved.className = "saved", 1500); }
    catch (e) { saved.textContent = e.message; saved.className = "saved show error"; }
  });
  return h("details", { class: "prompt", open: "" }, h("summary", {}, "The prompt ", saved), box);
}
function message(m, st, last) {
  const el = h("div", { class: "msg " + m.who + (m.kind === "working" ? " working" : "") });
  el.append(h("div", { class: "who" }, m.who === "you" ? "You" + (m.time ? " · " + m.time : "") : "Inpainting"), rich(m.text));
  if (m.kind === "working" && !(st.waiting || []).some(r => r.part === m.part)) el.classList.add("done");
  if (!st.parts[m.part] && m.part !== "_plan" && m.kind === "step") return el;
  if ((m.image === "source" || m.image === "sources") && (st.source_urls || []).length)
    el.append(h("div", { class: "pics" }, ...st.source_urls.map((u, i) => u ? pic(u, `#${i + 1}`) : null).filter(Boolean)));
  if (m.sources && (st.source_urls || []).length)
    el.append(h("div", { class: m.views ? "pics row3" : "pics" }, ...m.sources.filter(i => st.source_urls[i]).map((i, k) => pic(st.source_urls[i], `#${i + 1}` + (m.views ? " · " + m.views[k] : "")))));
  if (m.images) el.append(h("div", { class: "pics" }, ...m.images.map((u, i) => pic(u, (m.sources ? ["grey", "back", "back, grey"] : ["coloured", "grey", "back", "back, grey"])[i] || ""))));
  const part = m.part && st.parts[m.part];
  if (m.kind === "step" && part && last) el.append(promptEditor(part));
  if (m.buttons && (part || m.part === "_plan")) {
    const live = last && !(st.waiting || []).some(r => r.part === m.part);
    el.append(h("div", { class: "buttons" }, ...m.buttons.map((b, i) => {
      const btn = h("button", { class: i === 0 ? "main" : "", type: "button" }, LABEL[b] || b);
      btn.disabled = !live;
      btn.onclick = async () => { btn.disabled = true; try { await api("api/say", { project: current, action: b, part: m.part }); refresh(); } catch (e) { alert(e.message); } };
      return btn; })));
  }
  return el;
}
function drawChat(st) {
  const box = $("#messages"), atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  const lastWithButtons = [...st.messages].reverse().find(m => m.buttons);
  box.replaceChildren(...st.messages.map(m => message(m, st, m === lastWithButtons)));
  if (st.thinking) box.append(h("div", { class: "msg inpainting working" }, h("div", { class: "who" }, "Inpainting"), "typing…"));
  // while a picture or a model is made the chat waits: the chat model and the picture model never share the GPU
  const busy = (st.waiting || []).some(w => ["edit", "make_pictures", "remake_pictures", "make_3d", "plan"].includes(w.do));
  for (const el of [$("#input"), $("#send"), $("#attach")]) el.disabled = busy;
  $("#composer").classList.toggle("busy", busy);
  $("#input").placeholder = busy ? "Making a picture… the chat waits until it is done."
                                 : "Write to the Inpainting page…  (Enter sends, Shift+Enter a new line; click a #number to name a picture)";
  if (atEnd || st.messages.length > seen) box.scrollTop = box.scrollHeight;
  if (seen >= 0 && st.messages.length > seen && !document.activeElement?.closest?.("#node-chat")) {
    const badge = $("#chatbadge"); badge.textContent = String((+badge.textContent || 0) + st.messages.length - seen); badge.hidden = false; }
  seen = st.messages.length;
}
let attached = [];  // pictures waiting to be sent with the next message
const PICTURE = /\.(png|jpe?g|webp)$/i;
function attach(files) {
  const ok = [...files].filter(f => PICTURE.test(f.name) || /^image\/(png|jpeg|webp)$/.test(f.type));
  for (const f of ok) attached.push(f.name && PICTURE.test(f.name) ? f : new File([f], `pasted_${Date.now()}.${f.type.split("/")[1].replace("jpeg", "jpg")}`, { type: f.type }));
  if (ok.length < files.length) alert("Only pictures: png, jpg or webp.");
  drawAttached(); $("#input").focus();
  if (attached.length) window.studio?.board(URL.createObjectURL(attached[attached.length - 1]));
}
function drawAttached() {
  $("#attached").replaceChildren(...attached.map((f, i) => {
    const fig = h("figure", {}, h("img", { src: URL.createObjectURL(f), alt: f.name }));
    fig.append(h("button", { class: "x", type: "button", title: "Remove", onclick: () => { attached.splice(i, 1); drawAttached(); } }, "✕"));
    return fig; }));
}
$("#attach").onclick = () => $("#files").click();
$("#files").onchange = () => { attach($("#files").files); $("#files").value = ""; };
const panel = $("#node-chat"); let depth = 0;
panel.addEventListener("dragenter", e => { if ([...e.dataTransfer.types].includes("Files")) { e.preventDefault(); depth++; panel.classList.add("drop"); } });
panel.addEventListener("dragover", e => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
panel.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; panel.classList.remove("drop"); } });
panel.addEventListener("drop", e => { e.preventDefault(); depth = 0; panel.classList.remove("drop"); attach(e.dataTransfer.files); });
document.addEventListener("paste", e => {  // anywhere on the page, not only in the text box
  if (e.target.closest?.("#modelform, #newform")) return;
  const f = [...(e.clipboardData?.files || [])]; if (f.length) { e.preventDefault(); attach(f); } });
$("#composer").addEventListener("submit", async e => {
  e.preventDefault(); const t = $("#input").value.trim(); if ((!t && !attached.length) || !current) return;
  $("#send").disabled = true;
  try {
    const files = await Promise.all(attached.map(async f => ({ name: f.name, data: await readAs(f) })));
    await api("api/say", { project: current, text: t, files });
    $("#input").value = ""; attached = []; drawAttached(); refresh();
  } catch (err) { alert(err.message); }
  $("#send").disabled = false;
});
$("#input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
// ---- loading bars (Samy, Dec 7: "the node is not responsive: if it is loading something, say it with a loading bar"):
// the Studio keeps the golden rules of interface design; the first here: never silent. Whatever the worker is doing
// for this project shows in the node it is for, with what it is on, a bar, the time so far and about how long is
// left; work waiting behind another project says so; a model downloading shows in the 3D view; the top bar always
// says what the worker is doing.
const JOB_NODES = { import: ["node-model", "node-picture", "node-place"], find: ["node-model", "node-picture", "node-place"], faces: ["node-faces"],
  mask: ["node-mask"], make: ["node-make"], plan: ["node-picture", "node-chat"], reply: ["node-chat"],
  picture: ["node-picture", "node-chat"], part: ["node-picture", "node-chat"] };
const STAGE_NODES = { facing: ["node-faces"], masking: ["node-mask"], working: ["node-make"] };
let workSt = null, clockOff = 0;
const mins = s => s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.round(s / 60)} min`;
function workNow(st) {  // {nodes, text, frac (null: no count, the bar moves to and fro), sub, error} or null
  const w = st.worker || {}, now = Date.now() / 1000 - clockOff, q = st.queued || [];
  const lastEdit = (st.edits || [])[(st.edits || []).length - 1];
  const queuedNodes = () => q.includes("import") ? JOB_NODES.import : q.includes("plan") || q.includes("part") ? JOB_NODES.part
    : STAGE_NODES[lastEdit?.stage] || JOB_NODES.find;
  if (!w.alive) return q.length ? { nodes: queuedNodes(), text: "The worker is not running: nothing is being made.", frac: null,
    sub: "It has to be started again on the server (inpainting_worker.py). Your request is kept and starts then.", error: true } : null;
  if (w.unknown) return q.length ? { nodes: queuedNodes(), text: "Working on it…", frac: null,
    sub: "The worker is on it (how far it is shows from its next start on)." } : null;
  if (!w.idle && w.project === current) {
    const took = now - w.started, of = w.of, per = w.expect && of ? w.expect / of : null;
    let frac = null, sub = `${mins(took)} so far`;
    if (of) frac = (w.done + Math.min(per ? (now - w.step_started) / per : 0, 0.95)) / of;
    else if (w.expect) frac = Math.min(took / w.expect, 0.97);
    if (w.expect) sub += took < w.expect * 1.1 ? ` · about ${mins(Math.max(w.expect - took, 5))} left` : " · taking longer than usual, still working";
    if (of) sub = `${w.done} of ${of} done · ` + sub;
    const said = String(w.text || "Working…").replace(/^\d\.\d\w?\s+/, "");  // "2.2c the expected photo…": no step codes
    return { nodes: JOB_NODES[w.job] || ["node-chat"], text: said.charAt(0).toUpperCase() + said.slice(1), frac, sub };
  }
  if (q.length) return w.idle ? { nodes: queuedNodes(), text: "Starting…", frac: null, sub: "The worker is free: it takes your request now." }
    : { nodes: queuedNodes(), text: "Waiting in line", frac: null,
        sub: `The worker is busy with ${w.project}: ${w.text || w.job}. Yours starts right after it.` };
  return null;
}
function workBar(node) {
  let el = node.querySelector(":scope > .workbar");
  if (!el) { el = h("div", { class: "workbar", role: "progressbar", "aria-live": "polite" },
      h("div", { class: "wtext" }), h("div", { class: "wtrack" }, h("div", { class: "wfill" })), h("div", { class: "wsub" }));
    const head = node.querySelector(":scope > h2"); if (head) head.after(el); else node.prepend(el); }
  return el;
}
function drawWork(st) {
  if (st) { workSt = st; if (st.worker && st.worker.now) clockOff = Date.now() / 1000 - st.worker.now; }
  st = workSt; if (!st) return;
  const w = workNow(st);
  for (const node of document.querySelectorAll(".node")) {
    const on = !!(w && w.nodes.includes(node.id)), el = on ? workBar(node) : node.querySelector(":scope > .workbar");
    if (!el) continue;
    el.hidden = !on; if (!on) continue;
    el.classList.toggle("error", !!w.error); el.classList.toggle("unknown", w.frac === null);
    el.querySelector(".wtext").textContent = w.text;
    el.querySelector(".wsub").textContent = w.sub || "";
    el.querySelector(".wfill").style.width = w.frac === null ? "" : `${Math.round(w.frac * 100)}%`;
    if (w.frac === null) el.removeAttribute("aria-valuenow"); else el.setAttribute("aria-valuenow", Math.round(w.frac * 100));
  }
  { const box = $("#sp-work"), el = w ? workBar(box) : box.querySelector(".workbar");  // the simple panel's bar
    if (el) { el.hidden = !w; if (w) { el.classList.toggle("error", !!w.error); el.classList.toggle("unknown", w.frac === null);
      el.querySelector(".wtext").textContent = w.text; el.querySelector(".wsub").textContent = w.sub || "";
      el.querySelector(".wfill").style.width = w.frac === null ? "" : `${Math.round(w.frac * 100)}%`; } } }
  const wk = st.worker || {}, top = $("#worker");  // the top bar: what the worker does, for any project
  top.className = !wk.alive ? "down" : wk.idle ? "free" : "busy";
  top.textContent = !wk.alive ? "Worker stopped" : wk.unknown ? "Worker running" : wk.idle ? "Worker free"
    : wk.project === current ? `Working: ${w && w.frac !== null ? Math.round(w.frac * 100) + "% · " : ""}${w ? w.text : wk.text || wk.job}`
    : `Worker busy with ${wk.project}`;
  top.title = !wk.alive ? "The worker that makes the pictures, models and masks is not running" : wk.idle ? "The worker is free"
    : `${wk.project}: ${wk.text || wk.job}`;
}
setInterval(() => drawWork(), 1000);  // the bars move every second, between the server's answers
function loading(url, name, got, total, error) {  // a model downloading: a bar in the 3D view (got -1: it failed)
  if (name === undefined) LOADS.delete(url); else LOADS.set(url, { name, got, total, error });
  let el = $("#loadbar");
  if (!el) { el = h("div", { id: "loadbar", class: "workbar", role: "progressbar" }, h("div", { class: "wtext" }),
      h("div", { class: "wtrack" }, h("div", { class: "wfill" })), h("div", { class: "wsub" })); $("#view").append(el); }
  const all = [...LOADS.values()]; el.hidden = !all.length; if (!all.length) return;
  const bad = all.find(l => l.got < 0), sum = all.reduce((a, l) => a + Math.max(l.got, 0), 0), size = all.reduce((a, l) => a + l.total, 0);
  el.classList.toggle("error", !!bad); el.classList.toggle("unknown", !bad && !size);
  el.querySelector(".wtext").textContent = bad ? `${bad.name}: the 3D model could not be loaded` : `Loading ${all.map(l => l.name).join(", ")} in 3D…`;
  el.querySelector(".wsub").textContent = bad ? (bad.error || "") + " · reload the page (Ctrl+F5)"
    : size ? `${(sum / 1e6).toFixed(1)} of ${(size / 1e6).toFixed(1)} MB` : sum ? `${(sum / 1e6).toFixed(1)} MB` : "starting…";
  el.querySelector(".wfill").style.width = size ? `${Math.round(sum / size * 100)}%` : "";
}
async function refresh() {
  if (!current) return;
  try {
    const asked = current, epoch = shown;
    const st = await api("api/chat?name=" + encodeURIComponent(asked));
    if (asked !== current || epoch !== shown) return;  // the project was switched while this answer was on its way
    const key = JSON.stringify([st.messages.length, st.waiting, st.thinking, Object.values(st.parts).map(p => p.files)]);
    const typing = document.activeElement?.closest?.(".prompt");
    if (key !== lastKey && !typing) { drawChat(st); lastKey = key; }
    for (const part of Object.values(st.parts)) show3d(part, epoch);
    for (const id of Object.keys(loaded)) if (!st.parts[id]) {  // a model taken out of the view on the server
      parts.remove(loaded[id].object); delete loaded[id]; arrange(); legend(); fit(); wake(); }
    drawEditPanel(st);
    drawWork(st);
    const made = Object.values(st.parts).filter(p => p.status === "made").length;
    $("#status").textContent = `${made} of ${Object.keys(st.parts).length} parts in 3D`; $("#status").className = "muted";
  } catch (e) { $("#status").textContent = e.message; $("#status").className = "error"; }
}
// ---- edit a part (the scenario after the meeting point): the prompt and its judge, the points and their cubes (one
// per object: two boots, two cubes), the user moves them, Make it; the masking environment's judge then corrects them
const EDIT = { id: null, key: "", group: null, cubes: [], host: null, active: 0, other: null, adding: false, shaping: false, boxmode: "translate" };
const boxMat = new THREE.MeshBasicMaterial({ color: 0x6fa8dc, transparent: true, opacity: 0.14, depthWrite: false });
const boxMatOn = new THREE.MeshBasicMaterial({ color: 0x8cb8cf, transparent: true, opacity: 0.24, depthWrite: false });
const boxEdge = new THREE.LineBasicMaterial({ color: 0x8cb8cf, transparent: true, opacity: 0.95 });
const pointMat = new THREE.MeshBasicMaterial({ color: 0xf5d250, depthTest: false, transparent: true });
const pointMatOn = new THREE.MeshBasicMaterial({ color: 0xff9d3b, depthTest: false, transparent: true });  // the chosen point
// the two steps of the placement (Samy, Dec 7), as the server keeps them (points.json "confirmed"):
// "point"  3 Centre point: only the points, dragged over the model, added, removed; then confirmed
// "cube"   4 Area cube: the cube around each confirmed point, moved, sized, turned, shaped; then confirmed
// "faces"  5 Six faces: every cube from its six faces, before and after (painted), shown in node 5; then confirmed
// "mask"   6 Mask: the mask made (the mask judge), shown red in the 3D view (now in node 6); then confirmed
// "done"   all confirmed: on to 7 Make;  "none": no placement to work on
const PHASE = { now: "none" };
const PLACED = ["placed", "facing", "masking", "working"];  // the points are there (the worker may be on 5, 6 or 7)
const phaseOf = edit => { if (!edit || !PLACED.includes(edit.stage) || !edit.points) return "none";
  const c = edit.points.confirmed || {};
  return !c.points ? (edit.points.how === "brush" ? "paint" : "point") : !c.cubes ? "cube" : !c.faces ? "faces" : !c.mask ? "mask" : "done"; };
const STEP_NODE = { paint: "node-place", point: "node-place", cube: "node-cube", faces: "node-faces", mask: "node-mask", done: "node-mask" };
const R2D = 180 / Math.PI;
let edits = [], epPicture = null, lastState = null, opened = null;
function hostOf(edit) { return loaded[String(edit.model || "").startsWith("edits/") ? "02_character" : "01_base_body"] || null; }
function dropEdit() {
  if (gizmo.object && EDIT.cubes.some(c => c.box === gizmo.object)) gizmo.detach();
  shapeDrag = null; controls.enabled = true;
  if (EDIT.group) { EDIT.group.parent?.remove(EDIT.group); EDIT.group.traverse(m => m.geometry?.dispose()); }
  Object.assign(EDIT, { id: null, key: "", group: null, cubes: [], host: null });
  pointDrag = null; view.classList.remove("dragging", "grab");
  adding(false); cubeButtons();
}
function drawEditIn3d(edit) {  // every point (yellow) with its cube (blue, see-through), in the edited model's coordinates
  const P = edit && edit.points, host = edit && hostOf(edit);
  if (!P || !P.points || !host) { if (EDIT.group && (!edit || EDIT.id !== edit.id)) dropEdit(); return; }
  const key = edit.id + JSON.stringify(P.points.map(o => [o.box, o.centre]));
  if (EDIT.group && EDIT.key === key && EDIT.host === host) return;
  if (EDIT.group && EDIT.id === edit.id && gizmo.dragging) return;  // being dragged right now
  const keepActive = EDIT.id === edit.id ? EDIT.active : 0;
  dropEdit();
  const g = new THREE.Group(), height = boxOf(host.object).getSize(new THREE.Vector3()).y || 1;
  const cubes = P.points.map((o, i) => {
    const b = o.box, box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), boxMat);
    box.add(new THREE.LineSegments(new THREE.EdgesGeometry(box.geometry), boxEdge));
    box.position.fromArray(b.centre); box.scale.fromArray(b.size);
    box.rotation.order = "ZYX"; box.rotation.set(...(b.turn || [0, 0, 0]).map(d => d / R2D));  // as cube_area.turn_matrix
    box.userData.cube = i;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), pointMat);
    ball.scale.setScalar(0.014 * height / (host.object.scale.x || 1)); ball.renderOrder = 20; ball.position.fromArray(o.centre);
    const rig = new THREE.Group(); rig.matrixAutoUpdate = false;  // the body (point + cube) on its bone
    rig.add(box, ball); g.add(rig);
    box.visible = !["point", "none", "paint"].includes(PHASE.now);  // the cubes from 4 on
    return { box, ball, rig, offset: ball.position.clone().sub(box.position), ai: { box: o.ai_box || b, centre: o.ai_centre || null } };
  });
  host.object.add(g);
  cubes.forEach(c => { c.bind = bindAt(host, c.ball.position); });
  const handles = new THREE.Group(); handles.visible = false; g.add(handles);
  Object.assign(EDIT, { id: edit.id, key, group: g, cubes, host, handles, unit: 0.012 * height / (host.object.scale.x || 1),
                        active: Math.min(keepActive, cubes.length - 1) });
  P.points.forEach((o, i) => { if (o.box.corners) setShape(cubes[i], o.box.corners.map(v => new THREE.Vector3(...v))); });
  activate(EDIT.active);
}
function activate(i) {  // the chosen point (3) or cube (4): the one the tools work on
  EDIT.active = i;
  EDIT.cubes.forEach((c, k) => { c.box.material = k === i ? boxMatOn : boxMat; c.ball.material = k === i ? pointMatOn : pointMat; });
  tools(); cubeButtons(); wake();
}
function tools() {  // what can be used in the step the placement is at; the move tool on the chosen cube only in 4
  const p = PHASE.now, c = EDIT.cubes[EDIT.active];
  const set = p === "point" ? "point" : p === "none" || p === "paint" ? "" : "cube";  // 5, 6 and after: the cube's tools, locked
  for (const el of view.querySelectorAll("[data-phase]")) el.hidden = el.dataset.phase !== set;
  for (const b of view.querySelectorAll("[data-boxmode], #epcubereset, #epuse, #epgrow, #eproom")) b.disabled = p !== "cube";
  $("#epadd").disabled = p !== "point";
  $("#epremove").disabled = p !== "point" || EDIT.cubes.length < 2;
  $("#epreset").disabled = p !== "point" || !c || !c.ai.centre;
  $("#epreset").title = c && !c.ai.centre ? "A point you added: the AI has none here (X removes it)" : "The chosen point back to the AI's place (A)";
  for (const k of EDIT.cubes) { k.box.visible = !["point", "none", "paint"].includes(p); k.ball.visible = p !== "paint"; }
  paintTools();
  if (p !== "point") adding(false);
  if (p !== "cube" && EDIT.shaping) { EDIT.shaping = false; EDIT.boxmode = "translate";
    for (const o of document.querySelectorAll("[data-boxmode]")) o.classList.toggle("on", o.dataset.boxmode === "translate"); }
  const mine = gizmo.object && EDIT.cubes.some(k => k.box === gizmo.object);
  if (p === "cube" && c && !EDIT.shaping) { gizmo.attach(c.box); gizmo.setMode(EDIT.boxmode || "translate"); $("#modes").classList.remove("show"); }
  else if (mine) gizmo.detach();
  updateHandles();
}
function cubeButtons() {  // with more than one: Point 1, Point 2 (3) or Cube 1, Cube 2 (4); 1-9 choose
  const row = $("#epcubes"); if (!row) return;
  const what = PHASE.now === "point" ? "Point" : "Cube";
  row.replaceChildren(...EDIT.cubes.map((c, k) => h("button", { type: "button", class: k === EDIT.active ? "on" : "",
    title: `Choose ${what.toLowerCase()} ${k + 1} (${k + 1})`, onclick: () => activate(k) }, `${what} ${k + 1}`)));
  row.hidden = EDIT.cubes.length < 2;
}
// 4: the point and its cube are one body (Samy, Dec 7): moved, turned or sized, the point goes with the cube as if it
// were fixed inside it
gizmo.addEventListener("objectChange", () => {
  const c = EDIT.cubes.find(c => c.box === gizmo.object); if (!c) return;
  if (c.inBox) { c.box.updateMatrix(); c.ball.position.copy(c.inBox).applyMatrix4(c.box.matrix); }
  updateHandles(); });
gizmo.addEventListener("dragging-changed", e => {
  const c = EDIT.cubes.find(c => c.box === gizmo.object); if (!c) return;
  if (e.value) { c.box.updateMatrix(); c.inBox = c.ball.position.clone().applyMatrix4(c.box.matrix.clone().invert()); return; }
  c.inBox = null; c.offset = c.ball.position.clone().sub(c.box.position);
  c.bind = bindAt(EDIT.host, c.ball.position) || c.bind;  // moved onto another part of the body: that part's bone
  saveCube(EDIT.active); });
// ---- the cube shaped by hand (the Blender add-on's arrows and dots, Dec 2): its 8 corners in cube_area's order
const SIGNS = [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1]];
const TRIS = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7], [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]];
const EDGES12 = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
const SIDES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [3, 2, 6, 7], [0, 3, 7, 4], [1, 2, 6, 5]];  // the corners of each side
const handleMat = new THREE.MeshBasicMaterial({ color: 0xcbb98d, depthTest: false, transparent: true });
const handleHot = new THREE.MeshBasicMaterial({ color: 0xf5d250, depthTest: false, transparent: true });
let shapeDrag = null;
function cornersOf(c) {  // the cube's corners in the edited model's coordinates
  c.box.updateMatrix();
  return c.shaped ? c.local.map(v => v.clone().applyMatrix4(c.box.matrix))
                  : SIGNS.map(s => new THREE.Vector3(...s).multiplyScalar(0.5).applyMatrix4(c.box.matrix));
}
// ---- the point and its cube rigged (Samy, Dec 7): one body, bound to the bone that moves the skin nearest to the
// point most, so a pose (T, A, a joint turned by hand) takes it along as it takes the skin there. Its numbers stay
// those of the model unposed (the mask is made on that): the rig is the bone's move from the unposed model (its bind
// pose) to now, in the model's own space; whatever is edited inside the rig is still unposed. No skeleton: no move.
const _m1 = new THREE.Matrix4(), _m2 = new THREE.Matrix4(), _v1 = new THREE.Vector3();
function dominant(mesh, i) {  // the bone that moves vertex i most
  const si = mesh.geometry.attributes.skinIndex, sw = mesh.geometry.attributes.skinWeight; if (!si || !sw) return null;
  let k = 0, w = -1; for (let j = 0; j < 4; j++) { const wj = sw.getComponent(i, j); if (wj > w) { w = wj; k = si.getComponent(i, j); } }
  return { mesh, bone: k };
}
// "Unposed" is the pose the model loads in (what the mask is made on), NOT the skeleton's raw bind pose: in a
// Sketchfab file the two differ (Cyberpunk Robot: its mesh x18 inside its nodes), and measured from the bind pose the
// point and its cube flew 100 units off the model the moment they were drawn (Samy, Dec 7 morning). So each bone's
// place in the model's own space is kept as it loads (restOf), and the rig is its move from there to now.
function restOf(scene) {  // every skinned mesh: its bones' places in the model's own space, as loaded
  scene.updateMatrixWorld(true);
  const inv = scene.matrixWorld.clone().invert();
  scene.traverse(m => { if (m.isSkinnedMesh && m.skeleton) m.userData.rest = m.skeleton.bones.map(b => inv.clone().multiply(b.matrixWorld)); });
}
function bindAt(host, p) {  // p: in the model's own space, unposed: the vertex nearest to it, as the model loads
  host.object.updateMatrixWorld(true);
  let best = null, bd = Infinity;
  host.object.traverse(m => {
    if (!m.isSkinnedMesh || !m.skeleton || !m.userData.rest) return;
    const pos = m.geometry.attributes.position, si = m.geometry.attributes.skinIndex, sw = m.geometry.attributes.skinWeight;
    if (!si || !sw) return;
    const C = m.skeleton.bones.map((b, j) => m.userData.rest[j].clone().multiply(m.skeleton.boneInverses[j]).multiply(m.bindMatrix));
    const step = Math.max(1, Math.floor(pos.count / 200000)), v = new THREE.Vector3(), t = new THREE.Vector3();
    for (let i = 0; i < pos.count; i += step) {  // skinned with the bones as loaded (the raw positions are the bind pose)
      _v1.set(0, 0, 0);
      for (let k = 0; k < 4; k++) { const w = sw.getComponent(i, k); if (w) _v1.addScaledVector(t.fromBufferAttribute(pos, i).applyMatrix4(C[si.getComponent(i, k)]), w); }
      const d = _v1.distanceToSquared(p); if (d < bd) { bd = d; best = [m, i]; }
    }
  });
  return best ? dominant(...best) : null;
}
function rigMatrix(bind, out) {  // the bone's move, as loaded -> now, in the host's own space
  out.identity(); if (!bind || !EDIT.host) return out;
  const m = bind.mesh, bone = m.skeleton.bones[bind.bone], rest = m.userData.rest && m.userData.rest[bind.bone];
  if (!bone || !rest) return out;
  out.copy(EDIT.host.object.matrixWorld).invert().multiply(bone.matrixWorld);
  return out.multiply(_m2.copy(rest).invert());
}
function followEdit() {
  if (!EDIT.host || !EDIT.cubes.length) return;
  EDIT.host.object.updateMatrixWorld(true);
  for (const c of EDIT.cubes) { rigMatrix(c.bind, c.rig.matrix); c.rig.matrixWorldNeedsUpdate = true; }
  if (EDIT.handles?.visible) updateHandles(true);
}
function unposed(worldPoint, bind) {  // a point seen on the posed model -> the model's own space, unposed (that bone)
  EDIT.host.object.updateMatrixWorld(true);
  const local = EDIT.host.object.worldToLocal(worldPoint.clone());
  return local.applyMatrix4(rigMatrix(bind, new THREE.Matrix4()).invert());
}
const bindOfHit = hit => hit.object.isSkinnedMesh && hit.face ? dominant(hit.object, hit.face.a) : null;
function setShape(c, corners) {  // the cube drawn from its 8 corners (any shape), its middle at its centre
  const mid = corners.reduce((a, v) => a.add(v), new THREE.Vector3()).multiplyScalar(1 / 8);
  c.local = corners.map(v => v.clone().sub(mid));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(c.local.flatMap(v => v.toArray()), 3));
  geo.setIndex(TRIS.flat()); geo.computeVertexNormals();
  const lines = new THREE.BufferGeometry();
  lines.setAttribute("position", new THREE.Float32BufferAttribute(EDGES12.flatMap(([a, b]) => [...c.local[a].toArray(), ...c.local[b].toArray()]), 3));
  c.box.geometry.dispose(); c.box.geometry = geo;
  const edge = c.box.children[0]; edge.geometry.dispose(); edge.geometry = lines;
  c.box.position.copy(mid); c.box.rotation.set(0, 0, 0); c.box.scale.set(1, 1, 1);
  c.offset = c.ball.position.clone().sub(c.box.position);
  c.shaped = true;
}
function updateHandles(quiet) {  // the active cube's arrows (sides) and dots (corners), only with the Shape tool
  const H = EDIT.handles; if (!H) return;
  const c = EDIT.cubes[EDIT.active], on = !!(EDIT.shaping && c && PHASE.now === "cube" && !$("#epplace").hidden);
  H.visible = on; if (!on) return;
  if (H.parent !== c.rig) c.rig.add(H);  // in the chosen body's rig: they follow the pose with it
  if (quiet) return;
  if (!H.children.length) {
    for (let i = 0; i < 8; i++) { const m = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), handleMat); m.userData.corner = i; m.renderOrder = 30; H.add(m); }
    for (let i = 0; i < 6; i++) { const m = new THREE.Mesh(new THREE.ConeGeometry(0.7, 2, 14), handleMat); m.userData.side = i; m.renderOrder = 30; H.add(m); }
  }
  const corners = cornersOf(c), mid = c.box.position, u = EDIT.unit;
  for (const m of H.children) {
    m.material = shapeDrag && shapeDrag.handle === m ? handleHot : handleMat;
    if (m.userData.corner !== undefined) { m.position.copy(corners[m.userData.corner]); m.scale.setScalar(u); continue; }
    const side = SIDES[m.userData.side], centre = side.reduce((a, k) => a.add(corners[k]), new THREE.Vector3()).multiplyScalar(0.25);
    const out = centre.clone().sub(mid).normalize();
    m.position.copy(centre).addScaledVector(out, 2.2 * u); m.scale.setScalar(u);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), out);  // the cone points out of its side
  }
  wake();
}
function rayAt(e) {
  const r = renderer.domElement.getBoundingClientRect();
  const v = new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
  const rc = new THREE.Raycaster(); rc.setFromCamera(v, camera); return rc;
}
// a drag on a handle goes before the camera and the move tool (captured on the way down to the canvas)
view.addEventListener("pointerdown", e => {
  if (!EDIT.handles || !EDIT.handles.visible || e.button !== 0 || e.target.closest?.("#toolwin, .vcard")) return;
  const hit = rayAt(e).intersectObjects(EDIT.handles.children, false)[0]; if (!hit) return;
  e.stopPropagation(); e.preventDefault(); controls.enabled = false; view.setPointerCapture(e.pointerId);
  const c = EDIT.cubes[EDIT.active], start = cornersOf(c); c.rig.updateMatrixWorld(true);
  const toLocal = c.rig.matrixWorld.clone().invert();  // the rig's space: the model unposed
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), hit.point);
  let normal = null;
  if (hit.object.userData.side !== undefined) {
    const side = SIDES[hit.object.userData.side];
    normal = side.reduce((a, k) => a.add(start[k]), new THREE.Vector3()).multiplyScalar(0.25).sub(c.box.position).normalize();
  }
  shapeDrag = { handle: hit.object, c, start, toLocal, plane, from: hit.point.clone().applyMatrix4(toLocal), normal, free: e.shiftKey };
  updateHandles();
}, { capture: true });
view.addEventListener("pointermove", e => {
  if (!shapeDrag) return;
  e.stopPropagation();
  const p = rayAt(e).ray.intersectPlane(shapeDrag.plane, new THREE.Vector3()); if (!p) return;
  const d = p.applyMatrix4(shapeDrag.toLocal).sub(shapeDrag.from), corners = shapeDrag.start.map(v => v.clone());
  const h = shapeDrag.handle.userData;
  if (h.corner !== undefined && shapeDrag.free) corners[h.corner].add(d);  // Shift + a dot: that corner alone, anywhere
  else if (h.corner !== undefined) {  // a dot: stretched from that corner, the three sides that meet there move with it
    const signs = SIGNS[h.corner];
    for (let a = 0; a < 3; a++) {
      const hi = [], lo = [];
      SIGNS.forEach((s, k) => (s[a] > 0 ? hi : lo).push(k));
      const mid = idx => idx.reduce((v, k) => v.add(shapeDrag.start[k]), new THREE.Vector3()).multiplyScalar(0.25);
      const axis = mid(hi).sub(mid(lo)).normalize(), t = d.dot(axis);
      for (const k of (signs[a] > 0 ? hi : lo)) corners[k].addScaledVector(axis, t);
    }
  }
  else { const t = d.dot(shapeDrag.normal); for (const k of SIDES[h.side]) corners[k].addScaledVector(shapeDrag.normal, t); }  // an arrow: that side in or out
  setShape(shapeDrag.c, corners); updateHandles();
}, { capture: true });
for (const ev of ["pointerup", "pointercancel"]) view.addEventListener(ev, e => {
  if (!shapeDrag) return;
  e.stopPropagation(); shapeDrag = null; controls.enabled = true; updateHandles(); saveCube(EDIT.active);
}, { capture: true });

const cubeNow = c => { if (c.shaped) return { corners: cornersOf(c).map(v => v.toArray()) };  // shaped: its corners
  const r = c.box.rotation;
  return { centre: c.box.position.toArray(), size: c.box.scale.toArray().map(v => Math.max(Math.abs(v), 1e-3)), turn: [r.x * R2D, r.y * R2D, r.z * R2D], corners: null }; };
const maskNow = () => ({ use: $("#epuse").value, grow: +$("#epgrow").value, room: +$("#eproom").value });
function remember(r) { if (r && r.points) EDIT.key = EDIT.id + JSON.stringify(r.points.points.map(o => [o.box, o.centre])); }
async function saveCube(i, centre) {
  const c = EDIT.cubes[i]; if (!EDIT.id || !c) return;
  try { remember(await api("api/edit_box", { project: current, edit: EDIT.id, index: i, centre: centre || c.ball.position.toArray(), box: cubeNow(c) })); }
  catch (e) { alert(e.message); }
}
for (const b of document.querySelectorAll("[data-boxmode]")) b.onclick = () => {
  const c = EDIT.cubes[EDIT.active]; if (!c || PHASE.now !== "cube") return;
  EDIT.shaping = b.dataset.boxmode === "shape";
  if (!EDIT.shaping) EDIT.boxmode = b.dataset.boxmode;
  for (const o of document.querySelectorAll("[data-boxmode]")) o.classList.toggle("on", o === b);
  tools(); };
// ---- 3 Centre point by hand (Samy, Dec 7): grab a point and drag it over the model. It stays as deep under the surface
// as it was (the AI's point is in the middle of the part, not on its skin), and its cube (not shown yet) goes with it.
// A click on a point chooses it. P, then a click on the model: a point added there; X: the chosen one removed.
let pointDrag = null, dragEvent = null;
// a double click on the model: the view turns around that spot from now on (and zooms a step towards it), as Blender's
// "frame selected" on a point; on the empty floor: back to the whole model
view.addEventListener("dblclick", e => {
  if (e.target.closest?.("button, input, .vcard, #paintbar")) return;
  if (!$("#paintbar").hidden && !e.altKey) return;  // while painting a double click paints: Alt + double click there
  const meshes = []; parts.traverse(m => { if (m.isMesh && m.visible && !m.userData.paintOverlay) meshes.push(m); });
  const hit = rayAt(e).intersectObjects(meshes, false)[0];
  if (!hit) { fit(); wake(); return; }
  const shift = hit.point.clone().sub(controls.target);
  controls.target.add(shift); camera.position.add(shift);
  camera.position.lerp(controls.target, 0.35); controls.update(); wake();
});
function hostMeshes() { const out = []; EDIT.host.object.traverse(m => { if (m.isMesh && !m.userData.paintOverlay && !EDIT.group.getObjectById(m.id)) out.push(m); }); return out; }
function ballAt(e) { const hit = rayAt(e).intersectObjects(EDIT.cubes.map(c => c.ball), false)[0];
  return hit ? EDIT.cubes.findIndex(c => c.ball === hit.object) : -1; }
view.addEventListener("pointerdown", e => {
  if (PHASE.now !== "point" || !EDIT.host || e.button !== 0 || EDIT.adding || e.target.closest?.("#toolwin, .vcard")) return;
  const i = ballAt(e); if (i < 0) return;
  e.stopPropagation(); e.preventDefault(); controls.enabled = false; view.setPointerCapture(e.pointerId);
  activate(i);
  const c = EDIT.cubes[i], meshes = hostMeshes(), rc = rayAt(e);
  const ballWorld = c.ball.getWorldPosition(new THREE.Vector3()), surface = rc.intersectObjects(meshes, false)[0];
  const inset = surface ? Math.max(0, rc.ray.origin.distanceTo(ballWorld) - surface.distance) : 0;
  c.offset = c.ball.position.clone().sub(c.box.position);  // the cube may have been moved in 4 before
  pointDrag = { c, i, meshes, inset, from: c.ball.position.clone(), moved: false, at: [e.clientX, e.clientY] };
  view.classList.add("dragging");
}, { capture: true });
view.addEventListener("pointermove", e => {
  if (!pointDrag) {  // a hand over a point that can be grabbed
    if (PHASE.now === "point" && EDIT.host && !EDIT.adding && !e.buttons) view.classList.toggle("grab", ballAt(e) >= 0);
    return;
  }
  e.stopPropagation();
  const far = (ev, d) => Math.hypot(ev.clientX - d.at[0], ev.clientY - d.at[1]) > 3;
  if (!pointDrag.moved && !far(e, pointDrag)) return;  // a click chooses the point; only a real drag moves it
  if (dragEvent) { dragEvent = e; return; }  // a big model: one look along the ray per frame, not one per mouse move
  dragEvent = e;
  requestAnimationFrame(dragNow);
}, { capture: true });
function dragNow() {  // the point under the pointer's last place, as deep as it was
  const ev = dragEvent; dragEvent = null; if (!pointDrag || !ev) return;
  const rc = rayAt(ev), hit = rc.intersectObjects(pointDrag.meshes, false)[0]; if (!hit) return;
  const world = rc.ray.at(hit.distance + pointDrag.inset, new THREE.Vector3()), c = pointDrag.c;
  c.bind = bindOfHit(hit) || c.bind;  // on another part of the body: that part's bone
  const p = unposed(world, c.bind);
  c.ball.position.copy(p); c.box.position.copy(p).sub(c.offset);
  rigMatrix(c.bind, c.rig.matrix); c.rig.matrixWorldNeedsUpdate = true;
  pointDrag.moved = true; wake();
}
for (const ev of ["pointerup", "pointercancel"]) view.addEventListener(ev, e => {
  if (!pointDrag) return;
  e.stopPropagation();
  if (ev === "pointerup" && (pointDrag.moved || dragEvent)) { dragEvent = e; dragNow(); }  // where it was let go, not a frame behind
  const d = pointDrag; pointDrag = null; dragEvent = null; controls.enabled = true; view.classList.remove("dragging");
  if (d.moved) savePoint(d.i);
}, { capture: true });
async function savePoint(i) {  // only the point: the server moves its cube by as much
  const c = EDIT.cubes[i]; if (!EDIT.id || !c) return;
  try { remember(await api("api/edit_box", { project: current, edit: EDIT.id, index: i, centre: c.ball.position.toArray() })); refresh(); }
  catch (e) { alert(e.message); }
}
function adding(on) { EDIT.adding = !!on; view.classList.toggle("pointing", !!on); $("#epadd")?.classList.toggle("on", !!on); }
$("#epadd").onclick = () => adding(!EDIT.adding);
$("#epremove").onclick = async () => {
  if (PHASE.now !== "point" || EDIT.cubes.length < 2) return;
  try { await api("api/edit_point", { project: current, edit: EDIT.id, remove: EDIT.active });
        EDIT.active = Math.max(0, EDIT.active - 1); EDIT.key = ""; refresh(); }
  catch (e) { alert(e.message); }
};
// ---- 3 Paint the area (Samy, Dec 7): brushed on the model in three colours, instead of the AI's point. red: goes
// (the new thing is made there), yellow: may change around it, green: don't touch; unpainted stays too. The strokes
// are kept in the model's own space, unposed (as the points), and saved whole (paint.json); the server (brush.py)
// makes the cubes and the mask from them. Shown on the model as a colour over its own (a vertex attribute that
// follows the skin, so a pose takes the paint along).
const PAINT = { tool: "red", strokes: [], key: null, edit: null, stroke: null, metas: null, host: null, grid: null,
                cell: 0.01, gcell: 0.02, last: null, event: null, cursor: null };
const PAINT_CODE = { erase: 0, red: 1, yellow: 2, green: 3 };
const PAINT_HEX = { red: 0xee3a33, yellow: 0xf5cc33, green: 0x40c75a, erase: 0xdddddd };
// the paint is a see-through skin over the model: the same vertices (and bones), in plain colours, nothing else changed
// (a colour mixed into the model's own material hung the test browser's software renderer, Dec 7)
const PAINT_MAT = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.65, depthWrite: false,
                                                polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
const PAINT_RGB = { 1: [0.93, 0.23, 0.2], 2: [0.96, 0.8, 0.2], 3: [0.25, 0.78, 0.35] };
function paintSkin(m) {  // the overlay of mesh m: its own geometry sharing m's positions, normals, index and skin
  const g = new THREE.BufferGeometry();
  for (const k of ["position", "normal", "skinIndex", "skinWeight"]) if (m.geometry.attributes[k]) g.setAttribute(k, m.geometry.attributes[k]);
  if (m.geometry.index) g.setIndex(m.geometry.index);
  const col = new THREE.BufferAttribute(new Float32Array(m.geometry.attributes.position.count * 4), 4);
  g.setAttribute("color", col);
  const o = m.isSkinnedMesh ? new THREE.SkinnedMesh(g, PAINT_MAT) : new THREE.Mesh(g, PAINT_MAT);
  if (m.isSkinnedMesh) { o.bind(m.skeleton, m.bindMatrix); o.bindMode = m.bindMode; }
  o.position.copy(m.position); o.quaternion.copy(m.quaternion); o.scale.copy(m.scale);
  o.matrixAutoUpdate = m.matrixAutoUpdate; o.matrix.copy(m.matrix);
  o.renderOrder = 5; o.frustumCulled = false; o.userData.paintOverlay = true; o.raycast = () => {};
  m.parent.add(o);
  return col;
}
function paintPrep() {  // every vertex's place in the model's own space as it loads (unposed), and a grid to find them
  if (!EDIT.host) return false;
  if (PAINT.metas && PAINT.host === EDIT.host) return true;
  const host = EDIT.host; host.object.updateMatrixWorld(true);
  const inv = host.object.matrixWorld.clone().invert(), metas = [], lo = new THREE.Vector3(Infinity, Infinity, Infinity),
        hi = new THREE.Vector3(-Infinity, -Infinity, -Infinity), v = new THREE.Vector3(), t = new THREE.Vector3();
  host.object.traverse(m => {
    if (!m.isMesh || m.userData.paintOverlay || (EDIT.group && EDIT.group.getObjectById(m.id)) || !m.geometry?.attributes?.position) return;
    const pos = m.geometry.attributes.position, n = pos.count, rest = new Float32Array(n * 3);
    const si = m.geometry.attributes.skinIndex, sw = m.geometry.attributes.skinWeight;
    if (m.isSkinnedMesh && m.skeleton && m.userData.rest && si && sw) {
      const C = m.skeleton.bones.map((b, j) => m.userData.rest[j].clone().multiply(m.skeleton.boneInverses[j]).multiply(m.bindMatrix));
      for (let i = 0; i < n; i++) {
        v.set(0, 0, 0);
        for (let k = 0; k < 4; k++) { const w = sw.getComponent(i, k); if (w) v.addScaledVector(t.fromBufferAttribute(pos, i).applyMatrix4(C[si.getComponent(i, k)]), w); }
        rest[3 * i] = v.x; rest[3 * i + 1] = v.y; rest[3 * i + 2] = v.z;
      }
    } else {
      const M = inv.clone().multiply(m.matrixWorld);
      for (let i = 0; i < n; i++) { v.fromBufferAttribute(pos, i).applyMatrix4(M); rest[3 * i] = v.x; rest[3 * i + 1] = v.y; rest[3 * i + 2] = v.z; }
    }
    for (let i = 0; i < n; i++) { v.fromArray(rest, 3 * i); lo.min(v); hi.max(v); }
    metas.push({ m, rest, label: new Uint8Array(n), col: null });
  });
  if (!metas.length) return false;
  for (const meta of metas) meta.col = paintSkin(meta.m);
  PAINT.cell = Math.max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z) / 64;  // one voxel of TRELLIS.2's grid
  PAINT.gcell = PAINT.cell * 2;
  const grid = new Map(), g = PAINT.gcell;
  metas.forEach((meta, k) => { const r = meta.rest;
    for (let i = 0; i < meta.label.length; i++) {
      const key = cellKey(Math.floor(r[3 * i] / g), Math.floor(r[3 * i + 1] / g), Math.floor(r[3 * i + 2] / g));
      let list = grid.get(key); if (!list) grid.set(key, list = []); list.push(k, i);
    } });
  Object.assign(PAINT, { metas, host, grid, meshes: metas.map(o => o.m) });
  return true;
}
const cellKey = (x, y, z) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) | 0;
function dab(p, radius, code) {  // every vertex within radius of p (model space, unposed) gets the colour
  const g = PAINT.gcell, r2 = radius * radius, reach = Math.ceil(radius / g);
  const cx = Math.floor(p[0] / g), cy = Math.floor(p[1] / g), cz = Math.floor(p[2] / g);
  for (let x = cx - reach; x <= cx + reach; x++) for (let y = cy - reach; y <= cy + reach; y++) for (let z = cz - reach; z <= cz + reach; z++) {
    const list = PAINT.grid.get(cellKey(x, y, z)); if (!list) continue;
    for (let j = 0; j < list.length; j += 2) {
      const meta = PAINT.metas[list[j]], i = list[j + 1], r = meta.rest;
      const dx = r[3 * i] - p[0], dy = r[3 * i + 1] - p[1], dz = r[3 * i + 2] - p[2];
      if (dx * dx + dy * dy + dz * dz > r2) continue;
      meta.label[i] = code; const a = meta.col.array, c = PAINT_RGB[code];
      if (c) { a[4 * i] = c[0]; a[4 * i + 1] = c[1]; a[4 * i + 2] = c[2]; a[4 * i + 3] = 1; } else a[4 * i + 3] = 0;
      meta.col.needsUpdate = true;
    }
  }
}
function repaintAll() {  // every stroke again, in order (after an undo, a load, a clear)
  if (!PAINT.metas) return;
  for (const meta of PAINT.metas) { meta.label.fill(0); meta.col.array.fill(0); meta.col.needsUpdate = true; }
  for (const st of PAINT.strokes) for (const p of st.points) dab(p, st.radius, PAINT_CODE[st.colour]);
  wake();
}
async function loadPaint(edit) {  // the saved paint of this edit (paint.json), when it changed elsewhere
  const id = edit ? edit.id : null, key = (edit && edit.points && edit.points.paint_key) || "";
  if (PAINT.stroke || (PAINT.edit === id && PAINT.key === key && (!id || PAINT.host === EDIT.host))) return;
  PAINT.edit = id; PAINT.key = key;
  let strokes = [];
  const url = edit && edit.files && edit.files.paint_json;
  if (url && key) { try { strokes = (await (await fetch(url)).json()).strokes || []; } catch (e) { console.warn("the paint", e); } }
  if (PAINT.edit !== id || PAINT.key !== key) return;  // another came while loading
  PAINT.strokes = strokes;
  if (id && paintPrep()) repaintAll();
  else if (PAINT.metas) { PAINT.strokes = []; repaintAll(); }
  if (lastState) drawEditPanel(lastState);
}
const paintRadius = () => PAINT.cell * 0.6 * +$("#ptsize").value;
async function savePaint() {
  if (!EDIT.id) return;
  try { const r = await api("api/edit_paint", { project: current, edit: EDIT.id, strokes: PAINT.strokes });
        PAINT.key = (r.points && r.points.paint_key) || PAINT.key; refresh(); }
  catch (e) { alert(e.message); }
}
function paintTools() {  // the paint bar in the 3D view, the chosen brush lit
  const on = PHASE.now === "paint" && !(SIMPLE && spBusy((lastState?.edits || []).at(-1)));  // not while it is being made
  $("#paintbar").hidden = !on;
  $("#ptinstead").hidden = PHASE.now !== "point";
  for (const b of document.querySelectorAll(".pt")) b.classList.toggle("on", b.dataset.tool === PAINT.tool);
  $("#ptundo").disabled = !on || !PAINT.strokes.length;
  $("#ptclear").disabled = !on || !PAINT.strokes.length;
  const last = (lastState && (lastState.edits || []).find(e => e.id === EDIT.id)) || null;
  $("#ptai").hidden = !(last && last.ai_part);
  view.classList.toggle("painting", on);
  if (!on && PAINT.cursor) PAINT.cursor.visible = false;
}
for (const b of document.querySelectorAll(".pt")) b.onclick = () => { PAINT.tool = b.dataset.tool; paintTools(); };
$("#ptsize").addEventListener("input", () => { if (PAINT.cursor && PAINT.cursor.visible) PAINT.cursor.scale.setScalar(paintRadius() * worldScale()); wake(); });
$("#ptundo").onclick = () => { if (!PAINT.strokes.length) return; PAINT.strokes.pop(); repaintAll(); paintTools(); savePaint(); };
$("#ptclear").onclick = () => { if (!PAINT.strokes.length || !confirm("Take all the paint off?")) return; PAINT.strokes = []; repaintAll(); paintTools(); savePaint(); };
$("#ptai").onclick = async () => {
  try { const r = await api("api/edit_paint", { project: current, edit: EDIT.id, ai: true }); PAINT.key = null; await refresh(); }
  catch (e) { alert(e.message); }
};
$("#ptswitch").onclick = async () => {  // an AI-found edit painted by hand instead: its find red to start
  try { await api("api/edit_paint", { project: current, edit: EDIT.id, ai: true }); PAINT.key = null; await refresh(); }
  catch (e) {  // nothing found: an empty paint, by hand
    try { await api("api/edit_paint", { project: current, edit: EDIT.id, strokes: [] }); PAINT.key = null; await refresh(); }
    catch (e2) { alert(e2.message); } }
};
const worldScale = () => { const s = new THREE.Vector3(); EDIT.host.object.getWorldScale(s); return s.x || 1; };
function paintCursor(hit) {  // a ring on the surface where the brush is, its colour and size
  if (!PAINT.cursor) {
    PAINT.cursor = new THREE.Mesh(new THREE.RingGeometry(0.86, 1, 40),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95, depthTest: false, side: THREE.DoubleSide }));
    PAINT.cursor.renderOrder = 30; scene.add(PAINT.cursor);
  }
  const c = PAINT.cursor; c.visible = !!hit; if (!hit) return wake();
  c.material.color.setHex(PAINT_HEX[PAINT.tool]);
  const n = hit.face ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld) : camera.getWorldDirection(new THREE.Vector3()).negate();
  c.position.copy(hit.point).addScaledVector(n, PAINT.cell * worldScale() * 0.05);
  c.lookAt(c.position.clone().add(n)); c.scale.setScalar(paintRadius() * worldScale()); wake();
}
function paintAt(hit) {  // one dab of the stroke where the pointer is (and between, when the pointer jumped)
  const st = PAINT.stroke, p = unposed(hit.point, bindOfHit(hit)), r = st.radius;
  if (PAINT.last) {
    const d = p.distanceTo(PAINT.last); if (d < r * 0.35) return;
    const steps = Math.min(40, Math.floor(d / (r * 0.5)));
    for (let k = 1; k < steps; k++) { const q = PAINT.last.clone().lerp(p, k / steps).toArray().map(x => +x.toFixed(5)); st.points.push(q); dab(q, r, PAINT_CODE[st.colour]); }
  }
  const q = p.toArray().map(x => +x.toFixed(5)); st.points.push(q); dab(q, r, PAINT_CODE[st.colour]);
  PAINT.last = p; wake();
}
view.addEventListener("pointerdown", e => {
  if (e.target.closest?.("#toolwin, .vcard, #walkhint")) return;  // a press on a window, not on the model
  if (PHASE.now !== "paint" || !EDIT.host || e.button !== 0 || e.altKey || $("#paintbar").hidden || !paintPrep()) return;
  const hit = rayAt(e).intersectObjects(PAINT.meshes, false)[0]; if (!hit) return;  // off the model: the view turns
  e.stopPropagation(); e.preventDefault(); controls.enabled = false; view.setPointerCapture(e.pointerId);
  PAINT.stroke = { colour: PAINT.tool, radius: +paintRadius().toFixed(6), points: [] }; PAINT.last = null;
  paintAt(hit);
}, { capture: true });
view.addEventListener("pointermove", e => {
  if (PHASE.now !== "paint" || !EDIT.host) return;
  if (PAINT.event) { PAINT.event = e; return; }  // one look along the ray per frame
  PAINT.event = e;
  requestAnimationFrame(() => {
    const ev = PAINT.event; PAINT.event = null; if (!ev || !paintPrep()) return;
    const hit = ev.altKey ? null : rayAt(ev).intersectObjects(PAINT.meshes, false)[0];
    paintCursor(hit && !(ev.buttons && !PAINT.stroke) ? hit : null);
    if (PAINT.stroke && hit) paintAt(hit);
  });
  if (PAINT.stroke) e.stopPropagation();
}, { capture: true });
for (const ev of ["pointerup", "pointercancel"]) view.addEventListener(ev, e => {
  if (!PAINT.stroke) return;
  e.stopPropagation(); controls.enabled = true;
  const st = PAINT.stroke; PAINT.stroke = null; PAINT.last = null;
  if (st.points.length) { PAINT.strokes.push(st); paintTools(); if (lastState) drawEditPanel(lastState); savePaint(); }
}, { capture: true });
view.addEventListener("pointerleave", () => { if (PAINT.cursor) { PAINT.cursor.visible = false; wake(); } });
// ---- the icons' hotkeys (Samy, Dec 2): each icon has its key in its corner; they work while the pointer is over
// the node that holds the 3D view (3, or 4 once the points are confirmed) or that node has the whole window, never
// while typing; the part-move keys (W E R) and the pose keys (Tab, R, X Y Z) win while those are on
let overNode = null;
document.addEventListener("pointerover", e => { overNode = e.target.closest?.(".node") || null; });
// ---- THE SIMPLE PANEL (Samy, Dec 7, as in the video): paint on the model, say how it changes, Make. A draft edit holds
// the paint (made as soon as a model is open); Make runs the whole chain (api/edit_start); the result loops back as the
// model of the next draft, and the history starts a draft from any earlier step.
let SIMPLE = store.get("studio.simple") !== "0", spRef = null, spDrafting = null, spOpen = null, spShown = "", spWant = null, spAsked = null;
$("#view").append($("#paintbar"));  // the brushes live in the 3D view, beside the model: never folded away with a card
// ---- the tools in one window of their own on the 3D view (Samy, Dec 12): the brushes, the view's buttons and how to
// use them; dragged by its title anywhere on the view, folded with its button or T, its place and fold remembered
const toolwin = h("section", { id: "toolwin", "aria-label": "Tools" },
  h("header", { class: "tw-head", title: "Drag to move the tools" },
    h("b", {}, "Tools"),
    h("button", { type: "button", id: "twfold", class: "tw-fold", "data-key": "T", "aria-label": "Fold or open the tools (T)", title: "Fold or open the tools (T)" }, "–")),
  h("div", { class: "tw-body" }));
$("#view").append(toolwin);
toolwin.querySelector(".tw-body").append($("#paintbar"), document.querySelector("#view .vtop"),
  h("details", { class: "usage" }, h("summary", {}, "How to use"),
    h("p", {}, h("b", {}, "Paint"), " on the model: ", h("kbd", {}, "X"), " red, what goes · ", h("kbd", {}, "Y"), " yellow, may change around it · ",
      h("kbd", {}, "G"), " green, must stay · ", h("kbd", {}, "E"), " eraser · ", h("kbd", {}, "["), h("kbd", {}, "]"), " brush size · ", h("kbd", {}, "U"), " undo."),
    h("p", {}, h("b", {}, "Look"), ": drag beside the model (or Alt + drag) to turn · wheel zooms to the mouse · double click a spot to turn around it · ",
      h("kbd", {}, "."), " fit · ", h("kbd", {}, "F"), " full screen."),
    h("p", {}, h("b", {}, "Walk"), ": ", h("kbd", {}, "V"), ", then W A S D, Q / E down and up, Shift faster; the arrows always walk."),
    h("p", {}, h("b", {}, "Turn"), ": ", h("kbd", {}, "R"), " turns the model slowly around; R, Esc or a click stops it."),
    h("p", {}, h("b", {}, "Light"), ": the view shows light copies, so it stays smooth; ", h("kbd", {}, "D"), " full detail (slower)."),
    h("p", {}, h("kbd", {}, "?"), " lists every key · ", h("kbd", {}, "T"), " folds this window · drag its title to move it.")));
function toolwinPlace(x, y) {  // inside the view, whatever its size
  const v = view.getBoundingClientRect(), w = toolwin.offsetWidth, ht = toolwin.querySelector(".tw-head").offsetHeight;
  x = Math.max(4, Math.min(x, v.width - w - 4)); y = Math.max(4, Math.min(y, v.height - ht - 4));
  toolwin.style.left = x + "px"; toolwin.style.top = y + "px"; return [x, y];
}
{
  let saved = null; try { saved = JSON.parse(store.get("studio.toolwin") || "null"); } catch {}
  if (saved?.folded) toolwin.classList.add("folded");
  $("#twfold").textContent = toolwin.classList.contains("folded") ? "+" : "–";
  requestAnimationFrame(() => toolwinPlace(saved?.x ?? 10, saved?.y ?? 10));
  new ResizeObserver(() => toolwinPlace(parseFloat(toolwin.style.left) || 10, parseFloat(toolwin.style.top) || 10)).observe(view);
  const keep = () => store.set("studio.toolwin", JSON.stringify({ x: parseFloat(toolwin.style.left), y: parseFloat(toolwin.style.top),
                                                                     folded: toolwin.classList.contains("folded") }));
  $("#twfold").onclick = () => { const f = toolwin.classList.toggle("folded"); $("#twfold").textContent = f ? "+" : "–"; keep(); };
  let grab = null;
  toolwin.querySelector(".tw-head").addEventListener("pointerdown", e => {
    if (e.target.closest("button")) return;
    grab = [e.clientX - toolwin.offsetLeft, e.clientY - toolwin.offsetTop]; e.currentTarget.setPointerCapture(e.pointerId);
    toolwin.classList.add("moving"); e.preventDefault();
  });
  toolwin.querySelector(".tw-head").addEventListener("pointermove", e => { if (grab) toolwinPlace(e.clientX - grab[0], e.clientY - grab[1]); });
  for (const ev of ["pointerup", "pointercancel"]) toolwin.querySelector(".tw-head").addEventListener(ev, () => {
    if (grab) { grab = null; toolwin.classList.remove("moving"); keep(); } });
  // a press on the window is never a brush stroke, a look around or a click on the model under it
  for (const ev of ["pointerdown", "dblclick", "wheel"]) toolwin.addEventListener(ev, e => e.stopPropagation());
}
function setSimple(on) {
  SIMPLE = on; store.set("studio.simple", on ? "1" : "0");
  document.body.classList.toggle("simple", on);
  $("#simple").hidden = !on; $("#stage").hidden = on;
  $("#modeswitch").textContent = on ? "Nodes" : "Simple"; $("#fitall").hidden = on;
  $("#modeswitch").title = on ? "Every step as nodes (cube, six faces, mask: each checked by hand)" : "The simple panel: paint, say it, Make";
  if (!on) { for (const id in loaded) loaded[id].on = true; spShown = ""; spWant = null; arrange(); }  // the nodes show every model
  if (lastState) drawEditPanel(lastState); else homeView();
  setTimeout(() => { resize(); wake(); window.studio?.layout(); }, 30);
}
$("#modeswitch").onclick = () => setSimple(!SIMPLE);
$("#sp-ref").onclick = () => $("#sp-reffile").click();
const SP_MAX_REF = 5;  // as in the video (Reference 0/5); one of them may be a 3D model
function spRefShow() {
  const list = spRef || [];
  $("#sp-ref").textContent = `Reference ${list.length}/${SP_MAX_REF}: ` + (list.length < SP_MAX_REF ? "add picture or .glb…" : "full");
  $("#sp-ref").disabled = list.length >= SP_MAX_REF;
  $("#sp-refname").textContent = list.map(f => f.name).join(", ");
  $("#sp-refx").hidden = !list.length;
}
$("#sp-reffile").onchange = () => {
  const have = spRef || [], add = [...$("#sp-reffile").files], room = SP_MAX_REF - have.length;
  spRef = have.concat(add.slice(0, room)); $("#sp-reffile").value = "";
  if (add.length > room) $("#sp-say").textContent = `At most ${SP_MAX_REF} references: ${add.length - room} left out.`;
  spRefShow();
};
$("#sp-refx").onclick = () => { spRef = null; $("#sp-reffile").value = ""; spRefShow(); };
$("#sp-prompt").addEventListener("input", () => lastState && drawSimple(lastState));
const spPainted = () => PAINT.strokes.some(st => st.colour === "red" || st.colour === "yellow");
async function spDecide(e, keep) {  // Keep it / Try again: your choice is saved, then a draft to paint the next change on
  try {
    await api("api/edit_decide", { project: current, edit: e.id, keep });
    spShown = ""; await spDraft(keep ? null : (e.from && e.from !== "newest" ? e.from : null));
    toast(keep ? "Kept: it is the model now. Paint the next change on it (the history goes back to any step)."
               : "Not kept: back to the model before it. Paint and say it again.");
  } catch (err) { toast(err.message); }
}
async function spDraft(from) {  // a draft to paint on: from an earlier step (its id, or "base"), else the newest result
  if (spDrafting === current) return; spDrafting = current;
  try { await api("api/edit_draft", { project: current, from: from || null }); PAINT.key = null; await refresh(); }
  catch (e) { $("#sp-say").textContent = e.message; }
  spDrafting = null;
}
$("#sp-make").onclick = async () => {
  const last = (lastState?.edits || []).at(-1); if (!last || !(last.draft || last.simple)) return;
  $("#sp-make").disabled = true; document.body.classList.add("sending");
  try {
    const picture = spRef?.length ? await Promise.all(spRef.map(async f => ({ name: f.name, data: await readAs(f) }))) : null;
    const kind = ($("#sp-kind").querySelector("input[name=spkind]:checked") || {}).value || null;
    await api("api/edit_start", { project: current, edit: last.id, prompt: $("#sp-prompt").value, picture, kind });
    toast("Started: the AI reads your prompt and paints the target (a few minutes). You check it before VoxHammer runs.");
    await refresh();
  } catch (e) { alert(e.message); }
  document.body.classList.remove("sending"); $("#sp-make").disabled = false;
};
// the before and the target, both cut to where they differ (with room around): the change, big enough to judge
async function spCrop(urlA, urlB, ca, cb) {
  const load = u => new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = u; });
  try {
    const [A, B] = await Promise.all([load(urlA), load(urlB)]);
    const W = 256, H = Math.round(256 * A.height / A.width), px = im => { const c = document.createElement("canvas"); c.width = W; c.height = H;
      const g = c.getContext("2d"); g.drawImage(im, 0, 0, W, H); return g.getImageData(0, 0, W, H).data; };
    // the picture model shades the whole body a little differently: the change is where the difference is densest.
    // A 32 x 32 grid of summed differences; from its strongest cell, the cells around it with a third of that or more
    const a = px(A), b = px(B), G = 32, cw = W / G, ch = H / G, cell = new Float32Array(G * G);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = 4 * (y * W + x);
      const d = Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
      if (d > 45) cell[Math.min(G - 1, Math.floor(y / ch)) * G + Math.min(G - 1, Math.floor(x / cw))] += d; }
    let best = 0; for (let j = 1; j < cell.length; j++) if (cell[j] > cell[best]) best = j;
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    if (cell[best] > 0) {
      const seen = new Uint8Array(G * G), todo = [best]; seen[best] = 1;
      while (todo.length) { const j = todo.pop(), gx = j % G, gy = (j - gx) / G;
        x0 = Math.min(x0, gx * cw); y0 = Math.min(y0, gy * ch); x1 = Math.max(x1, (gx + 1) * cw); y1 = Math.max(y1, (gy + 1) * ch);
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) {
          const nx = gx + dx, ny = gy + dy, k2 = ny * G + nx;
          if (nx >= 0 && ny >= 0 && nx < G && ny < G && !seen[k2] && cell[k2] > cell[best] / 3) { seen[k2] = 1; todo.push(k2); } } }
    }
    if (x1 < 0) { x0 = 0; y0 = 0; x1 = W - 1; y1 = H - 1; }
    const side = Math.max(x1 - x0, y1 - y0, 24) * 1.5, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, k = A.width / W;
    const sx = Math.max(0, Math.min(W - side, cx - side / 2)) * k, sy = Math.max(0, Math.min(H - side, cy - side / 2)) * k, ss = Math.min(side * k, A.width);
    for (const [c, im] of [[ca, A], [cb, B]]) { c.width = c.height = 320; c.getContext("2d").drawImage(im, sx, sy, ss, ss, 0, 0, 320, 320); }
  } catch (e) { console.warn("the target pictures", e); }
}
$("#sp-go").onclick = async () => {
  const last = (lastState?.edits || []).at(-1); if (!last) return;
  $("#sp-go").disabled = true;
  try { await api("api/edit_go", { project: current, edit: last.id }); await refresh(); } catch (e) { alert(e.message); }
  $("#sp-go").disabled = false;
};
$("#sp-back").onclick = async () => {  // back to painting: every step after the paint taken back
  const last = (lastState?.edits || []).at(-1); if (!last) return;
  try { await api("api/edit_confirm", { project: current, edit: last.id, step: "points", on: false }); PAINT.key = null; await refresh(); }
  catch (e) { alert(e.message); }
};
const SP_JOB = { points: "Reading your prompt and painting the expected photo", mask: "Making the mask from your paint",
                 faces: "Painting the six faces", null: "VoxHammer is making it new" };
const spKept = e => !!e.result && (e.result.kept !== undefined ? e.result.kept : !!e.result.accepted && !e.result.await_user);
const spBusy = e => !!e && (!!e.job || ["finding", "facing", "masking", "working"].includes(e.stage));
function drawSimple(st) {
  if (!SIMPLE) return;
  const ready = !!st.ready, all = st.edits || [], last = all.at(-1);
  $("#sp-name").textContent = current || "";
  const made = all.filter(e => e.result && e.result.model);
  // the loop: no draft open and nothing being made: a draft from the newest result (or the model)
  const busy = spBusy(last);
  // a result waits for you (Samy, Dec 12): the judges only advise, you keep it or try again; an older result the
  // judges did not take over waits too
  const res = last && last.result;
  const stuck = !!(last && last.stage === "done" && res && res.model && res.kept === undefined && (res.await_user || !res.accepted));
  if (stuck && !st.parts["03_try"] && spAsked !== current + last.id) {  // to look at it, it is beside the model
    spAsked = current + last.id; api("api/edit_show", { project: current, edit: last.id }).catch(() => {});
  }
  if (ready && !st.importing && !busy && !stuck && (!last || last.stage === "done" || (!last.draft && !last.simple)) && !spDrafting) spDraft();
  const open = last && (last.draft || last.simple) && last.stage !== "done" ? last : null;
  if (open && open.id !== spOpen) {  // a new draft: a clean prompt and no reference
    spOpen = open.id;
    if (open.draft) { $("#sp-prompt").value = ""; $("#sp-refx").onclick(); }
  }
  const from = open && open.from && open.from !== "newest" ? (open.from === "base" ? "the model as uploaded" : `step ${open.from.slice(0, 2)}`) : null;
  $("#sp-from").textContent = st.importing ? " · importing…" : from ? ` · editing on from ${from}` : made.length ? ` · ${made.length} edit${made.length > 1 ? "s" : ""} so far` : "";
  // the target to look at before VoxHammer (Samy, Dec 7): the mask made, the pictures it is made towards
  const target = !!open && !busy && !!(open.points?.confirmed?.mask) && open.mask_fresh;
  $("#sp-target").hidden = !target;
  if (target) {
    const pj = open.prompt_judge || {}, f = open.files || {};
    $("#sp-understood").replaceChildren("The AI understood: ", h("b", {}, `${pj.find || "the painted area"} → ${open.simple ? open.change : pj.new || open.change}`),
      ` (${pj.kind === "add" ? "added onto it" : "replaced"}). Is this what you want?`);
    const key = [f.before_png, f.after_seed1_png, f.before_side_png, f.after_side_seed1_png].join();
    if ($("#sp-pics").dataset.key !== key) {
      $("#sp-pics").dataset.key = key;
      const pairs = [["before_png", "after_seed1_png", "front"], ["before_side_png", "after_side_seed1_png", "side"]].filter(([a, b]) => f[a] && f[b]);
      $("#sp-pics").replaceChildren(...pairs.flatMap(([a, b, side]) => {
        const now = h("canvas", { "aria-label": `now, ${side}` }), then = h("canvas", { "aria-label": `target, ${side}` });
        spCrop(f[a], f[b], now, then);
        return [h("figure", {}, h("a", { href: f[a], target: "_blank", title: "The whole picture" }, now), h("figcaption", {}, `now, ${side}`)),
                h("figure", {}, h("a", { href: f[b], target: "_blank", title: "The whole picture" }, then), h("figcaption", {}, `target, ${side}`))];
      }));
    }
  }
  $("#sp-make").closest(".row").hidden = target;
  const painted = spPainted(), prompt = $("#sp-prompt").value.trim();
  const canMake = !!open && !busy && PHASE.now === "paint" && painted && !!prompt;
  for (const el of $("#sp-change").querySelectorAll("textarea, input, button")) if (el.id !== "sp-make") el.disabled = !open || busy;
  $("#sp-make").disabled = !canMake;
  $("#sp-why").textContent = !ready ? "" : busy ? "" : !open ? "" : !painted ? "Paint the area first (X red)" : !prompt ? "Say how it should change" : "";
  if (open && open.simple && !$("#sp-prompt").value && open.change) $("#sp-prompt").value = open.change;
  $("#sp-hint").replaceChildren(...(!ready ? [st.importing ? "Your model is being imported…" : "No model yet: upload one with ", ...(st.importing ? [] : [h("b", {}, "+ New"), "."])]
    : busy ? [h("b", {}, SP_JOB[last.job ? String(last.job.until) : "null"] || "Working"), ` for: ${last.change || last.part}. The chat says each step.`]
    : target ? [h("b", {}, "Check the target"), " before VoxHammer makes it: the pictures below show how it should look."]
    : stuck ? [h("b", {}, "Done: look at it beside the model. "), "The judges advise ", h("b", {}, res.accepted ? "keeping it" : "trying again"),
               ` (${res.say}). You decide: `, h("br"),
               h("button", { type: "button", class: res.accepted ? "run" : "", title: "It becomes the model the next change starts from", onclick: () => spDecide(last, true) }, "Keep it"), " ",
               h("button", { type: "button", class: res.accepted ? "" : "run", title: "Back to the model before it: paint and say it again", onclick: () => spDecide(last, false) }, "Try again")]
    : ["Paint on the model: ", h("b", { class: "c-red" }, "red"), " what goes (X), ", h("b", { class: "c-yellow" }, "yellow"), " what may change around it (Y), ",
       h("b", { class: "c-green" }, "green"), " what must stay (G). Drag next to the model or hold Alt to turn it. Then say how it changes."]));
  const pj = last && last.prompt_judge;
  $("#sp-say").textContent = open && !busy && pj && pj.verdict === "ask" ? `The AI asks: ${pj.question || pj.say}` : "";
  // the 3D view: only the model being painted; a result not taken over beside the model it was made from (before |
  // after, side by side), to look at before choosing
  const hostId = e => String(e?.model || "").startsWith("edits/") ? "02_character" : "01_base_body";
  const want = stuck ? [hostId(last), "03_try"] : open ? [hostId(open)] : null;
  // Set only when what should be seen changes (another edit, a result arriving, a wanted model loaded), never on every
  // refresh: it used to be forced each second, so a model shown or hidden by hand flipped back, and each flip re-fitted
  // the camera (Samy, Dec 11: "showing / not showing the models is glitching"). Until a wanted model is there, the
  // view stays as it is (its loading bar shows).
  if (want && want.some(id => loaded[id])) {
    const key = want.join() + "|" + want.filter(id => loaded[id]).join();
    if (spShown !== key) {
      spShown = key; spWant = want; sideBySide = true; chosenLayout = true;
      for (const id in loaded) loaded[id].on = want.includes(id);
      layoutIs(); arrange(); legend(); fit(); setTimeout(() => { fit(); wake(); }, 250); wake();
    }
  }
  // the history: the model, then every made step; click one to edit on from it
  const steps = [{ id: "base", label: "The model", sub: "as uploaded", ok: true }]
    .concat(made.map(e => { const r = e.result;
      return { id: e.id, label: e.change || e.part, ok: spKept(e), pic: r.check,
               sub: r.kept === true ? "kept" : r.kept === false ? "not kept" : r.await_user ? "waiting for you" : r.accepted ? "taken over" : "not taken over" }; }));
  const at = open ? (open.from && open.from !== "newest" ? open.from : (made.filter(spKept).at(-1) || { id: "base" }).id) : null;
  $("#sp-hist").replaceChildren(...steps.map((s, i) => h("li", { class: (s.id === at ? "at " : "") + (s.ok ? "" : "bad") },
    h("button", { type: "button", ...(busy ? { disabled: "" } : {}), title: s.id === at ? "You are editing on from this step" : "Edit on from this step",
                  onclick: () => { if (s.id !== at && (!painted || confirm("Start from this step? The paint you made is dropped."))) spDraft(s.id); } },
      h("span", { class: "n" }, i ? String(i) : "0"), h("b", {}, s.label), h("small", {}, s.sub)))));
}
const usable = b => b && !b.disabled && !b.closest("[hidden]");
const press = sel => { const all = typeof sel === "string" ? document.querySelectorAll(sel) : [sel];
  for (const b of all) if (usable(b)) { b.click(); return true; } return false; };
const KEYS = { p: "#epadd", x: "#epremove, #pt-red", delete: "#epremove", g: "[data-boxmode=translate], #pt-green", s: "[data-boxmode=scale]",
               r: "[data-boxmode=rotate], #spin", e: "[data-boxmode=shape], #pt-erase", a: "#epreset, #epcubereset, #ptai",
               y: "#pt-yellow", u: "#ptundo", b: "#ptswitch", ",": "#epgear",
               n: "#epother", c: "#epconfirm", h: "#epfold", l: "#layout", o: "#one", k: "#bones", ".": "#fit",
               f: "#viewfull", "?": "#keyshelp", m: "#sp-make", v: "#walk", t: "#twfold", d: "#detail" };
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  const home = view.closest(".node");
  if (!SIMPLE && !(overNode && overNode === home) && !home?.classList.contains("full") && document.fullscreenElement !== view) return;
  if (selected || POSE.turn) return;
  const k = e.key.toLowerCase();
  if (e.altKey) { if (k === "r" && press("#posereset")) e.preventDefault(); return; }
  if (POSE.mode && ["r", "tab", "x", "y", "z"].includes(k)) return;
  if (k === "escape" && SPIN.on) spin(false);
  if (k === "escape") { $("#epsettings").hidden = true; $("#keys").hidden = true; adding(false); return; }
  if (/^[1-9]$/.test(k)) { if (press($("#epcubes").children[+k - 1])) e.preventDefault(); return; }
  if (PHASE.now === "paint" && (k === "[" || k === "]")) { const r = $("#ptsize"); r.value = +r.value + (k === "]" ? 1 : -1); r.dispatchEvent(new Event("input")); e.preventDefault(); return; }
  if (KEYS[k] && press(KEYS[k])) e.preventDefault();
});
$("#epgear").onclick = () => { $("#epsettings").hidden = !$("#epsettings").hidden; $("#epgear").classList.toggle("on", !$("#epsettings").hidden); };
$("#epfold").onclick = () => { const f = $("#epcard").classList.toggle("folded"); $("#epfold").innerHTML = f ? "&#43;" : "&#8211;";
  $("#epfold").title = (f ? "Show the text" : "Fold the text") + " (H)"; };
// the 3D view alone on the whole monitor, the browser's real full screen (Samy, Dec 2): every icon, the card and the
// poses are inside it; F, the icon again or the browser's Esc: back
$("#viewfull").onclick = () => {
  if (document.fullscreenElement === view) document.exitFullscreen().catch(() => {});
  else view.requestFullscreen?.().catch(e => alert("The browser did not allow full screen: " + e.message));
};
document.addEventListener("fullscreenchange", () => {
  const on = document.fullscreenElement === view;
  $("#viewfull").classList.toggle("on", on);
  $("#viewfull").title = (on ? "Leave the full screen" : "The 3D view on the whole screen") + " (F)";
  setTimeout(() => { resize(); wake(); }, 50);
});
$("#keyshelp").onclick = () => {
  const box = $("#keys"); box.hidden = !box.hidden; $("#keyshelp").classList.toggle("on", !box.hidden);
  if (box.hidden) return;
  const rows = [...view.querySelectorAll("[data-key]")].filter(b => !b.closest("[hidden]"))
    .map(b => [b.dataset.key, b.getAttribute("aria-label") || b.title.replace(/ \(.*\)$/, "")]);
  if (PHASE.now === "point") rows.unshift(["Drag", "Grab a point and drag it over the model"]);
  rows.push(["1–9", PHASE.now === "point" ? "Choose a point" : "Choose a cube"], ["H", "Fold the AI's text"],
            ["Esc", "Close a card; stop adding; leave the whole window"],
            ["Tab", "Pose mode (a joint chosen)"], ["R", "In pose mode: turn the joint; X/Y/Z: that axis"],
            ["← ↑ → ↓", "Walk: always (PgUp / PgDn: up, down; Shift: faster)"],
            ["W A S D, Q E", "In walk mode (V): walk, down, up; drag beside the model: look around"]);
  box.replaceChildren(h("b", {}, "Hotkeys (pointer over the 3D view)"),
    h("table", {}, ...rows.map(([k, t]) => h("tr", {}, h("td", {}, k), h("td", {}, t)))));
};
// ---- walk (Samy, Dec 10): move through and around the model, as in a game, to reach the spot to paint.
// The arrows (and PgUp/PgDn) always walk; V turns walk mode on: W A S D walk, Q/E down/up, a drag beside the model looks
// around from where you stand, the wheel walks forward/back, Shift is 3x faster. A drag on the model still paints.
// The camera and the point it turns around move together, so leaving walk mode the view turns around what is in front.
const WALK = { on: false, held: new Set(), last: 0, look: null, speed: 1, fast: false };
const WALK_KEYS = { w: "f", arrowup: "f", s: "b", arrowdown: "b", a: "l", arrowleft: "l", d: "r", arrowright: "r",
                    q: "dn", e: "up", pagedown: "dn", pageup: "up" };
const walkFwd = new THREE.Vector3(), walkSide = new THREE.Vector3(), walkMove = new THREE.Vector3();
function viewActive() { const home = view.closest(".node");
  return SIMPLE || (overNode && overNode === home) || home?.classList.contains("full") || document.fullscreenElement === view; }
function walkSpeed() {  // a model-sized pace: across the whole model in about 3 seconds
  const box = new THREE.Box3().setFromObject(parts);
  return box.isEmpty() ? 0.4 : Math.max(0.05, box.getSize(new THREE.Vector3()).length()) / 3; }
function setWalk(on) {
  WALK.on = on; WALK.held.clear(); WALK.look = null;
  controls.enableRotate = controls.enablePan = controls.enableZoom = !on;
  $("#walk").classList.toggle("on", on); $("#walkhint").hidden = !on; view.classList.toggle("walking", on); wake();
}
$("#walk").onclick = () => { if (!WALK.on && SPIN.on) $("#spin").click(); setWalk(!WALK.on); };
addEventListener("keydown", e => {
  WALK.fast = e.shiftKey;
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  if (!viewActive() || selected || POSE.turn) return;
  const k = e.key.toLowerCase();
  if (WALK.on && k === "escape") { setWalk(false); e.stopImmediatePropagation(); e.preventDefault(); return; }
  const dir = WALK_KEYS[k];
  if (!dir || (!WALK.on && !/^(arrow|page)/.test(k))) return;
  e.stopImmediatePropagation(); e.preventDefault();  // in walk mode W A S D Q E walk instead of choosing their tools
  if (!WALK.held.size) { WALK.last = performance.now(); WALK.speed = walkSpeed(); }
  WALK.held.add(dir); wake();
}, { capture: true });
addEventListener("keyup", e => { WALK.fast = e.shiftKey; const d = WALK_KEYS[e.key.toLowerCase()]; if (d) WALK.held.delete(d); });
addEventListener("blur", () => WALK.held.clear());
function walkStep(now) {  // called each frame: a step along where the camera looks (so you can walk up to a head)
  if (!WALK.held.size) return;
  const dt = Math.min(0.1, (now - WALK.last) / 1000); WALK.last = now;
  camera.getWorldDirection(walkFwd); walkSide.crossVectors(walkFwd, camera.up).normalize();
  const H = WALK.held; walkMove.set(0, 0, 0);
  if (H.has("f")) walkMove.add(walkFwd); if (H.has("b")) walkMove.sub(walkFwd);
  if (H.has("r")) walkMove.add(walkSide); if (H.has("l")) walkMove.sub(walkSide);
  if (H.has("up")) walkMove.y += 1; if (H.has("dn")) walkMove.y -= 1;
  if (walkMove.lengthSq()) {
    walkMove.normalize().multiplyScalar(WALK.speed * (WALK.fast ? 3 : 1) * dt);
    camera.position.add(walkMove); controls.target.add(walkMove);
  }
  wake();
}
view.addEventListener("pointerdown", e => {  // a drag the brush, a point or a cube did not take: look around
  if (!WALK.on || e.target !== renderer.domElement || PAINT.stroke) return;
  WALK.look = [e.clientX, e.clientY]; view.setPointerCapture(e.pointerId);
});
view.addEventListener("pointermove", e => {
  if (!WALK.look) return;
  if (!e.buttons) { WALK.look = null; return; }
  const dx = e.clientX - WALK.look[0], dy = e.clientY - WALK.look[1]; WALK.look = [e.clientX, e.clientY];
  const look = new THREE.Spherical().setFromVector3(controls.target.clone().sub(camera.position));
  look.theta += dx * 0.003; look.phi = Math.min(Math.PI - 0.05, Math.max(0.05, look.phi - dy * 0.003));  // grab the world: it follows the hand
  controls.target.copy(camera.position).add(new THREE.Vector3().setFromSpherical(look)); wake();
});
for (const ev of ["pointerup", "pointercancel"]) view.addEventListener(ev, () => { WALK.look = null; });
view.addEventListener("contextmenu", e => { if (WALK.on) e.preventDefault(); });
view.addEventListener("wheel", e => {  // in walk mode the wheel walks forward and back (it zooms otherwise)
  if (!WALK.on) return; e.preventDefault();
  camera.getWorldDirection(walkFwd);
  walkMove.copy(walkFwd).multiplyScalar(-Math.sign(e.deltaY) * walkSpeed() * 0.12 * (e.shiftKey ? 3 : 1));
  camera.position.add(walkMove); controls.target.add(walkMove); wake();
}, { passive: false });
const ray = new THREE.Raycaster(); let downAt = null;
renderer.domElement.addEventListener("pointerdown", e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", e => {
  if (!EDIT.host || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5 || gizmo.dragging) return;
  const r = renderer.domElement.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), camera);
  if (!EDIT.adding) {
    if (PHASE.now !== "cube") return;  // 3: a point is chosen by the pointer going down on it (it may be dragged)
    const hit = ray.intersectObjects(EDIT.cubes.filter(c => c.box.visible).map(c => c.box), false)[0];
    if (hit) activate(hit.object.userData.cube);
    return;
  }
  const hit = ray.intersectObjects(hostMeshes(), false)[0]; if (!hit) return;
  const p = unposed(hit.point, bindOfHit(hit));
  adding(false);
  api("api/edit_point", { project: current, edit: EDIT.id, add: p.toArray() })
    .then(r => { EDIT.active = r.points.points.length - 1; EDIT.key = ""; refresh(); }).catch(e => alert(e.message));
});
const plainBox = (b, shift = [0, 0, 0]) => ({  // a cube as the AI made it, moved by `shift`
  centre: b.centre.map((v, k) => v + shift[k]), size: b.size, turn: b.turn || [0, 0, 0],
  corners: b.corners ? b.corners.map(c => c.map((v, k) => v + shift[k])) : null });
$("#epreset").onclick = async () => {  // 3: the chosen point (and its cube) back where the AI put them
  const c = EDIT.cubes[EDIT.active]; if (!c || !c.ai.centre || PHASE.now !== "point") return;
  try { await api("api/edit_box", { project: current, edit: EDIT.id, index: EDIT.active, centre: c.ai.centre, box: plainBox(c.ai.box) }); EDIT.key = ""; refresh(); }
  catch (e) { alert(e.message); }
};
$("#epcubereset").onclick = async () => {  // 4: the chosen cube as the AI made it, around your (confirmed) point
  const c = EDIT.cubes[EDIT.active]; if (!c || PHASE.now !== "cube") return;
  const at = c.ball.position.toArray(), shift = c.ai.centre ? at.map((v, k) => v - c.ai.centre[k]) : [0, 0, 0];
  try { await api("api/edit_box", { project: current, edit: EDIT.id, index: EDIT.active, centre: at, box: plainBox(c.ai.box, shift) }); EDIT.key = ""; refresh(); }
  catch (e) { alert(e.message); }
};
function sliders() { $("#epgrowv").textContent = `${$("#epgrow").value} voxel${$("#epgrow").value === "1" ? "" : "s"}`;
  $("#eproomv").textContent = +$("#eproom").value ? `${Math.round($("#eproom").value * 100)} % of the space` : "none"; }
for (const id of ["#epuse", "#epgrow", "#eproom"]) $(id).addEventListener("change", async () => { sliders();
  if (!EDIT.id) return; try { remember(await api("api/edit_box", { project: current, edit: EDIT.id, mask: maskNow() })); } catch (e) { alert(e.message); } });
for (const id of ["#epgrow", "#eproom"]) $(id).addEventListener("input", sliders);
$("#eppic").onclick = () => $("#eppicfile").click();
$("#eppicfile").onchange = () => { epPicture = $("#eppicfile").files[0] || null; $("#eppicname").textContent = epPicture ? epPicture.name : ""; };
$("#epask").addEventListener("submit", async e => {
  e.preventDefault(); $("#epfind").disabled = true;
  try {
    const picture = epPicture ? { name: epPicture.name, data: await readAs(epPicture) } : null;
    const kind = ($("#epask").querySelector("input[name=epkind]:checked") || {}).value || null;
    const where = ($("#epask").querySelector("input[name=epwhere]:checked") || {}).value || "paint";
    await api("api/edit", { project: current, part: $("#eppart").value, change: $("#epchange").value, picture, kind, where });
    $("#epask").reset(); epPicture = null; $("#eppicname").textContent = ""; EDIT.other = null; refresh();
  } catch (err) { alert(err.message); }
  $("#epfind").disabled = false;
});
function pjKind(edit) {  // how the prompt judge (or you) took the request: replace the part, or add onto it
  const pj = edit && edit.prompt_judge; if (!pj || !pj.kind) return "";
  return (pj.kind === "add" ? `add ${pj.new || "it"} onto the ${pj.find || "part"}` : `replace the ${pj.find || "part"} with ${pj.new || "it"}`)
    + (pj.kind_by === "you" ? ", as you said" : ", as the AI understood it");
}
// ---- each step confirmed (Samy, Dec 2; two steps since Dec 7): 3 the points, then 4 the cubes. Kept by the server
// (points.json), so every browser sees the same; a point moved takes both back, a cube changed only the cubes
async function confirmStep(step, on = true) {
  if (!EDIT.id) return;
  try { await api("api/edit_confirm", { project: current, edit: EDIT.id, step, on }); await refresh(); }
  catch (e) { alert(e.message); return; }
  window.studio?.focus(on ? { points: "node-cube", cubes: "node-faces", faces: "node-mask", mask: "node-make" }[step]
                          : { points: "node-place", cubes: "node-cube", faces: "node-faces", mask: "node-mask" }[step]);
}
$("#epconfirm").onclick = async () => {
  const step = { point: "points", cube: "cubes", mask: "mask" }[PHASE.now]; if (!step) return;
  $("#epconfirm").disabled = true;
  await confirmStep(step);
  $("#epconfirm").disabled = false;
};
$("#epunlock").onclick = () => confirmStep("mask", false);
// the one 3D view goes to the node of the step: 3 Centre point until the points are confirmed, then 4 Area cube; the
// node holding it is the wide one. In the browser's full screen it stays there (taken out and put in, it is asked again).
// (5 Six faces has no 3D: the view stays in 4 then; 6 Mask: the view in 6, with the mask in red)
let lastPhase = null;
function homeView() {
  const p = PHASE.now, at = SIMPLE ? "simple" : p === "cube" || p === "faces" ? "cube" : p === "mask" || p === "done" ? "mask" : "point";
  const slot = $("#slot-" + at);
  for (const [id, k] of [["node-place", "point"], ["node-cube", "cube"], ["node-mask", "mask"]]) $("#" + id).classList.toggle("xwide", k === at);
  $("#cubewait").hidden = p !== "point" && p !== "none"; $("#maskwait").hidden = at === "mask";
  // a step node that had the whole window hands it to the next step's node (else the work would be behind it)
  if (p !== lastPhase) {
    const was = lastPhase, lifted = window.studio?.lifted?.(); lastPhase = p;
    if (was && lifted && Object.values(STEP_NODE).includes(lifted) && STEP_NODE[p] && lifted !== STEP_NODE[p]) window.studio.full(STEP_NODE[p]);
  }
  if (view.parentElement === slot) return;
  const fs = document.fullscreenElement === view;
  slot.append(view);
  if (fs) view.requestFullscreen?.().catch(() => {});
  setTimeout(() => { resize(); wake(); window.studio?.layout(); }, 30);
}
$("#epgo").onclick = async () => {
  if (!EDIT.id || PHASE.now !== "done") return; $("#epgo").disabled = true;
  // the mask's settings are not sent again: they were saved with the gear, and the mask made from them is confirmed (6)
  try { await api("api/edit_go", { project: current, edit: EDIT.id }); gizmo.detach(); refresh(); } catch (e) { alert(e.message); }
  $("#epgo").disabled = false;
};
$("#epother").onclick = () => {  // the nodes' "another part instead"; the simple panel has no node 2 to go back to:
  if (SIMPLE) return;              // there it dropped the edit and the brushes with it, with no way back (Dec 12)
  EDIT.other = EDIT.id; dropEdit(); drawEditPanel(lastState); };
function assets(st) {  // the 3D model's window: the project's model and its state; the way in (a model or a picture)
  const has = !!(st.ready || st.importing);
  $("#modelnow").hidden = !has; $("#modelform").hidden = has && !wantOther;
  $("#modelname-now").textContent = current || "";
  if (asked !== current) {  // each project shows its own way in, once (a choice made by hand stays)
    asked = current;
    if (has || !(st.source_urls || []).length) window.studio?.path("model"); else window.studio?.path("picture");
  }
}
let asked = null, wantOther = false;
$("#modelother").onclick = () => { wantOther = true; $("#modelform").reset(); $("#modelerror").textContent = ""; $("#modelform").hidden = false; $("#modelname").focus(); };
function drawEditPanel(st) {
  lastState = st;
  queueMicrotask(() => drawSimple(st));
  const panel = $("#editpanel");
  edits = st.edits || [];
  const show = !!(st.ready || st.importing);
  panel.hidden = !show; $("#epaskwrap").hidden = !show; $("#partwait").hidden = show; assets(st);
  // node 2 is the model and the change in one (Dec 7): the change sits in whichever way in is shown
  const home = $("#node-picture").hidden ? $("#node-model") : $("#node-picture");
  if ($("#partblock").parentElement !== home) home.append($("#partblock"));
  if (!show) { dropEdit(); return; }
  const last = edits[edits.length - 1];
  const stage = st.importing ? "importing" : !last || (!SIMPLE && (last.id === EDIT.other || last.draft)) ? "ask" : last.stage;  // the simple panel never hides its edit
  $("#epask").hidden = !["ask", "done"].includes(stage); $("#epplace").hidden = !PLACED.includes(stage);
  const asking = last && !["ask", "done", "importing"].includes(stage);  // the part asked for, while it is worked on
  $("#partnow").hidden = !asking;
  const how = pjKind(last);
  if (asking) $("#partnow").replaceChildren(h("b", {}, last.part), " → ", last.change, how ? h("span", { class: "muted" }, ` (${how})`) : "",
    last.files && last.files.part_picture_png ? h("div", { class: "pics" }, pic(last.files.part_picture_png, "your picture")) : "");
  $("#epnone").hidden = stage !== "ask" && stage !== "done";
  PHASE.now = phaseOf(PLACED.includes(stage) ? last : null); homeView();
  document.body.classList.toggle("making", stage === "working");  // 7 Make running: what was confirmed stays, unchangeable
  if (PLACED.includes(stage) && last && opened !== last.id) { opened = last.id; window.studio?.focus(view.closest(".node").id); }
  $("#epwork").hidden = !["importing", "asked", "finding", "working"].includes(stage);
  for (const el of $("#epask").querySelectorAll("input,button")) el.disabled = stage === "importing";
  const ready = st.ready || {};
  $("#epstate").textContent = st.importing ? "your model is being imported" :
    `${ready.source === "uploaded" ? "your model" : "the model you made"}${ready.rigged ? ", rigged" : ""}` + (edits.length ? ` · ${edits.length} edit${edits.length > 1 ? "s" : ""}` : "");
  const pj = last && last.prompt_judge;
  if (stage === "importing") $("#epwork").textContent = "Importing your model: its meshes, its colours and its skeleton (rigged only if you chose it)…";
  if (stage === "asked" || stage === "finding") $("#epwork").textContent = pj
    ? `The prompt judge: ${pj.say}. Now the expected photo and the points…` : `Reading the request: how many objects, points and cubes…`;
  if (stage === "working") $("#epwork").textContent = `Making the ${last.part} new: VoxHammer on the confirmed mask, then the change check and the result judge (about 20 minutes; the chat says each step).`;
  if (PLACED.includes(stage)) {
    const P = last.points, n = P.points.length;
    const how = { found: `Found in ${P.found_in} of ${P.of} photos.`, skeleton: `Not on the model yet: the skeleton's ${P.region} says where.`,
                  none: `Not found: put the point${n > 1 ? "s" : ""} by hand.` }[P.how] || "";
    const s = n > 1 ? "s" : "", phase = PHASE.now;
    const reading = last.job && last.job.until === "points";  // the worker still on the request and the expected photo
    $("#epsay").replaceChildren(h("b", {}, `${last.part} → ${last.change}`), h("br"),
      ...(phase === "paint" ? [
        `Paint on the model: `, h("b", { class: "c-red" }, "red"), ` what goes (the ${last.part}), `, h("b", { class: "c-yellow" }, "yellow"),
        " what may change around it, ", h("b", { class: "c-green" }, "green"), " what must not be touched (unpainted stays too). ",
        "Drag on the model to paint; off the model (or with Alt) to turn the view. Then confirm the paint: the cube is made around it in 4.",
        reading ? h("span", { class: "muted" }, h("br"), "The worker is still making the expected photo; you can paint meanwhile.") : ""]
      : phase === "point" ? [
        pj ? `The prompt judge: ${pj.objects} object${pj.objects > 1 ? "s" : ""}, so ${pj.objects} point${pj.objects > 1 ? "s" : ""}. ` : "",
        how + ` Drag a point over the model if it is not on the ${last.part}; P adds one, X removes the chosen one. Then confirm the point${s}.`,
        P.expected && n !== P.expected ? h("span", { class: "find" }, h("br"), `${n} found for ${P.expected} expected: add or remove by hand.`) : ""]
      : phase === "cube" && P.how === "brush" ? [`${n} area cube${s}, made around your paint (a little bigger, so the new thing has room). Move, size, turn or shape ${n > 1 ? "them" : "it"} if needed. Then confirm the cube${s}.`,
          reading ? h("span", { class: "find" }, h("br"), "The worker is still making the expected photo: the cube can be confirmed once it is done (the bar above).") : ""]
      : phase === "cube" ? [`${n} area cube${s}, one around each of your point${s}. Move, size, turn or shape ${n > 1 ? "them" : "it"} until ${n > 1 ? "they hold the" : "it holds the"} ${last.part} (a mask may be bigger, never smaller); the gear: what in ${n > 1 ? "them" : "it"} is made new. Then confirm the cube${s}.`]
      : phase === "faces" ? [`The cube${s} confirmed. `, stage === "facing" ? `Every cube's six faces are being photographed and painted the way the ${last.part} should look after: see 5 Six faces.` : `The six faces, before and after, are in 5 Six faces: check and confirm them there.`]
      : maskWords(last, stage)));
    $("#epconfirmtext").textContent = { paint: "Confirm the paint", point: `Confirm the point${s}`, cube: `Confirm the cube${s}`, mask: "Confirm the mask" }[phase] || "";
    $("#epconfirm").title = { paint: "The paint is right: the cube is made around it, on to 4 Area cube (C)",
                              point: `The centre point${s} are right: on to 4 Area cube (C)`, cube: `The cube${s} are right: the six faces are made (C)`,
                              mask: "The mask is right: on to 7 Make (C)" }[phase] || "";
    $("#epconfirm").disabled = phase === "paint" && !PAINT.strokes.some(t => t.colour === "red" || t.colour === "yellow")
                               || (phase === "cube" && reading);
    $("#epconfirmrow").hidden = !(phase === "paint" || phase === "point" || phase === "cube" || (phase === "mask" && stage === "placed" && last.mask_fresh));
    $("#epconfirmed").hidden = phase !== "done";
    if (EDIT.id !== last.id) { const m = P.mask || {}; $("#epuse").value = m.use || "part_space"; $("#epgrow").value = m.grow ?? 1; $("#eproom").value = m.room ?? 0; sliders(); }
    drawEditIn3d(last);
    activate(EDIT.active);
    loadPaint(last);
  } else { if (EDIT.group) dropEdit(); loadPaint(null); }
  if (!["point", "paint", "none"].includes(PHASE.now) && last) {  // node 3, once its points (or paint) are confirmed
    const n = last.points.points.length, painted = last.points.how === "brush";
    $("#pointdone").replaceChildren(painted ? `✓ The paint confirmed: ${n} cube${n > 1 ? "s" : ""} made around it in `
                                            : `✓ ${n} centre point${n > 1 ? "s" : ""} confirmed: the cube${n > 1 ? "s" : ""} in `, h("b", {}, "4 Area cube"), ".",
      h("button", { type: "button", title: painted ? "Paint again (the cubes are then made again from the paint)"
                                                   : "Move, add or remove the points again (the cubes then have to be confirmed again too)",
                    onclick: () => confirmStep("points", false) }, painted ? "Change the paint" : "Change the points"));
  }
  $("#pointdone").hidden = ["point", "paint", "none"].includes(PHASE.now);
  const cubesDone = ["faces", "mask", "done"].includes(PHASE.now);  // node 4, once its cubes are confirmed
  if (cubesDone) { const n = last.points.points.length;
    $("#cubedone").replaceChildren(`✓ ${n} area cube${n > 1 ? "s" : ""} confirmed: the six faces in `, h("b", {}, "5 Six faces"), ".",
      h("button", { type: "button", title: "Change the cubes again (the six faces and the mask are then made again)",
                    onclick: () => confirmStep("cubes", false) }, "Change the cubes")); }
  $("#cubedone").hidden = !cubesDone;
  if (PHASE.now === "none") tools();
  drawFaces(last, stage); drawMask3d(last);
  drawMake(last, stage);
}
function maskWords(last, stage) {  // 6: what the card says about the mask
  if (stage === "masking") return ["Making the mask: the mask judge checks every cube against the expected photo (it may grow them), then the mask is made…"];
  const m = last.mask, mj = last.mask_judge;
  if (!last.mask_fresh || !m) return [mj && mj.verdict === "redo" ? `The mask judge: ${mj.say}. Change the cubes in 4 (and confirm again).`
                                                                  : "The mask is not made for these cubes. Change the cubes in 4 and confirm them again."];
  const posed = POSE.moved.size ? " (shown on the model as it came: Poses, As it came, to see it on the skin)" : "";
  return [`The mask: ${(m.voxels || 0).toLocaleString()} voxels; ${USE[m.use] || m.use} made new. Red is made new, everything else stays exactly${posed}.`,
          mj && mj.say ? h("br") : "", mj && mj.say ? `The mask judge: ${mj.say}.` : "", h("br"), "Right? Confirm the mask."];
}
// ---- 5 Six faces (Samy, Dec 7): every cube from its six faces, before | after, side by side
let facesKey = "";
function drawFaces(last, stage) {
  const p = PHASE.now, F = last && last.faces, painting = stage === "facing";
  const coming = painting && !!F && F.made === null;  // being painted now: faces.json grows face by face
  const later = p === "mask" || p === "done";  // confirmed: shown also when the mask judge grew the cubes since
  const shown = !!F && ["faces", "mask", "done"].includes(p) && (F.fresh || coming || later);
  $("#faceswait").hidden = shown || painting || p === "faces";
  $("#faceswork").hidden = !(p === "faces" && (painting || !F || !F.fresh));
  if (p === "faces") {
    const made = coming ? F.cubes.reduce((a, c) => a + c.faces.length, 0) : 0, n = last.points.points.length;
    $("#faceswork").replaceChildren(painting
      ? `Photographing every cube from its six faces and painting each the way the ${last.part} should look after: ${made} of ${6 * n} made…`
      : "The six faces are not made for these cubes.", painting ? "" : h("button", { type: "button", onclick: () => paintFaces(1) }, "Make them"));
  }
  $("#facesbody").hidden = !shown;
  for (const b of ["#facesconfirm", "#facesagain", "#facesback"]) $(b).hidden = p !== "faces";
  $("#facesconfirm").disabled = painting || !F || !F.fresh || stage !== "placed";
  $("#facesagain").disabled = painting || stage !== "placed";
  const done = p === "mask" || p === "done";
  $("#facesdone").hidden = !done;
  if (done) $("#facesdone").replaceChildren("✓ The six faces confirmed: the mask in ", h("b", {}, "6 Mask"), ".",
    F && !F.fresh && stage !== "facing" ? h("span", { class: "find" }, " The mask judge grew the cubes after: these pictures show them as you confirmed them.") : "",
    h("button", { type: "button", title: "Look at the six faces again (the mask is then made again after they are confirmed)",
                  onclick: () => confirmStep("faces", false) }, "Change it"));
  if (!shown) { if (facesKey) { $("#facesgrid").replaceChildren(); facesKey = ""; } return; }
  const key = JSON.stringify(F.cubes);
  if (key === facesKey) return;
  facesKey = key;
  $("#facesgrid").replaceChildren(...F.cubes.map(c => h("div", { class: "facecube" },
    h("h4", {}, F.cubes.length > 1 ? `Cube ${c.index + 1}` : "The cube", h("span", { class: "muted" }, "  before · after")),
    ...c.faces.map(f => h("div", { class: "facerow" }, h("span", { class: "facename" }, f.face),
      pic(f.before, "before: inside the cube"),
      pic(f.after, f.good === false ? `after ⚠ the photo judge: ${f.say || "off"} (best of 3)` : "after: what it should look like"))))));
}
async function paintFaces(seed) {
  if (!EDIT.id) return;
  try { await api("api/edit_faces", { project: current, edit: EDIT.id, seed }); refresh(); } catch (e) { alert(e.message); }
}
$("#facesconfirm").onclick = () => confirmStep("faces");
$("#facesagain").onclick = () => paintFaces(((lastState?.edits || []).at(-1)?.faces?.seed || 1) + 1);
$("#facesback").onclick = () => confirmStep("cubes", false);
// ---- 6 Mask in 3D (Samy, Dec 7): the mask file (3.6: the remade part red, the kept part grey, the voxels) on the
// model; only the red part is drawn, over the model. It is the model as it came (not posed).
const MASK3D = { url: null, object: null, host: null };
function dropMask3d() {
  if (MASK3D.object) { MASK3D.object.parent?.remove(MASK3D.object); MASK3D.object.traverse(m => { m.geometry?.dispose(); }); }
  Object.assign(MASK3D, { url: null, object: null, host: null }); wake();
}
function drawMask3d(last) {
  const want = ["mask", "done"].includes(PHASE.now) && last && last.mask_fresh && last.files && last.files.mask_blender_glb && EDIT.host;
  if (!want) { if (MASK3D.url) dropMask3d(); return; }
  const url = last.files.mask_blender_glb;
  if (MASK3D.url === url && MASK3D.host === EDIT.host) { if (MASK3D.object) MASK3D.object.visible = !POSE.moved.size; return; }
  dropMask3d(); MASK3D.url = url; MASK3D.host = EDIT.host;
  loader.load(url, g => {
    if (MASK3D.url !== url) return;
    const red = new THREE.MeshLambertMaterial({ color: 0xd8423a, emissive: 0x501010, polygonOffset: true,
                                                polygonOffsetFactor: -2, polygonOffsetUnits: -4 });
    // the remade surface red; the mask's voxels (the space made new too: "the part and the space around it") as one
    // see-through skin: their depth first (no colour), then their colour only where they are the nearest, so the many
    // voxels behind each other do not add up to a solid block (found in the test, Dec 7) and the red part shows through
    const depth = new THREE.MeshBasicMaterial({ colorWrite: false });
    const skin = new THREE.MeshBasicMaterial({ color: 0xff6a5a, transparent: true, opacity: 0.22, depthWrite: false,
                                               depthFunc: THREE.EqualDepth });
    const skins = [];
    g.scene.traverse(m => { if (!m.isMesh) return;
      const name = (m.name + " " + (m.parent?.name || "")).toLowerCase();
      if (name.includes("remade")) { m.material = red; m.renderOrder = 15; }
      else if (name.includes("voxels")) { m.material = depth; m.renderOrder = 16; skins.push(m); }
      else m.visible = false; });
    for (const m of skins) { const k = new THREE.Mesh(m.geometry, skin); k.renderOrder = 17; m.add(k); }
    MASK3D.object = g.scene; g.scene.visible = !POSE.moved.size; MASK3D.host.object.add(g.scene); wake(1000);
  }, undefined, e => console.warn("could not load the mask", e));
}
const USE = { part_space: "the part and the space around it", space: "only the empty space", replace: "what the new part covers",
              all: "everything in the cube", part: "only the part" };
function drawMake(last, stage) {  // 4 Make: the goal and the mask once confirmed; then the work, then the judges' word
  const ready = stage === "placed" && PHASE.now === "done";  // 3 to 6 confirmed
  $("#makebody").hidden = !ready;
  $("#makewait").hidden = ready || ["working", "done"].includes(stage);
  $("#makework").hidden = stage !== "working";
  if (stage === "working") $("#makework").textContent = $("#epwork").textContent;
  const r = last && last.result;
  $("#makedone").hidden = !(stage === "done" && r);
  if (stage === "done" && r) $("#makedone").replaceChildren(h("b", {}, r.accepted ? "Made ✓" : "Made, not accepted"), h("br"), r.say || "");
  if (!last) return;
  const f = last.files || {};
  const goal = [["after_seed1_png", "front"], ["after_side_seed1_png", "side"]].filter(([k]) => f[k]);
  const key = goal.map(([k]) => f[k]).join("|");
  if ($("#goal").dataset.key !== key) { $("#goal").dataset.key = key; $("#goal").replaceChildren(...goal.map(([k, cap]) => pic(f[k], cap))); }
  if (ready) {
    const n = EDIT.cubes.length, m = maskNow();
    $("#masksum").replaceChildren(h("b", {}, `${last.part} → ${last.change}`), h("br"),
      `${n} cube${n > 1 ? "s" : ""}; made new: ${USE[m.use] || m.use}; grow ${m.grow}` + (m.room ? `; room above ${Math.round(m.room * 100)} %` : ""));
  }
}
// ---- delete (into the trash)
// the model (the whole project) deleted at once, no question (Samy, Dec 2): it goes into .trash and can be brought
// back from there; Shift + the trash icon: the dialog, for a part's pictures and model or one picture
async function deleteNow() {
  if (!current) return;
  const name = current;
  let done;
  try { done = (await api("api/delete", { project: name, what: "project" })).done; }
  catch (err) { toast(`Could not delete "${name}": ${err.message}`); return; }
  store.set("inpainting.project", ""); await start(true);
  const trashed = String(done || "").split("/").pop();
  toast(`"${name}" deleted (it is in the trash).`, [["Undo", async () => {  // golden rule 6: a step back at once
    try { const r = await api("api/restore", { trashed }); store.set("inpainting.project", r.project); await start(true);
          toast(`"${r.project}" is back.`); }
    catch (err) { toast(err.message); } }]]);
}
$("#modeldel").onclick = deleteNow;
$("#del").onclick = async e => {
  if (!current) return;
  if (!e.shiftKey) return deleteNow();
  const st = await api("api/chat?name=" + encodeURIComponent(current));
  const opts = [h("option", { value: "project|" }, `The whole project "${current}"`)];
  for (const p of Object.values(st.parts)) if (p.status !== "planned") opts.push(h("option", { value: "part|" + p.id }, `Part ${p.id.slice(0, 2)} ${p.name}: its pictures and model`));
  (st.source_urls || []).forEach((u, i) => { if (u) opts.push(h("option", { value: "picture|" + i }, `Picture #${i + 1}`)); });
  $("#delwhat").replaceChildren(...opts); $("#delerror").textContent = ""; $("#delbox").showModal();
};
$("#delcancel").onclick = () => $("#delbox").close();
$("#delform").addEventListener("submit", async e => {
  e.preventDefault(); const [what, target] = $("#delwhat").value.split("|");
  try { await api("api/delete", { project: current, what, target });
        $("#delbox").close();
        if (what === "project") { store.set("inpainting.project", ""); await start(true); }
        else { if (what === "part" && loaded[target]) { parts.remove(loaded[target].object); delete loaded[target]; legend(); arrange(); } lastKey = ""; refresh(); } }
  catch (err) { $("#delerror").textContent = err.message; }
});
// ---- a new character
const readAs = f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); });
$("#new").onclick = () => {  // the scenario's User node: two choices; in the simple panel (no nodes) a window to upload
  if (!SIMPLE) { window.studio?.focus("node-start"); return; }
  const form = $("#modelform"); NEWHOME = NEWHOME || [form.parentNode, form.nextSibling];
  $("#newslot").append(form); wantOther = true; form.reset(); $("#modelerror").textContent = ""; form.hidden = false;
  $("#newdlg").showModal(); $("#modelname").focus();
};
let NEWHOME = null;  // where the upload form lives in node 2: it goes back there when the window closes
$("#newdlg").addEventListener("close", () => {
  if (NEWHOME) { NEWHOME[0].insertBefore($("#modelform"), NEWHOME[1]); NEWHOME = null; }
  wantOther = false;
  if (lastState) drawEditPanel(lastState);  // node 2 shows or hides its form as before
});
$("#newclose").onclick = () => $("#newdlg").close();
$("#newpics").onclick = () => { $("#newdlg").close(); setSimple(false); setTimeout(() => $("#pickmake").click(), 60); };
$("#pickmake").onclick = () => { window.studio?.path("picture"); $("#newform").reset(); $("#newpreview").replaceChildren(); $("#newerror").textContent = "";
  window.studio?.focus("node-picture"); $("#newname").focus(); };
$("#pickmodel").onclick = () => { window.studio?.path("model"); wantOther = true; $("#modelform").reset(); $("#modelerror").textContent = ""; $("#modelform").hidden = false;
  window.studio?.focus("node-model"); $("#modelname").focus(); };
$("#modelname").oninput = () => { $("#modelname").value = $("#modelname").value.toLowerCase().replace(/ /g, "_"); };
$("#modelform").addEventListener("submit", async e => {
  e.preventDefault(); const f = $("#modelfile").files[0]; if (!f) return;
  $("#modelgo").disabled = true; $("#modelerror").textContent = `Uploading ${(f.size / 1e6).toFixed(1)} MB…`;
  try {
    const r = await api("api/new", { name: $("#modelname").value, model: { name: f.name, data: await readAs(f) },
                                     rig: $("#modelrig").checked });
    store.set("inpainting.project", r.name); wantOther = false;
    $("#modelerror").textContent = "";
    if ($("#newdlg").open) $("#newdlg").close();
    toast(`"${r.name}" is uploaded: it is being imported now (about 1–2 minutes; the bar shows it).`);
    await start(true); window.studio?.focus("node-place");
  } catch (err) { $("#modelerror").textContent = err.message; }
  $("#modelgo").disabled = false;
});
$("#newfiles").onchange = () => { const files = [...$("#newfiles").files];
  $("#newpreview").replaceChildren(...files.map(f => pic(URL.createObjectURL(f), f.name)));
  if (files.length) window.studio?.board(URL.createObjectURL(files[0])); };
$("#newname").oninput = () => { $("#newname").value = $("#newname").value.toLowerCase().replace(/ /g, "_"); };
$("#newform").addEventListener("submit", async e => {
  e.preventDefault(); $("#newgo").disabled = true; $("#newerror").textContent = "Uploading…";
  try {
    const files = await Promise.all([...$("#newfiles").files].map(async f => ({ name: f.name, data: await readAs(f) })));
    const r = await api("api/new", { name: $("#newname").value, files });
    store.set("inpainting.project", r.name); await start(true); window.studio?.focus("node-chat");
  } catch (err) { $("#newerror").textContent = err.message; }
  $("#newgo").disabled = false;
});
let ticking = false;
async function start(again) {
  try {
    const names = await api("api/projects");
    const sel = $("#project"); sel.replaceChildren(...names.map(n => h("option", { value: n }, n)));
    const linked = new URLSearchParams(location.hash.slice(1)).get("project");  // e.g. #project=furia (a link to a project)
    current = names.includes(linked) ? linked : names.includes(store.get("inpainting.project")) ? store.get("inpainting.project") : names[0] || null;
    if (current) sel.value = current;
    sel.onchange = () => { current = sel.value; store.set("inpainting.project", current); dropEdit(); EDIT.other = null; clear3d(); $("#messages").replaceChildren(); refresh(); };
    if (!current) { $("#messages").append(h("div", { class: "msg inpainting" }, "No project yet: press + New to start."));
                    if (!again) window.studio?.focus("node-start"); }
  } catch (e) { $("#messages").append(h("div", { class: "msg inpainting error" }, "The Inpainting page's server is not reachable: python pipeline/5_front_ends/scripts/inpainting_page.py")); }
  if (again) clear3d();
  refresh(); if (!ticking) { ticking = true; setInterval(refresh, 2000); }
}
resize(); start();
setSimple(SIMPLE);  // the simple panel or the nodes, as last time (the simple panel the first time)
// turn the model around by itself (Samy, Dec 12: "r for rotate the model in moderate speed"): about 20 s a turn;
// R again, Esc, or grabbing the view stops it
function spin(on) {
  SPIN.on = on; SPIN.last = performance.now(); const b = $("#spin"); b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on));
  if (on && WALK.on) setWalk(false);
  wake();
}
$("#spin").onclick = () => spin(!SPIN.on);
view.addEventListener("pointerdown", e => { if (SPIN.on && !e.target.closest?.("#toolwin, .vcard, button")) spin(false); });
function detailIs() { const b = $("#detail"); if (b) { b.classList.toggle("on", FULL); b.setAttribute("aria-pressed", String(FULL)); } }
$("#detail").onclick = () => {  // the light copies or the models themselves: every shown part loads again
  FULL = !FULL; store.set("studio.full", FULL ? "1" : "0"); detailIs();
  if (lastState) for (const p of Object.values(lastState.parts || {})) if (loaded[p.id] && p.files) show3d(p);
  toast(FULL ? "Full detail: the models themselves load now (slower to load and to turn)."
             : "Light: the view shows light copies again (about 150 000 faces each; the edits use the full models).");
};
detailIs();
const USAGE = {
  "sp-change": ["Paint the area in the 3D view (the Tools window: red goes, yellow may change, green stays).",
                "Say how it should change, e.g. \"a knight helmet with a visor\". Up to 5 reference pictures (or a .glb) show the design.",
                "How: let the AI decide, replace what is painted, or add onto it. Then Make (M).",
                "The AI shows the target pictures first: Go if they are right, Change it if not. VoxHammer then takes about 20 minutes.",
                "When it is done it stands beside the model: Keep it, or Try again. The judges only advise."],
  "sp-history": ["Every finished change is a step. Click one to paint the next change on it, e.g. step 0 to start again from the model as uploaded.",
                 "kept: it is the model now · not kept: kept only to look at · waiting for you: decide in the panel above."],
  "node-start": ["A 3D model you have: upload it and edit at once. Pictures of a character: a 3D model is made from them first."],
  "node-model": ["Upload the model: a name, the file, and Rig it only for a character you want to pose.",
                 "Then say which part changes and what it becomes; a picture or .glb shows the design. Where: paint it yourself or let the AI find it."],
  "node-picture": ["Pictures of the character (front, back, side): a 3D model is made from them, then rigged."],
  "node-place": ["Paint the area on the model (X red goes, Y yellow may change, G green stays, E eraser), or drag the AI's centre points.",
                 "Confirm (C) when it is right."],
  "node-cube": ["A cube around each point: G move, S size, R turn, E shape a side; A back to the AI's cube. Confirm (C)."],
  "node-faces": ["Each cube from its six sides, before and after: check the change fits from every side, then confirm."],
  "node-mask": ["The mask in red: what is made new. The settings (,) change what counts. Confirm."],
  "node-make": ["VoxHammer makes it (about 20 minutes), the judges check it, and the result appears in the 3D view."],
  "node-chat": ["Every step is said here with its pictures. Ask the AI anything about the project."],
};
for (const [id, lines] of Object.entries(USAGE)) {
  const home = document.getElementById(id); if (!home) continue;
  const box = h("details", { class: "usage" }, h("summary", {}, "How to use"), ...lines.map(t => h("p", {}, t)));
  const head = home.querySelector(":scope > h2, :scope > h3");
  if (head && home.classList.contains("node")) head.after(box); else home.append(box);
}
window.__studio = { fit, parts, camera, controls, loaded, wake };  // for the browser tests: the 3D view's state
