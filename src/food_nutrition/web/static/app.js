// The photo app's page: plain JS over the local API in web/server.py.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const fmt = new Intl.NumberFormat("es-AR", { maximumFractionDigits: 0 });
const fmt1 = new Intl.NumberFormat("es-AR", { maximumFractionDigits: 1 });
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = { photo: null, foods: [], result: null, tag: "arriba", sheetFor: null };
// the user's plates; `mark` is the ellipse on the photo, as fractions of the photo (centre, width, height)
const plates = { list: [], selected: null, mark: null, kind: "playo" };
let config = { model_w: 448, model_h: 336, px_per_cm: 13.8 };
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} },
};
let nextId = 1;

function newFood(name = "") {
  return { id: nextId++, name, mode: "model", count: null, grams: null, pick: null, own: null, match: [] };
}

// ---------- api ----------
async function api(path, body, method) {
  const opts = body instanceof FormData ? { method: "POST", body }
    : body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : method ? { method } : {};
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `Algo falló (${res.status}).`;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (error ? " error" : "");
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), error ? 6000 : 3500);
}

// ---------- photo ----------
async function setPhoto(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    state.photo = await api("/api/photo", form);
  } catch (e) { return toast(e.message, true); }
  $("#photo").src = state.photo.url;
  const { width: W, height: H } = state.photo;
  plates.mark = { cx: 0.5, cy: 0.5, w: 0.7, h: Math.min(0.9, 0.7 * (W / H) * 0.75) };
  $("#drop").hidden = true;
  $("#frame").hidden = false;
  $("#plate-pick").hidden = false;
  renderPlates();
  $("#suggest").disabled = false;
  $("#tags").hidden = true;
  $("#suggestions").hidden = true;
  markStale();
  updateCalc();
}

for (const id of ["#file", "#file2"]) $(id).addEventListener("change", (e) => setPhoto(e.target.files[0]));
const drop = $("#drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); setPhoto(e.dataTransfer.files[0]); });
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) setPhoto(f);
});

// ---------- plate: real size and where it is ----------
function selectedPlate() { return plates.list.find((p) => p.id === plates.selected) || null; }

function renderPlates() {
  const chips = plates.list.map((p) => chip(p.name, p.id === plates.selected, () => selectPlate(p.id), `${fmt1.format(p.cm)} cm`));
  chips.push(chip("Sin plato", !selectedPlate(), () => selectPlate(null)));
  const add = chip("Nuevo plato", false, () => { $("#plate-new").hidden = false; $("#pn-name").focus(); });
  add.classList.add("new");
  chips.push(add);
  $("#plate-chips").replaceChildren(...chips);
  const p = selectedPlate(), hint = $("#plate-hint");
  hint.hidden = !state.photo;
  if (p) {
    hint.innerHTML = `Ajustá el óvalo al borde del plato: arrastralo para moverlo y usá los puntos para el tamaño. <button type="button">Borrar «${escapeHtml(p.name)}»</button>`;
    $("button", hint).addEventListener("click", () => deletePlate(p));
  } else {
    hint.textContent = "Sin plato, el modelo adivina la escala por el encuadre y puede errar mucho según la distancia de la foto.";
  }
  updateOverlay();
}

function chip(label, pressed, onClick, extra = "") {
  const c = document.createElement("button");
  c.type = "button";
  c.className = "chip";
  c.setAttribute("aria-pressed", String(pressed));
  c.innerHTML = `${escapeHtml(label)}${extra ? `<span class="cm num">${escapeHtml(extra)}</span>` : ""}`;
  c.addEventListener("click", onClick);
  return c;
}

function selectPlate(id) {
  plates.selected = id;
  store.set("estimador.plate", id);
  markStale();
  renderPlates();
}

async function deletePlate(p) {
  if (!confirm(`¿Borrar el plato «${p.name}»? Se borra de tu lista; las estimaciones guardadas no cambian.`)) return;
  try { await api(`/api/plates/${p.id}`, undefined, "DELETE"); } catch (e) { return toast(e.message, true); }
  plates.list = plates.list.filter((x) => x.id !== p.id);
  if (plates.selected === p.id) selectPlate(null); else renderPlates();
  toast(`Plato «${p.name}» borrado.`);
}

$("#plate-new").addEventListener("submit", async (e) => {
  e.preventDefault();
  const cm = parseFloat($("#pn-cm").value.replace(",", "."));
  try {
    const p = await api("/api/plates", { name: $("#pn-name").value, cm, kind: plates.kind });
    plates.list.push(p);
    $("#plate-new").hidden = true;
    $("#pn-name").value = $("#pn-cm").value = "";
    selectPlate(p.id);
    toast(`Plato «${p.name}» guardado.`);
  } catch (err) { toast(err.message, true); }
});
$("#pn-cancel").addEventListener("click", () => { $("#plate-new").hidden = true; });
for (const b of document.querySelectorAll("#plate-new .seg button")) {
  b.addEventListener("click", () => {
    plates.kind = b.dataset.kind;
    for (const x of document.querySelectorAll("#plate-new .seg button")) x.setAttribute("aria-checked", String(x === b));
  });
}

// the model's view: the plain centre crop, or the window that puts the plate at the training scale
function updateOverlay() {
  if (!state.photo) return;
  const p = selectedPlate(), m = plates.mark, { width: W, height: H } = state.photo;
  const ell = $("#ellipse");
  ell.hidden = !p;
  let box = state.photo.crop, outside = false;
  if (p) {
    Object.assign(ell.style, { left: `${m.cx * 100}%`, top: `${m.cy * 100}%`, width: `${m.w * 100}%`, height: `${m.h * 100}%` });
    const perPx = (config.px_per_cm * p.cm) / (m.w * W);  // model pixels per photo pixel
    const ww = config.model_w / perPx / W, wh = config.model_h / perPx / H;
    const x0 = m.cx - ww / 2, y0 = m.cy - wh / 2;
    outside = x0 < -0.01 || y0 < -0.01 || x0 + ww > 1.01 || y0 + wh > 1.01;
    const cx0 = Math.max(0, x0), cy0 = Math.max(0, y0);
    box = { x: cx0, y: cy0, w: Math.min(1, x0 + ww) - cx0, h: Math.min(1, y0 + wh) - cy0 };
  }
  Object.assign($("#crop").style, { left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` });
  $("#portrait").hidden = !!p || !state.photo.portrait;
  $("#frame figcaption span").textContent = p
    ? `El modelo mira el recuadro, a la escala con la que aprendió.${outside ? " Lo que cae fuera de la foto lo completa con el color del borde." : ""}`
    : "El modelo mira solo lo que queda dentro del recuadro.";
}

(function dragEllipse() {
  const ell = $("#ellipse");
  let drag = null;
  ell.addEventListener("pointerdown", (e) => {
    const r = $("#photo").getBoundingClientRect();
    drag = { mode: e.target.dataset.handle || "move", x: e.clientX, y: e.clientY, r, m: { ...plates.mark } };
    ell.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  ell.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = (e.clientX - drag.x) / drag.r.width, dy = (e.clientY - drag.y) / drag.r.height, m = plates.mark;
    if (drag.mode === "move") {
      m.cx = clamp(drag.m.cx + dx, 0, 1);
      m.cy = clamp(drag.m.cy + dy, 0, 1);
    } else if (drag.mode === "w") m.w = clamp(drag.m.w + 2 * dx, 0.05, 2);
    else m.h = clamp(drag.m.h + 2 * dy, 0.03, 2);
    updateOverlay();
  });
  const end = () => { if (drag) { drag = null; markStale(); } };
  ell.addEventListener("pointerup", end);
  ell.addEventListener("pointercancel", end);
  for (const h of ell.querySelectorAll(".handle")) {
    h.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 0.01, ArrowUp: 0.01, ArrowLeft: -0.01, ArrowDown: -0.01 }[e.key];
      if (step == null) return;
      e.preventDefault();
      const k = h.dataset.handle;
      plates.mark[k] = clamp(plates.mark[k] + step, k === "w" ? 0.05 : 0.03, 2);
      updateOverlay();
      markStale();
    });
  }
})();

function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

function plateMark() {
  const p = selectedPlate(), m = plates.mark;
  return p && m ? { cx: m.cx, cy: m.cy, w: m.w, cm: p.cm } : null;
}

// ---------- foods ----------
const foodsEl = $("#foods");

function renderFoods() {
  foodsEl.replaceChildren(...state.foods.map(foodRow));
  const n = state.foods.filter((f) => f.name.trim()).length;
  $("#count").textContent = n === 1 ? "1 alimento" : n ? `${n} alimentos` : "";
  updateCalc();
}

function foodRow(f) {
  const li = $("#food-tpl").content.firstElementChild.cloneNode(true);
  li.dataset.id = f.id;
  const name = $(".name", li);
  name.value = f.name;
  name.addEventListener("input", () => {
    f.name = name.value;
    f.pick = null;
    const n = state.foods.filter((x) => x.name.trim()).length;
    $("#count").textContent = n === 1 ? "1 alimento" : n ? `${n} alimentos` : "";
    markStale();
    updateCalc();
    clearTimeout(f.timer);
    f.timer = setTimeout(() => lookup(f, li), 300);
  });
  name.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); addFood(); }
  });
  $(".remove", li).addEventListener("click", () => {
    state.foods = state.foods.filter((x) => x !== f);
    if (!state.foods.length) state.foods.push(newFood());
    markStale();
    renderFoods();
  });
  $(".match", li).addEventListener("click", () => openSheet(f));
  for (const b of li.querySelectorAll(".seg button")) {
    b.addEventListener("click", () => { f.mode = b.dataset.mode; markStale(); paintAmount(f, li); $(".qty-in", li).focus(); });
  }
  $(".qty-in", li).addEventListener("input", (e) => {
    const v = parseFloat(e.target.value.replace(",", "."));
    f[f.mode === "count" ? "count" : "grams"] = v > 0 ? v : null;
    markStale();
    paintAmount(f, li, false);
  });
  paintMatch(f, li);
  paintAmount(f, li);
  return li;
}

async function lookup(f, li) {
  const q = f.name.trim();
  if (!q) { f.match = []; return paintMatch(f, li); }
  try { f.match = await api(`/api/foods?q=${encodeURIComponent(q)}&k=3`); } catch { f.match = []; }
  if (f.name.trim() === q) { paintMatch(f, li); paintAmount(f, li, false); }
}

function chosen(f) {
  if (f.own) return { food: "Tus valores", source: "Tus valores", kcal_100g: f.own.kcal, unit_g: f.own.unit };
  return f.pick || f.match[0] || null;
}

function paintMatch(f, li) {
  const m = chosen(f);
  const btn = $(".match", li);
  btn.hidden = !f.name.trim() || !m;
  if (!m) return;
  $(".match-food", btn).textContent = m.food;
  $(".badge", btn).textContent = m.source;
  $(".badge", btn).hidden = !!f.own;
  $(".match-kcal", btn).textContent = m.kcal_100g != null ? `${fmt.format(m.kcal_100g)} kcal cada 100 g` : "";
  btn.setAttribute("aria-label", `Nutrientes de: ${m.food}. Tocá para cambiar.`);
}

function paintAmount(f, li, setValue = true) {
  for (const b of li.querySelectorAll(".seg button")) b.setAttribute("aria-checked", String(b.dataset.mode === f.mode));
  const qty = $(".qty", li);
  const input = $(".qty-in", li);
  const hint = $(".hint", li);
  qty.hidden = f.mode === "model";
  hint.hidden = true;
  hint.classList.remove("warn-text");
  if (f.mode === "count") {
    $(".qty-unit", li).textContent = f.count === 1 ? "unidad" : "unidades";
    if (setValue) input.value = f.count ?? "";
    const unit = chosen(f)?.unit_g;
    hint.hidden = false;
    if (unit) {
      hint.textContent = f.count ? `${fmt1.format(f.count)} × ${fmt1.format(unit)} g = ${fmt.format(f.count * unit)} g`
        : `Una unidad pesa ${fmt1.format(unit)} g según la tabla.`;
    } else {
      hint.textContent = "La tabla no tiene el peso de una unidad de esto: cargalo en tus valores, o se usa lo que estime la foto.";
      hint.classList.add("warn-text");
    }
  } else if (f.mode === "weighed") {
    $(".qty-unit", li).textContent = "g";
    if (setValue) input.value = f.grams ?? "";
  }
}

function addFood(name = "") {
  const empty = state.foods.find((x) => !x.name.trim());
  if (empty && !name) { focusFood(empty); return; }
  const f = empty && name ? Object.assign(empty, { name }) : newFood(name);
  if (!state.foods.includes(f)) state.foods.push(f);
  renderFoods();
  const li = foodsEl.querySelector(`[data-id="${f.id}"]`);
  if (name) lookup(f, li);
  else focusFood(f);
  markStale();
}

function focusFood(f) { foodsEl.querySelector(`[data-id="${f.id}"] .name`)?.focus(); }

$("#add").addEventListener("click", () => addFood());

$("#suggest").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  btn.disabled = true;
  try {
    const sug = await api("/api/suggest", { photo: state.photo.id, foods: [] });
    const chips = $("#chips");
    chips.replaceChildren(...sug.map((s) => {
      const c = document.createElement("button");
      c.type = "button";
      c.className = "chip";
      c.textContent = s.name;
      c.setAttribute("aria-pressed", "false");
      c.addEventListener("click", () => {
        if (c.getAttribute("aria-pressed") === "true") return;
        c.setAttribute("aria-pressed", "true");
        addFood(s.name);
      });
      return c;
    }));
    $("#suggestions").hidden = false;
  } catch (err) { toast(err.message, true); }
  btn.disabled = false;
});

// ---------- sheet: where the nutrients come from ----------
const sheet = $("#sheet");
const backdrop = $("#sheet-backdrop");

function openSheet(f) {
  state.sheetFor = f;
  $("#sheet-for").textContent = `Para «${f.name.trim()}».`;
  $("#sheet-q").value = f.name.trim();
  const o = f.own || {};
  for (const k of ["kcal", "prot", "carb", "fat", "unit"]) $(`#own-${k}`).value = o[k] ?? "";
  $("#own").open = !!f.own;
  sheet.hidden = backdrop.hidden = false;
  search();
  $("#sheet-q").focus();
}

function closeSheet() {
  sheet.hidden = backdrop.hidden = true;
  const f = state.sheetFor;
  state.sheetFor = null;
  if (f) foodsEl.querySelector(`[data-id="${f.id}"] .match`)?.focus();
}

function applyChoice(f, pick, own = null) {
  f.pick = pick;
  f.own = own;
  const li = foodsEl.querySelector(`[data-id="${f.id}"]`);
  paintMatch(f, li);
  paintAmount(f, li, false);
  markStale();
  closeSheet();
}

async function search() {
  const f = state.sheetFor;
  const q = $("#sheet-q").value.trim() || f.name.trim();
  let rows = [];
  try { rows = await api(`/api/foods?q=${encodeURIComponent(q)}&k=12`); } catch {}
  const list = $("#sheet-list");
  const auto = document.createElement("li");
  auto.innerHTML = `<button type="button" class="auto"><span class="opt-name">La mejor coincidencia para «${escapeHtml(f.name.trim())}»</span></button>`;
  auto.firstChild.addEventListener("click", () => applyChoice(f, null));
  list.replaceChildren(auto, ...rows.map((r) => {
    const li = document.createElement("li");
    const cur = f.pick && f.pick.food === r.food;
    li.innerHTML = `<button type="button" ${cur ? 'aria-current="true"' : ""}>
      <span class="opt-name">${escapeHtml(r.food)} <span class="badge">${escapeHtml(r.source)}</span></span>
      <span class="opt-meta num">${fmt.format(r.kcal_100g)} kcal${r.unit_g ? ` · unidad ${fmt1.format(r.unit_g)} g` : ""}</span></button>`;
    li.firstElementChild.addEventListener("click", () => applyChoice(f, r));
    return li;
  }));
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

$("#sheet-q").addEventListener("input", () => { clearTimeout(search.timer); search.timer = setTimeout(search, 250); });
$("#sheet-close").addEventListener("click", closeSheet);
backdrop.addEventListener("click", closeSheet);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !sheet.hidden) closeSheet(); });
$("#own-use").addEventListener("click", () => {
  const num = (id) => { const v = parseFloat($(id).value.replace(",", ".")); return v > 0 ? v : null; };
  const own = { kcal: num("#own-kcal"), prot: num("#own-prot"), carb: num("#own-carb"), fat: num("#own-fat"), unit: num("#own-unit") };
  if (own.kcal == null) return toast("Poné al menos las kcal cada 100 g.", true);
  applyChoice(state.sheetFor, null, own);
});

// ---------- estimate ----------
function payload() {
  return state.foods.filter((f) => f.name.trim()).map((f) => ({
    name: f.name.trim(),
    count: f.mode === "count" ? f.count : null,
    grams: f.mode === "weighed" ? f.grams : null,
    pick: f.own ? null : f.pick?.food ?? null,
    ...(f.own ? { kcal: f.own.kcal, prot: f.own.prot, carb: f.own.carb, fat: f.own.fat, unit: f.own.unit } : {}),
  }));
}

function updateCalc() {
  const ready = state.photo && state.foods.some((f) => f.name.trim());
  $("#calc").disabled = !ready;
  $("#calc").textContent = state.result ? "Recalcular" : "Calcular";
}

function markStale() {
  if (!state.result) return;
  $("#result").classList.add("stale");
  $("#tags").hidden = true;
}

// the plate ring: one arc per macro, sized by its kcal, 2-unit gaps between them
function renderRing(total, animate) {
  const R = 136, C = 2 * Math.PI * R, gap = 5;
  const parts = [["protein", total.protein_g * 4], ["carbs", total.carb_g * 4], ["fat", total.fat_g * 9]];
  const sum = parts.reduce((a, [, v]) => a + v, 0) || 1;
  let at = 0;
  const arcs = parts.map(([name, v]) => {
    const len = Math.max(0, (v / sum) * C - gap);
    const arc = `<circle class="seg" cx="160" cy="160" r="${R}" fill="none" stroke="var(--${name})" stroke-width="22"
      stroke-dasharray="${len} ${C}" stroke-dashoffset="${animate && !reduceMotion ? len : 0}"
      transform="rotate(${-90 + (at / C) * 360} 160 160)"/>`;
    at += (v / sum) * C;
    return arc;
  });
  $("#ring").innerHTML = `
    <circle cx="160" cy="160" r="${R}" fill="none" stroke="var(--raised)" stroke-width="22"/>
    <circle cx="160" cy="160" r="${R - 26}" fill="none" stroke="var(--line)" stroke-width="1"/>
    ${arcs.join("")}`;
  // a timer, not animation frames: a background tab never runs those and the ring would stay empty
  if (animate && !reduceMotion) setTimeout(() => {
    for (const c of $("#ring").querySelectorAll(".seg")) c.setAttribute("stroke-dashoffset", "0");
  }, 40);
}

function renderTags(r) {
  const tags = $("#tags");
  tags.replaceChildren(...r.foods.slice(0, 6).map((f, i) => {
    const li = document.createElement("li");
    li.style.setProperty("--i", i);
    li.innerHTML = `<span>${escapeHtml(f.name)}</span><b class="num">${fmt.format(f.grams)} g</b>`;
    return li;
  }));
  tags.hidden = false;
}

$("#calc").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  btn.classList.add("busy");
  btn.disabled = true;
  try {
    const first = !state.result;
    state.result = await api("/api/estimate", { photo: state.photo.id, foods: payload(), plate: plateMark() });
    renderResult(first);
  } catch (err) { toast(err.message, true); }
  btn.classList.remove("busy");
  updateCalc();
});

function renderResult(first) {
  const r = state.result;
  const el = $("#result");
  el.hidden = false;
  el.classList.remove("stale");
  countUp($("#kcal"), r.total.kcal);
  renderRing(r.total, first);
  renderTags(r);
  const named = r.foods.length;
  const showInvisible = r.invisible.kcal >= 1;  // the model often puts ~0 g there
  $("#hero-sub").textContent = `${fmt.format(r.total.grams)} g en el plato, entre ${named === 1 ? "1 alimento" : `${named} alimentos`}${showInvisible ? " y lo que no se ve" : ""}.`;
  const m = [["p", "Proteínas", "protein_g"], ["c", "Carbohidratos", "carb_g"], ["f", "Grasas", "fat_g"]];
  $("#macros").innerHTML = m.map(([c, lbl, k]) =>
    `<div class="macro ${c}"><div class="lbl">${lbl}</div><div class="val num">${fmt.format(r.total[k])} g<small>${fmt.format(r.total.share[k] * 100)}%</small></div></div>`).join("");
  $("#items-count").textContent = named === 1 ? "1 alimento" : `${named} alimentos`;
  $("#items").replaceChildren(...r.foods.map((f) => itemRow(f)), ...(showInvisible ? [itemRow(r.invisible, true)] : []));
  const save = $("#save");
  $("#save-note").textContent = r.can_save
    ? "Pesaste todo: este plato puede sumarse a tu set para medir el modelo."
    : "Si pesás cada alimento (opción «Lo pesé»), podés sumar este plato a tu set para medir el modelo.";
  $("#save-btn").disabled = !r.can_save;
  save.querySelector(".save-row").hidden = !r.can_save;
  if (first && window.innerWidth < 980) el.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
}

function itemRow(f, invisible = false) {
  const li = document.createElement("li");
  li.className = "item" + (invisible ? " invisible" : "");
  const how = invisible ? "Aceite, sal y lo que la foto no muestra; promedio estimado."
    : describeHow(f);
  const kcalP = f.protein_g * 4, kcalC = f.carb_g * 4, kcalF = f.fat_g * 9, sum = kcalP + kcalC + kcalF || 1;
  li.innerHTML = `
    <div class="item-top"><span class="item-name">${escapeHtml(f.name)}</span>
      <span class="item-kcal num">${fmt.format(f.kcal)}<small>kcal</small></span></div>
    <p class="item-how">${how}</p>
    ${invisible ? "" : `<div class="bar" role="img" aria-label="Proteínas ${fmt.format(f.protein_g)} g, carbohidratos ${fmt.format(f.carb_g)} g, grasas ${fmt.format(f.fat_g)} g">
      <span class="p" style="width:${kcalP / sum * 100}%"></span><span class="c" style="width:${kcalC / sum * 100}%"></span><span class="f" style="width:${kcalF / sum * 100}%"></span></div>
    <div class="legend num"><span class="p">Proteínas ${fmt1.format(f.protein_g)} g</span><span class="c">Carbohidratos ${fmt1.format(f.carb_g)} g</span><span class="f">Grasas ${fmt1.format(f.fat_g)} g</span></div>`}`;
  return li;
}

function describeHow(f) {
  const g = `<b class="num">${fmt.format(f.grams)} g</b>`;
  const model = f.model_grams != null ? ` La foto decía ${fmt.format(f.model_grams)} g.` : "";
  const src = f.source === "Tus valores" ? " Nutrientes: tus valores." : ` Nutrientes: ${escapeHtml(f.table_food)}, de ${escapeHtml(f.source)}.`;
  if (f.weighed) return `${g}, pesados.${model}${src}`;
  if (f.how.startsWith("cantidad")) {
    const calc = (f.how.match(/\((.*)\)$/)?.[1] || "").replace(" x ", " × ").replace(/(\d)\.(\d)/g, "$1,$2");
    // a unit weight far from what the photo shows usually means the wrong table food (packaged vs homemade)
    const off = f.model_grams > 0 && (f.grams / f.model_grams > 3 || f.grams / f.model_grams < 1 / 3);
    const warn = off ? ` <span class="warn-text">Revisá la comida de la tabla: su unidad no cuadra con lo que se ve en la foto.</span>` : "";
    return `${g}, por cantidad: ${escapeHtml(calc)}.${model}${src}${warn}`;
  }
  if (f.count != null) return `${g}, estimados por la foto: la tabla no tiene el peso de una unidad.${src}`;
  return `${g}, estimados por la foto.${src}`;
}

function countUp(el, target) {
  // a background tab pauses requestAnimationFrame: show the number at once there
  if (reduceMotion || document.hidden) { el.textContent = fmt.format(target); el.dataset.v = target; return; }
  const from = parseFloat(el.dataset.v || "0");
  const t0 = performance.now(), dur = 700;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = fmt.format(from + (target - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  el.dataset.v = target;
  requestAnimationFrame(step);
  // if frames never come (a hidden or throttled page), the final number still gets there
  setTimeout(() => { if (el.dataset.v == target) el.textContent = fmt.format(target); }, dur + 150);
}

$("#download").addEventListener("click", () => {
  const blob = new Blob([state.result.json], { type: "application/json" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "estimacion.json" });
  a.click();
  URL.revokeObjectURL(a.href);
});

for (const b of document.querySelectorAll("#save .seg button")) {
  b.addEventListener("click", () => {
    state.tag = b.dataset.tag;
    for (const x of document.querySelectorAll("#save .seg button")) x.setAttribute("aria-checked", String(x === b));
  });
}

$("#save-btn").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  btn.disabled = true;
  try {
    const r = await api("/api/save", { photo: state.photo.id, foods: payload(), tag: state.tag, plate: plateMark() });
    toast(`Plato guardado como ${r.plate}, con ${r.rows} ${r.rows === 1 ? "alimento" : "alimentos"}.`);
  } catch (err) { toast(err.message, true); btn.disabled = false; }
});

// ---------- start ----------
state.foods.push(newFood());
renderFoods();
(async () => {
  try { config = await api("/api/config"); } catch {}
  try { plates.list = await api("/api/plates"); } catch {}
  const last = store.get("estimador.plate");
  plates.selected = plates.list.some((p) => p.id === last) ? last : null;
  if (state.photo) renderPlates();
})();
