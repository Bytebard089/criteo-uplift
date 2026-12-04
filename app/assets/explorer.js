// Streamlit can run this script before it attaches the HTML, so wait for the elements first.
// Never write anything tag-like (a "<" followed by a letter or "/") in this file: Streamlit's
// sanitiser (DOMPurify) deletes any script whose text looks like markup. tests/test_app.py checks.
(function waitForExplorer(tries = 0) {
  const root = document.getElementById("cu-explorer");
  if (!root || !document.getElementById("cu-data")) {
    if (tries < 200) requestAnimationFrame(() => waitForExplorer(tries + 1));
    return;
  }
  if (root.dataset.ready) return;
  root.dataset.ready = "1";
  initExplorer(root);
})();

function initExplorer(root) {

  const data = JSON.parse(document.getElementById("cu-data").textContent);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  // Best model first in the legend; the others keep their order.
  const MODELS = data.models
    .filter((m) => m !== "Random")
    .sort((a, b) => (b === data.outcomes.visit.best) - (a === data.outcomes.visit.best));
  const UNIT = { visit: "visits", conversion: "conversions" };
  const state = { outcome: "visit", share: 0.2, model: data.outcomes.visit.best, shownK: 120 };

  const $ = (id) => document.getElementById(id);
  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const curve = (o, m) => data.outcomes[o].curves[m].budget_per_100k;
  const shares = data.outcomes.visit.curves.shares;
  const at = (arr, s) => {
    // The evaluation exported values on a 1%-step grid; the slider moves in the same steps.
    const i = Math.min(shares.length - 1, Math.max(0, Math.round(s * 100) - 1));
    return arr[i];
  };

  /* ---------- Crowd: real users ranked by predicted uplift ---------- */
  const canvas = $("cu-canvas");
  const ctx = canvas.getContext("2d");
  const N = 600;
  let cols = 24, cell = 10, dpr = 1, width = 0, height = 0;
  const dots = Array.from({ length: N }, () => ({ phase: Math.random() * Math.PI * 2, flash: 0 }));
  let strength = [];

  function setStrength() {
    // How strongly each user is expected to respond: their rank-normalised predicted uplift (negative = 0).
    const c = data.outcomes[state.outcome].crowd;
    $("cu-crowd-model").textContent = data.outcomes[state.outcome].best;
    const hi = Math.max(...c);
    strength = c.map((v) => Math.max(0, v) / (hi || 1));
  }

  function layout() {
    width = canvas.clientWidth;
    cols = 30; // 20 rows of 30 keeps the crowd about as tall as the chart beside it
    cell = width / cols;
    height = Math.ceil(N / cols) * cell;
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function draw(time) {
    ctx.clearRect(0, 0, width, height);
    const k = state.shownK;
    const moving = !reduce.matches;
    for (let i = 0; i < N; i++) {
      const d = dots[i];
      const col = i % cols, row = Math.floor(i / cols);
      const drift = moving ? Math.sin(time * 0.0005 + d.phase) * cell * 0.07 : 0;
      const x = (col + 0.5) * cell + drift;
      const y = (row + 0.5) * cell + (moving ? Math.cos(time * 0.0004 + d.phase) * cell * 0.07 : 0);
      const on = i < k;
      const r = cell * 0.24;
      if (on && d.flash > 0) {
        // A response ring: grows and fades, more often for users with higher predicted uplift.
        ctx.beginPath();
        ctx.arc(x, y, r * (1 + 1.6 * (1 - d.flash)), 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(194, 65, 12, ${0.55 * d.flash})`;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, on ? r : r * 0.78, 0, Math.PI * 2);
      ctx.fillStyle = on ? "#c2410c" : "rgba(28, 39, 51, 0.22)";
      ctx.fill();
    }
    // The cutoff: a stepped line after the last targeted user.
    const kc = Math.max(0, Math.min(N, Math.round(k)));
    const row = Math.floor(kc / cols), col = kc % cols;
    ctx.beginPath();
    ctx.moveTo(0, (row + (col ? 1 : 0)) * cell);
    if (col) {
      ctx.lineTo(col * cell, (row + 1) * cell);
      ctx.lineTo(col * cell, row * cell);
      ctx.lineTo(width, row * cell);
    } else {
      ctx.lineTo(width, row * cell);
    }
    ctx.strokeStyle = "#1c2733";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  let running = true, visible = true, last = 0;
  function frame(time) {
    const dt = Math.min(64, time - last || 16);
    last = time;
    const target = state.share * N;
    state.shownK += (target - state.shownK) * Math.min(1, dt / 120);
    if (Math.abs(target - state.shownK) < 0.3) state.shownK = target;
    for (let i = 0; i < Math.round(state.shownK); i++) {
      const d = dots[i];
      if (d.flash > 0) d.flash = Math.max(0, d.flash - dt / 900);
      else if (Math.random() < strength[i] * dt * 0.00035) d.flash = 1;
    }
    draw(time);
    if (running && visible && !reduce.matches) requestAnimationFrame(frame);
  }
  function kick() {
    if (reduce.matches) { state.shownK = state.share * N; draw(0); return; }
    if (running && visible) requestAnimationFrame((t) => { last = t; frame(t); });
  }
  const io = new IntersectionObserver((es) => {
    const was = visible;
    visible = es[0].isIntersecting;
    if (visible && !was) kick();
  });
  io.observe(canvas);
  document.addEventListener("visibilitychange", () => {
    running = !document.hidden;
    if (running) kick();
  });

  /* ---------- Chart: extra outcomes per 100K users ---------- */
  // Built here because Streamlit's HTML sanitiser strips inline SVG.
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 560 340");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Extra outcomes caused per 100,000 people, by share of people shown the ad, for each method and for random targeting");
  svg.id = "cu-svg";
  $("cu-chart").prepend(svg);
  const M = { l: 58, r: 16, t: 14, b: 40 }, W = 560, H = 340;
  const el = (name, attrs, parent) => {
    const n = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    (parent || svg).appendChild(n);
    return n;
  };
  const xs = (s) => M.l + s * (W - M.l - M.r);
  const groups = {};
  const ymaxOf = {};

  function niceMax(v) {
    const p = 10 ** Math.floor(Math.log10(v));
    return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v);
  }

  for (const o of ["visit", "conversion"]) {
    const all = MODELS.map((m) => Math.max(...curve(o, m)));
    const ymax = niceMax(Math.max(...all, ...data.outcomes[o].curves.random_per_100k) * 1.05);
    ymaxOf[o] = ymax;
    const ys = (v) => H - M.b - (v / ymax) * (H - M.t - M.b);
    const g = el("g", { class: "cu-series", "data-outcome": o });
    for (let i = 0; i <= 4; i++) {
      const v = (ymax * i) / 4;
      el("line", { x1: M.l, x2: W - M.r, y1: ys(v), y2: ys(v), class: "cu-gridline" }, g);
      const tx = el("text", { x: M.l - 8, y: ys(v) + 4, class: "cu-tick", "text-anchor": "end" }, g);
      tx.textContent = fmt(v);
    }
    const path = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${xs(shares[i]).toFixed(1)},${ys(v).toFixed(1)}`).join("");
    el("path", { d: `M${xs(0)},${ys(0)}` + path(data.outcomes[o].curves.random_per_100k).replace(/^M/, "L"),
      class: "cu-line cu-random" }, g);
    for (const m of MODELS) {
      el("path", { d: `M${xs(0)},${ys(0)}` + path(curve(o, m)).replace(/^M/, "L"), class: "cu-line",
        stroke: data.colors[m], "data-model": m }, g);
    }
    groups[o] = { g, ys };
  }
  for (const s of [0, 0.25, 0.5, 0.75, 1]) {
    const tx = el("text", { x: xs(s), y: H - M.b + 18, class: "cu-tick", "text-anchor": "middle" });
    tx.textContent = `${s * 100}%`;
  }
  el("line", { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, class: "cu-axis" });
  const xlab = el("text", { x: (M.l + W - M.r) / 2, y: H - 4, class: "cu-axislabel", "text-anchor": "middle" });
  xlab.textContent = "Share of people shown the ad";

  // Cursor and markers move by transform only.
  const cursor = el("g", { class: "cu-cursor" });
  el("line", { x1: 0, x2: 0, y1: M.t, y2: H - M.b }, cursor);
  const markers = {};
  for (const m of [...MODELS, "Random"]) {
    markers[m] = el("circle", { r: m === "Random" ? 3.5 : 4.5, cx: 0, cy: 0, class: "cu-marker",
      fill: m === "Random" ? "#a8a29e" : data.colors[m], "data-model": m });
  }

  /* ---------- Legend: picks the model the readout follows ---------- */
  const legend = $("cu-legend");
  for (const m of MODELS) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.model = m;
    b.setAttribute("aria-pressed", String(m === state.model));
    const swatch = document.createElement("i");
    swatch.style.background = data.colors[m];
    b.append(swatch, m);
    legend.appendChild(b);
    b.addEventListener("click", () => { state.model = m; update(); });
    b.addEventListener("pointerenter", () => { svg.dataset.focus = m; svg.classList.add("is-focus"); });
    b.addEventListener("pointerleave", () => { svg.classList.remove("is-focus"); });
    b.addEventListener("focus", () => { svg.dataset.focus = m; svg.classList.add("is-focus"); });
    b.addEventListener("blur", () => { svg.classList.remove("is-focus"); });
  }
  const r = document.createElement("span");
  r.className = "cu-legend-random";
  r.append(document.createElement("i"), "Random targeting");
  legend.appendChild(r);

  /* ---------- Readout with a counting tween ---------- */
  let shown = 0, tweenId = 0;
  function tweenTo(target) {
    const from = shown, start = performance.now(), id = ++tweenId;
    if (reduce.matches) { shown = target; $("cu-n").textContent = fmt(target); return; }
    const step = (now) => {
      if (id !== tweenId) return;
      const p = Math.min(1, (now - start) / 420);
      shown = from + (target - from) * (1 - (1 - p) ** 3);
      $("cu-n").textContent = fmt(shown);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function update() {
    const o = state.outcome, s = state.share;
    $("cu-share-out").textContent = `${Math.round(s * 100)}%`;
    $("cu-share").setAttribute("aria-valuetext", `${Math.round(s * 100)}% of people`);
    for (const [k, v] of Object.entries(groups)) v.g.classList.toggle("is-on", k === o);
    for (const b of root.querySelectorAll(".cu-toggle button")) b.setAttribute("aria-pressed", String(b.dataset.outcome === o));
    for (const b of legend.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.model === state.model));
    svg.dataset.selected = state.model;

    cursor.style.transform = `translateX(${xs(s)}px)`;
    const ys = groups[o].ys;
    for (const m of [...MODELS, "Random"]) {
      const arr = m === "Random" ? data.outcomes[o].curves.random_per_100k : curve(o, m);
      markers[m].style.transform = `translate(${xs(s)}px, ${ys(at(arr, s))}px)`;
    }

    const mine = at(curve(o, state.model), s);
    const rand = at(data.outcomes[o].curves.random_per_100k, s);
    $("cu-unit").textContent = UNIT[o];
    $("cu-cap-unit").textContent = UNIT[o];
    $("cu-model").textContent = state.model;
    tweenTo(mine);
    const cmp = $("cu-compare");
    if (s >= 0.995) {
      cmp.textContent = "At 100% everyone sees the ad, so every model earns the same: the ranking only matters when the budget is limited.";
    } else {
      const ratio = rand > 0 ? mine / rand : 0;
      cmp.textContent = `Showing the same number of ads at random would cause ${fmt(rand)}. ` +
        (ratio >= 1.05 ? `Targeting by uplift gets ${ratio.toFixed(1)}× as many from the same budget.`
          : "Here targeting by uplift does no better than random.");
    }
    if (reduce.matches) draw(0);
  }

  /* ---------- Wiring ---------- */
  $("cu-share").addEventListener("input", (e) => { state.share = e.target.value / 100; update(); kick(); });
  for (const b of root.querySelectorAll(".cu-toggle button")) {
    b.addEventListener("click", () => {
      state.outcome = b.dataset.outcome;
      setStrength();
      canvas.classList.remove("is-swap");
      void canvas.offsetWidth;
      canvas.classList.add("is-swap");
      update();
      kick();
    });
  }
  reduce.addEventListener("change", () => { update(); kick(); });
  new ResizeObserver(() => { layout(); draw(performance.now()); }).observe(canvas);

  setStrength();
  layout();
  update();
  kick();
}
