"use strict";
const E = everyrule, $ = id => document.getElementById(id), N = 20000, G = 300, STEP = 0.0134, LOOK = 50, SPAN = 700;
const css = getComputedStyle(document.documentElement), col = n => css.getPropertyValue("--" + n).trim();
const INK = col("ink"), SOFT = col("soft"), WIN = col("win"), LOSE = col("lose"), RULE = col("rule");
const fmt = x => (x < 0 ? "\u2212" : "") + Math.abs(Math.round(x)).toLocaleString("en-GB");
let seed = 11, pull = 3, cost = 1, p, s, at = 0, playing = 0, scale = 1, rule = { i: 149, j: 30 }, job = 0, worker = null;
const w = new E.Sweep(N, G, STEP), z = new Float64Array(G * G), curve = new Float64Array(N), pos = new Int8Array(N);
const pic = document.createElement("canvas"); pic.width = pic.height = G; const px = pic.getContext("2d"), img = px.createImageData(G, G);
$("rules").textContent = z.reduce((n, _, k) => n + (k % G + 1 >= Math.floor(k / G) ? 1 : 0), 0).toLocaleString("en-GB");

function fit(c) {
  const r = Math.min(devicePixelRatio || 1, 2), b = c.getBoundingClientRect(), W = Math.round(b.width * r), H = Math.round(b.height * r);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const x = c.getContext("2d"); x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, b.width, b.height); x.font = "400 14px Fira, sans-serif"; x.lineJoin = "round";
  return [x, b.width, b.height];
}
const mix = [[214, 58, 31], [240, 181, 166], [227, 231, 235], [163, 193, 236], [15, 95, 208]];
function paint() {
  const d = img.data;
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const v = z[j * G + i], o = ((G - 1 - i) * G + j) * 4;
    if (v !== v) { d[o + 3] = 0; continue; }
    const a = Math.max(-1, Math.min(1, v / scale)), u = (Math.sign(a) * Math.pow(Math.abs(a), .7) + 1) * 2, k = Math.min(3, Math.floor(u)), f = u - k;
    for (let c = 0; c < 3; c++) d[o + c] = mix[k][c] + (mix[k + 1][c] - mix[k][c]) * f;
    d[o + 3] = 255;
  }
  px.putImageData(img, 0, 0);
}
const box = { l: 46, b: 46, t: 4, r: 6 };
function drawMap() {
  const [x, W, H] = fit($("map")), w0 = W - box.l - box.r, h0 = H - box.t - box.b, X = j => box.l + j / G * w0, Y = i => box.t + h0 - i / G * h0;
  x.imageSmoothingEnabled = false; x.drawImage(pic, box.l, box.t, w0, h0);
  if (playing) for (const g of [0, 1]) {                      // the rules holding a position now
    const st = w.st[g]; if (!w.m[g]) continue;
    x.beginPath(); x.moveTo(X(0), Y(0)); let any = false;
    for (let k = 0; k < w.m[g]; k++) { const e = k + 1 < w.m[g] ? st[2 * k + 2] : G, h = st[2 * k + 1]; if (h) any = true; x.lineTo(X(st[2 * k]), Y(h)); x.lineTo(X(e), Y(h)); }
    x.lineTo(X(G), Y(0)); x.closePath(); if (!any) continue;
    x.save(); x.beginPath(); x.moveTo(X(0), Y(0)); x.lineTo(X(0), Y(G)); x.lineTo(X(G), Y(G)); x.closePath(); x.clip();
    x.beginPath(); x.moveTo(X(0), Y(0));
    for (let k = 0; k < w.m[g]; k++) { const e = k + 1 < w.m[g] ? st[2 * k + 2] : G, h = st[2 * k + 1]; x.lineTo(X(st[2 * k]), Y(h)); x.lineTo(X(e), Y(h)); }
    x.lineTo(X(G), Y(0)); x.closePath(); x.fillStyle = "rgba(28,36,48,.2)"; x.fill(); x.strokeStyle = INK; x.lineWidth = 2.5; x.stroke(); x.restore();
    x.fillStyle = INK; x.textAlign = "right"; x.fillText(g ? "outlined: rules that have bought" : "outlined: rules that have sold", X(G) - 2, Y(G * .3));
  }
  x.strokeStyle = INK; x.lineWidth = 1.5; x.beginPath(); x.moveTo(X(0), Y(0)); x.lineTo(X(0), Y(G)); x.moveTo(X(0), Y(0)); x.lineTo(X(G), Y(0)); x.stroke();
  x.fillStyle = SOFT; for (const v of [0, 1, 2, 3, 4]) { x.textAlign = "center"; x.fillText(v, X(v / STEP), H - box.b + 18); x.textAlign = "right"; x.fillText(v, box.l - 8, Y(v / STEP) + 5); }
  x.fillStyle = INK; x.textAlign = "center"; x.fillText("Exit: close when back inside this distance", box.l + w0 / 2, H - 6);
  x.save(); x.translate(14, box.t + h0 / 2); x.rotate(-Math.PI / 2); x.fillText("Entry: open beyond this distance", 0, 0); x.restore();
  const a = X(rule.j + .5), b = Y(rule.i + .5); x.beginPath(); x.arc(a, b, 7.5, 0, 7); x.lineWidth = 5; x.strokeStyle = "#fff"; x.stroke(); x.lineWidth = 2.5; x.strokeStyle = INK; x.stroke();
}
function drawSig() {
  const [x, W, H] = fit($("sig")), a = Math.max(0, Math.min(N - SPAN, Math.round(at - SPAN * .72))), X = t => 34 + (t - a) / SPAN * (W - 34), m = 4.3, Y = v => H / 2 - v / m * (H / 2 - 4);
  const A = (rule.i + 1) * STEP, B = rule.j * STEP;
  for (let t = a; t < a + SPAN; t++) if (pos[t] && (!playing || t < at)) { x.fillStyle = pos[t] < 0 ? "rgba(28,36,48,.16)" : "rgba(28,36,48,.16)"; const q = pos[t]; let e = t; while (e < a + SPAN && pos[e] === q && (!playing || e < at)) e++; x.fillRect(X(t), q < 0 ? 0 : H / 2, X(e) - X(t), H / 2); t = e; }
  x.fillStyle = SOFT; x.textAlign = "right"; for (const v of [-4, -2, 0, 2, 4]) x.fillText(v < 0 ? "\u2212" + -v : v, 26, Y(v) + (v === 4 ? 9 : v === -4 ? 1 : 5));
  const line = (v, dash, c) => { x.beginPath(); x.setLineDash(dash); x.strokeStyle = c; x.lineWidth = 1.6; x.moveTo(34, Y(v)); x.lineTo(W, Y(v)); x.stroke(); x.setLineDash([]); };
  line(A, [], INK); line(-A, [], INK); line(B, [5, 5], INK); line(-B, [5, 5], INK);
  x.beginPath(); x.strokeStyle = WIN; x.lineWidth = 1.7; let on = false;
  for (let t = a; t < a + SPAN && (!playing || t <= at); t++) { if (s[t] !== s[t]) continue; const y = Y(Math.max(-m, Math.min(m, s[t]))); on ? x.lineTo(X(t), y) : x.moveTo(X(t), y); on = true; } x.stroke();
  const tag = (txt, v) => { x.textAlign = "left"; const n = x.measureText(txt).width; x.fillStyle = "rgba(255,255,255,.88)"; x.fillRect(38, Y(v) - 18, n + 6, 17); x.fillStyle = INK; x.fillText(txt, 41, Y(v) - 5); };
  tag("sell above", A); if (A - B > .35) tag("buy back below", B); tag("buy below", -A);
}
function drawCum() {
  const [x, W, H] = fit($("cum")); let lo = 0, hi = 1; for (const v of curve) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const X = t => 34 + t / N * (W - 34), Y = v => H - 6 - (v - lo) / (hi - lo) * (H - 12), a = Math.max(0, Math.min(N - SPAN, Math.round(at - SPAN * .72)));
  x.fillStyle = "rgba(28,36,48,.12)"; x.fillRect(X(a), 0, Math.max(3, X(a + SPAN) - X(a)), H);
  x.strokeStyle = RULE; x.beginPath(); x.moveTo(34, Y(0)); x.lineTo(W, Y(0)); x.stroke(); x.fillStyle = SOFT; x.textAlign = "right"; x.fillText("0", 26, Y(0) + 5);
  x.beginPath(); x.strokeStyle = curve[N - 1] >= 0 ? WIN : LOSE; x.lineWidth = 1.8; const k = Math.ceil(N / W / 2);
  for (let t = 0; t < N && (!playing || t <= at); t += k) t ? x.lineTo(X(t), Y(curve[t])) : x.moveTo(X(t), Y(curve[t])); x.stroke();
}
function say() {
  const r = E.one(s, p, (rule.i + 1) * STEP, rule.j * STEP, cost, curve, pos);
  $("en").value = rule.i + 1; $("ex").value = rule.j; $("eno").textContent = ((rule.i + 1) * STEP).toFixed(2); $("exo").textContent = (rule.j * STEP).toFixed(2); $("feeo").textContent = cost;
  $("said").innerHTML = `Open beyond <b>${((rule.i + 1) * STEP).toFixed(2)}</b>, close inside <b>${(rule.j * STEP).toFixed(2)}</b>: ${r.profit < 0 ? "loss" : "profit"} of <b>${fmt(Math.abs(r.profit))}</b> over ${fmt(r.trades)} trades.`;
}
function draw() { drawMap(); drawSig(); drawCum(); }
function full() { w.reset(); w.run(s, p, cost, 0, N); w.profit(p[N - 1], z); }
function stop() { if (playing) { cancelAnimationFrame(playing); playing = 0; $("play").textContent = "Watch it fill in"; } }
function solve(keep) {
  stop(); full(); scale = 1; for (const v of z) if (Math.abs(v) > scale) scale = Math.abs(v);
  const b = E.top(z); scale = Math.max(1, Math.min(scale, Math.max(b.v, 1) * 1.6)); $("lo").textContent = "\u2212" + fmt(scale); $("hi").textContent = "+" + fmt(scale);
  if (!keep) { rule = { i: b.k % G, j: Math.floor(b.k / G) }; at = 5000; }
  say(); paint(); draw(); clear();
}
function fresh() { p = E.market(N, seed, pull); s = E.zscore(p, LOOK); solve(false); }
function choose(i, j) { rule.i = Math.max(0, Math.min(G - 1, i)); rule.j = Math.max(0, Math.min(G - 1, Math.min(j, rule.i + 1))); say(); draw(); }

function play() {
  if (playing) { solve(true); return; }
  w.reset(); at = LOOK - 1; let speed = 1, f = 0;
  const go = () => {
    const to = Math.min(N, at + Math.max(1, Math.round(speed))); w.run(s, p, cost, at, to); at = to; w.profit(p[to - 1], z);
    paint(); draw(); if (++f > 260) speed *= 1.035;
    if (at < N) playing = requestAnimationFrame(go); else { playing = 0; $("play").textContent = "Watch it fill in"; draw(); }
  };
  playing = requestAnimationFrame(go); $("play").textContent = "Skip to the end";
}
function clear() {
  job++; if (worker) { worker.terminate(); worker = null; }
  $("t1").textContent = $("t2").textContent = "not run yet"; $("b1").style.width = $("b2").style.width = "0"; $("same").textContent = ""; $("verdict").textContent = "";
  $("race").disabled = $("luck").disabled = false; fakes = []; hist();
}
function start(msg, on) {
  if (worker) { worker.terminate(); worker = null; }
  const me = ++job; let heard = false;
  const here = () => {                                       // no background worker allowed: do it on the page, in small slices
    const g = E.work(msg), slice = () => { const r = g.next(); if (r.done || me !== job) return; on(r.value); setTimeout(slice, 0); }; slice();
  };
  try {
    worker = new Worker("worker.js"); worker.onmessage = e => { heard = true; if (me === job) on(e.data); };
    worker.onerror = () => { if (!heard && me === job) { heard = true; here(); } }; worker.postMessage(msg);
  } catch (e) { here(); }
}
function race() {
  if (playing) solve(true);
  $("race").disabled = true; $("luck").disabled = false; let t = Infinity;
  for (let k = 0; k < 5; k++) { const a = performance.now(); full(); t = Math.min(t, performance.now() - a); }
  const mine = z.slice(), all = mine.reduce((n, v) => n + (v === v ? 1 : 0), 0); $("b1").style.width = "100%"; $("t1").textContent = t.toFixed(1) + " ms"; $("same").textContent = "";
  start({ job: "loop", s, p, G, step: STEP, cost }, m => {
    $("b2").style.width = 100 * m.done / all + "%"; $("t2").textContent = `${fmt(m.done)} rules, ${(m.ms / 1000).toFixed(1)} s`;
    if (m.z) { let bad = 0; for (let k = 0; k < mine.length; k++) if (mine[k] === mine[k] && mine[k] !== m.z[k]) bad++;
      $("same").textContent = `One pass was ${fmt(m.ms / t)} times faster. ${bad ? fmt(bad) + " answers differ." : `All ${fmt(all)} answers are identical.`}`; $("race").disabled = false; }
  });
}
let fakes = [];
function hist() {
  const [x, W, H] = fit($("hist")), real = Math.max(0, E.top(z).v), top = Math.max(real, ...fakes, 1) * 1.08, B = 44, n = new Array(B).fill(0); for (const v of fakes) n[Math.min(B - 1, Math.floor(v / top * B))]++;
  const m = Math.max(4, ...n), X = v => v / top * W; x.fillStyle = "#9aa5b3"; n.forEach((c, k) => x.fillRect(k * W / B + 1, H - 24 - c / m * (H - 64), W / B - 2, c / m * (H - 64)));
  x.strokeStyle = INK; x.lineWidth = 1.5; x.beginPath(); x.moveTo(0, H - 24); x.lineTo(W, H - 24); x.stroke(); x.fillStyle = SOFT; x.textAlign = "left"; x.fillText("0", 0, H - 6); x.textAlign = "right"; x.fillText("best profit found", W, H - 6);
  x.strokeStyle = WIN; x.lineWidth = 3; x.beginPath(); x.moveTo(X(real), 24); x.lineTo(X(real), H - 24); x.stroke(); x.fillStyle = WIN; x.textAlign = real / top > .5 ? "right" : "left"; x.fillText("these prices: " + fmt(real), X(real) + (real / top > .5 ? 2 : -1), 15);
}
function luck() {
  if (playing) solve(true); fakes = []; $("luck").disabled = true; $("race").disabled = false; const real = E.top(z).v;
  start({ job: "luck", p, G, step: STEP, cost, look: LOOK, times: 200, seed: seed + 99 }, m => {
    fakes.push(m.best); hist(); const beat = fakes.filter(v => v >= real).length;
    $("verdict").textContent = `${m.k} coin-flip versions, ${fmt(m.k * +$("rules").textContent.replace(/\D/g, ""))} backtests in ${(m.ms / 1000).toFixed(1)} s. The best rule did at least as well in ${beat} of them` + (m.k === 200 ? (beat <= 10 ? ", so luck alone rarely explains this one." : ", so this best rule could easily be luck.") : ".");
    if (m.k === 200) $("luck").disabled = false;
  });
}
const pick = e => { const b = $("map").getBoundingClientRect(), x = (e.clientX - b.left - box.l) / (b.width - box.l - box.r), y = 1 - (e.clientY - b.top - box.t) / (b.height - box.t - box.b); choose(Math.floor(y * G), Math.floor(x * G)); };
$("map").onpointerdown = e => { $("map").setPointerCapture(e.pointerId); pick(e); $("map").onpointermove = pick; }; $("map").onpointerup = $("map").onpointercancel = () => { $("map").onpointermove = null; };
$("map").onkeydown = e => { const d = { ArrowUp: [3, 0], ArrowDown: [-3, 0], ArrowLeft: [0, -3], ArrowRight: [0, 3] }[e.key]; if (d) { e.preventDefault(); choose(rule.i + d[0], rule.j + d[1]); } };
$("cum").onpointerdown = e => { if (playing) return; const b = $("cum").getBoundingClientRect(); at = (e.clientX - b.left - 34) / (b.width - 34) * N + SPAN * .22; draw(); };
$("en").oninput = e => choose(+e.target.value - 1, rule.j); $("ex").oninput = e => { const j = +e.target.value; if (rule.i + 1 < j) rule.i = j - 1; choose(rule.i, j); };
$("fee").oninput = e => { cost = +e.target.value; solve(true); };
$("play").onclick = play; $("race").onclick = race; $("luck").onclick = luck; $("new").onclick = () => { seed = (seed * 48271 + 11) % 2147483647; fresh(); };
$("best").onclick = () => { if (playing) solve(true); const b = E.top(z); choose(b.k % G, Math.floor(b.k / G)); };
for (const k of [0, 1]) $("k" + k).onclick = () => { pull = k ? 3 : 0; $("k1").setAttribute("aria-pressed", !!k); $("k0").setAttribute("aria-pressed", !k); fresh(); };
addEventListener("resize", () => { draw(); hist(); });
fresh(); if (document.fonts) document.fonts.ready.then(() => { draw(); hist(); });
