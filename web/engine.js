// The one-pass engine in plain JavaScript. Same method as everyrule/core.py: sell above the entry, buy below minus the entry.
(function (root) {
  "use strict";

  function Sweep(n, G, step) {           // thresholds: entry (i + 1) * step, exit j * step, for i, j in 0..G-1
    this.G = G; this.W = G + 1; this.step = step;
    this.d = new Float64Array(this.W * this.W);
    this.st = [new Int32Array(2 * G + 8), new Int32Array(2 * G + 8)];   // steps of each staircase: start, height
    this.reset();
  }
  Sweep.prototype.reset = function () {
    this.d.fill(0); this.m = [1, 1];
    for (const s of this.st) { s[0] = 0; s[1] = 0; }
    this.rects = 0;
  };
  Sweep.prototype.rect = function (b0, b1, a0, a1, w) {
    if (b0 >= b1 || a0 >= a1) return;
    const d = this.d, W = this.W; this.rects++;
    d[b0 * W + a0] += w; d[b1 * W + a0] -= w; d[b0 * W + a1] -= w; d[b1 * W + a1] += w;
  };
  // one bar for one leg. u: signal as this leg sees it. open/shut: cash when a position opens or closes
  Sweep.prototype.leg = function (g, u, open, shut) {
    const G = this.G, st = this.st[g]; let m = this.m[g];
    const h = this.step, q = u / h;
    let ia = Math.max(0, Math.min(G, Math.ceil(q) - 1));                 // entries below u
    let ib = Math.max(0, Math.min(G, Math.floor(q) + 1));                // exits at or below u
    while (ia < G && (ia + 1) * h < u) ia++; while (ia > 0 && ia * h >= u) ia--;
    while (ib < G && ib * h <= u) ib++; while (ib > 0 && (ib - 1) * h > u) ib--;
    let end = G;
    while (m && st[2 * m - 2] >= ib) { if (st[2 * m - 1]) this.rect(st[2 * m - 2], end, 0, st[2 * m - 1], shut); end = st[2 * m - 2]; m--; }
    if (m && ib < end && st[2 * m - 1]) this.rect(ib, end, 0, st[2 * m - 1], shut);
    if (ib < G && (!m || st[2 * m - 1])) { st[2 * m] = ib; st[2 * m + 1] = 0; m++; }
    if (ib > 0 && ia > 0) {
      let tail = -1; if (m && st[2 * m - 2] >= ib) { tail = st[2 * m - 2]; m--; }
      let first = -1; end = ib;
      while (m && st[2 * m - 1] < ia) { first = st[2 * m - 2]; this.rect(first, end, st[2 * m - 1], ia, open); end = first; m--; }
      if (first >= 0) { st[2 * m] = first; st[2 * m + 1] = ia; m++; }
      if (tail >= 0) { st[2 * m] = tail; st[2 * m + 1] = 0; m++; }
    }
    this.m[g] = m;
  };
  Sweep.prototype.run = function (s, p, cost, from, to) {
    for (let t = from; t < to; t++) {
      if (s[t] !== s[t]) continue;
      this.leg(0, s[t], p[t] - cost, -p[t] - cost);
      this.leg(1, -s[t], -p[t] - cost, p[t] - cost);
    }
  };
  // profit of every rule, with open positions valued at `now`. out[j * G + i] is exit j, entry i
  Sweep.prototype.profit = function (now, out) {
    const G = this.G, W = this.W, d = this.d, row = this.row || (this.row = new Float64Array(W));
    row.fill(0);
    for (let j = 0; j < G; j++) {
      let run = 0;
      for (let i = 0; i < G; i++) { run += d[j * W + i]; row[i] += run; out[j * G + i] = i + 1 >= j ? row[i] : NaN; }
    }
    for (let g = 0; g < 2; g++) {
      const st = this.st[g], w = g ? now : -now; let end = G;
      for (let k = this.m[g] - 1; k >= 0; k--) {
        for (let j = st[2 * k]; j < end; j++) for (let i = 0; i < st[2 * k + 1]; i++) out[j * G + i] += w;
        end = st[2 * k];
      }
    }
    return out;
  };

  // the ordinary backtest of one rule
  function one(s, p, a, b, cost, curve, pos) {
    let up = false, lo = false, g = 0, last = 0, k = 0;
    for (let t = 0, n = s.length; t < n; t++) {
      const u = s[t];
      if (u === u) {
        if (up) { if (u < b) up = false; } else if (u > a) { up = true; k++; }
        if (lo) { if (-u < b) lo = false; } else if (-u > a) { lo = true; k++; }
      }
      const now = (lo ? 1 : 0) - (up ? 1 : 0);
      if (curve) curve[t] = g;
      if (now !== last) g -= cost * Math.abs(now - last);
      if (t + 1 < n) g += now * (p[t + 1] - p[t]);
      if (pos) pos[t] = now;
      last = now;
    }
    if (curve) curve[s.length - 1] = g;
    return { profit: g, trades: k };
  }

  function random(seed) {                // mulberry32
    let a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function normal(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307179586 * r()); }

  function market(n, seed, pull) {       // whole-tick prices. pull: strength of the part that drifts back
    const r = random(seed), p = new Float64Array(n); let q = 0, x = 0;
    for (let t = 0; t < n; t++) { q += 4 * normal(r); x = 0.96 * x + pull * normal(r); p[t] = 10000 + Math.round(q + x); }
    return p;
  }
  function zscore(p, k) {                // standard deviations from the average of the last k prices
    const n = p.length, s = new Float64Array(n); let a = 0, b = 0; const c = p[0];
    for (let t = 0; t < n; t++) {
      const x = p[t] - c; a += x; b += x * x;
      if (t >= k) { const y = p[t - k] - c; a -= y; b -= y * y; }
      s[t] = t < k - 1 ? NaN : (x - a / k) / Math.sqrt(Math.max(b / k - (a / k) * (a / k), 1e-9));
    }
    return s;
  }
  function flip(p, r) {                  // same moves, random directions
    const q = new Float64Array(p.length); q[0] = p[0];
    for (let t = 1; t < p.length; t++) q[t] = q[t - 1] + (r() < 0.5 ? -1 : 1) * (p[t] - p[t - 1]);
    return q;
  }
  function top(z) { let k = -1, v = -Infinity; for (let i = 0; i < z.length; i++) if (z[i] > v) { v = z[i]; k = i; } return { k: k, v: v }; }

  // the two long jobs of the demo page, a little at a time. Each yields its progress
  function* work(m) {
    const t = performance.now(); let told = t, k = 0;
    if (m.job === "loop") {
      const G = m.G, z = new Float64Array(G * G).fill(NaN);
      for (let j = 0; j < G; j++) {
        for (let i = Math.max(0, j - 1); i < G; i++) { z[j * G + i] = one(m.s, m.p, (i + 1) * m.step, j * m.step, m.cost).profit; k++; }
        const now = performance.now(); if (now - told > 60) { told = now; yield { done: k, ms: now - t }; }
      }
      yield { done: k, ms: performance.now() - t, z: z };
    } else {
      const r = random(m.seed), w = new Sweep(m.p.length, m.G, m.step), z = new Float64Array(m.G * m.G);
      while (k < m.times) {
        const q = flip(m.p, r); w.reset(); w.run(zscore(q, m.look), q, m.cost, 0, q.length);
        yield { best: Math.max(0, top(w.profit(q[q.length - 1], z)).v), k: ++k, ms: performance.now() - t };
      }
    }
  }

  const api = { Sweep, one, market, zscore, flip, random, top, work };
  if (typeof module !== "undefined") module.exports = api; else root.everyrule = api;
})(typeof self !== "undefined" ? self : this);
