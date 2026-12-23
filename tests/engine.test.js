// node tests/engine.test.js : every cell of the browser version against its own backtest
const E = require("../web/engine.js");
let checked = 0, bad = 0;
for (let seed = 1; seed <= 6; seed++) {
  const n = 1500, G = 60, step = 0.06, p = E.market(n, seed, seed % 2 ? 3 : 0), s = E.zscore(p, 20), cost = seed % 3;
  if (seed > 4) for (let t = 20; t < n; t++) s[t] = Math.round(s[t] / step) * step;      // ties with the thresholds
  const w = new E.Sweep(n, G, step), z = new Float64Array(G * G);
  for (const stop of [400, n]) {
    w.reset(); w.run(s, p, cost, 0, stop); w.profit(p[stop - 1], z);
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) if (i + 1 >= j) {
      checked++; if (E.one(s.subarray(0, stop), p.subarray(0, stop), (i + 1) * step, j * step, cost).profit !== z[j * G + i]) bad++;
    }
  }
}
console.log(checked + " rules checked, " + bad + " differ");
process.exit(bad ? 1 : 0);
