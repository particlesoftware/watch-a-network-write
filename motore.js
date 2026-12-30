// A tiny GPT (6 layers, 256 wide, 8 heads, 1024 neurons per layer, about 5 million numbers) that runs in the browser.
// Reads bytes (letters), writes bytes. Plain JavaScript, no libraries. Particle Software, 2026.
(function (root) {
  "use strict";
  const D = 256, H = 8, DH = 32, NL = 6, FF = 1024;

  function half2float(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024)
             : e === 31 ? (f ? NaN : s * Infinity)
             : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  function erf(x) { // Abramowitz and Stegun 7.1.26
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function layerNorm(x, w, b) {
    let m = 0; for (let i = 0; i < D; i++) m += x[i]; m /= D;
    let v = 0; for (let i = 0; i < D; i++) { const d = x[i] - m; v += d * d; } v /= D;
    const r = 1 / Math.sqrt(v + 1e-5), y = new Float32Array(D);
    for (let i = 0; i < D; i++) y[i] = (x[i] - m) * r * w[i] + b[i];
    return y;
  }

  function matvec(W, b, x, rows, cols) { // W rows x cols, row-major
    const y = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = b ? b[r] : 0; const o = r * cols;
      for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
      y[r] = s;
    }
    return y;
  }

  function Net(index, buffer) {
    const u16 = new Uint16Array(buffer), P = {};
    for (const k in index) { const e = index[k]; P[k] = half2float(u16.subarray(e.offset, e.offset + e.n)); }
    this.P = P;
    this.silenced = Array.from({ length: NL }, () => new Set());
    this.reset();
  }

  Net.prototype.reset = function () {
    this.K = Array.from({ length: NL }, () => []);
    this.V = Array.from({ length: NL }, () => []);
    this.t = 0;
  };

  // One step: feed one byte, get the scores for the next byte plus what every neuron did.
  Net.prototype.step = function (byte) {
    const P = this.P, t = this.t;
    if (t >= 512) throw new Error("the network can hold 512 letters");
    let h = new Float32Array(D);
    for (let i = 0; i < D; i++) h[i] = P["te.weight"][byte * D + i] + P["pe.weight"][t * D + i];
    const neurons = [], heads = [];
    for (let l = 0; l < NL; l++) {
      const p = "b." + l + ".";
      const y = layerNorm(h, P[p + "l1.weight"], P[p + "l1.bias"]);
      const qkv = matvec(P[p + "at.in_proj_weight"], P[p + "at.in_proj_bias"], y, 3 * D, D);
      const q = qkv.subarray(0, D), k = qkv.slice(D, 2 * D), v = qkv.slice(2 * D, 3 * D);
      this.K[l].push(k); this.V[l].push(v);
      const o = new Float32Array(D), look = [];
      for (let hh = 0; hh < H; hh++) {
        const base = hh * DH, sc = new Float32Array(t + 1); let mx = -Infinity;
        for (let j = 0; j <= t; j++) {
          let s = 0; const kj = this.K[l][j];
          for (let c = 0; c < DH; c++) s += q[base + c] * kj[base + c];
          sc[j] = s / Math.sqrt(DH); if (sc[j] > mx) mx = sc[j];
        }
        let z = 0; for (let j = 0; j <= t; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
        let best = 0;
        for (let j = 0; j <= t; j++) {
          sc[j] /= z; if (sc[j] > sc[best]) best = j;
          const vj = this.V[l][j];
          for (let c = 0; c < DH; c++) o[base + c] += sc[j] * vj[base + c];
        }
        look.push({ pos: best, weight: sc[best] });
      }
      heads.push(look);
      const att = matvec(P[p + "at.out_proj.weight"], P[p + "at.out_proj.bias"], o, D, D);
      for (let i = 0; i < D; i++) h[i] += att[i];
      const z2 = layerNorm(h, P[p + "l2.weight"], P[p + "l2.bias"]);
      const pre = matvec(P[p + "ff.0.weight"], P[p + "ff.0.bias"], z2, FF, D);
      const a = new Float32Array(FF);
      for (let i = 0; i < FF; i++) a[i] = this.silenced[l].has(i) ? 0 : gelu(pre[i]);
      neurons.push(a);
      const f = matvec(P[p + "ff.2.weight"], P[p + "ff.2.bias"], a, D, FF);
      for (let i = 0; i < D; i++) h[i] += f[i];
    }
    const logits = matvec(P["out.weight"], null, layerNorm(h, P["ln.weight"], P["ln.bias"]), 256, D);
    this.t++;
    return { logits, neurons, heads };
  };

  function softmax(logits, temperature) {
    const T = Math.max(temperature, 1e-6), p = new Float32Array(logits.length);
    let mx = -Infinity; for (const x of logits) if (x > mx) mx = x;
    let z = 0; for (let i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - mx) / T); z += p[i]; }
    for (let i = 0; i < p.length; i++) p[i] /= z;
    return p;
  }

  function rng(seed) { // mulberry32: same seed, same text
    let a = seed >>> 0;
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  root.Rete = { Net, softmax, rng, NL, FF, H };
})(typeof window !== "undefined" ? window : globalThis);
