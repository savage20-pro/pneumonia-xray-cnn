// Forward pass of the trained CNN (pneumonia_cnn.keras) in plain JavaScript.
// Same layers as in the notebook:
// 3 x [Conv2D 3x3 "same" + ReLU -> MaxPool 2x2] -> Flatten -> Dense(128, ReLU) -> Dense(1, Sigmoid)
// Weights are exported from the Keras model to weights.bin (float16) + weights.json (shapes).

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

function loadWeights(buffer, meta) {
  const u16 = new Uint16Array(buffer);
  const W = {};
  for (const m of meta) {
    const a = new Float32Array(m.size);
    for (let i = 0; i < m.size; i++) a[i] = halfToFloat(u16[m.offset + i]);
    W[m.name] = { data: a, shape: m.shape };
  }
  return W;
}

// x: Float32Array H*W*C (HWC order), kernel shape [3,3,C,O]
function convRelu(x, H, Wd, C, k, b) {
  const O = k.shape[3], kd = k.data, out = new Float32Array(H * Wd * O);
  for (let y = 0; y < H; y++) {
    for (let xx = 0; xx < Wd; xx++) {
      const o0 = (y * Wd + xx) * O;
      for (let o = 0; o < O; o++) out[o0 + o] = b.data[o];
      for (let i = 0; i < 3; i++) {
        const yy = y + i - 1;
        if (yy < 0 || yy >= H) continue;
        for (let j = 0; j < 3; j++) {
          const xj = xx + j - 1;
          if (xj < 0 || xj >= Wd) continue;
          const in0 = (yy * Wd + xj) * C, k0 = (i * 3 + j) * C * O;
          for (let c = 0; c < C; c++) {
            const v = x[in0 + c];
            if (v === 0) continue;
            const kc = k0 + c * O;
            for (let o = 0; o < O; o++) out[o0 + o] += v * kd[kc + o];
          }
        }
      }
      for (let o = 0; o < O; o++) if (out[o0 + o] < 0) out[o0 + o] = 0;   // ReLU
    }
  }
  return out;
}

function maxPool(x, H, Wd, C) {
  const h = H / 2, w = Wd / 2, out = new Float32Array(h * w * C);
  for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) for (let c = 0; c < C; c++) {
    let m = -Infinity;
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
      const v = x[((2 * y + i) * Wd + (2 * xx + j)) * C + c];
      if (v > m) m = v;
    }
    out[(y * w + xx) * C + c] = m;
  }
  return out;
}

function dense(x, k, b, relu) {
  const [N, M] = k.shape, out = new Float32Array(M);
  for (let m = 0; m < M; m++) out[m] = b.data[m];
  for (let n = 0; n < N; n++) {
    const v = x[n];
    if (v === 0) continue;
    const r = n * M;
    for (let m = 0; m < M; m++) out[m] += v * k.data[r + m];
  }
  if (relu) for (let m = 0; m < M; m++) if (out[m] < 0) out[m] = 0;
  return out;
}

// img: Float32Array 128*128 with values 0-1. Returns probability of Pneumonia.
function predictPneumonia(img, W) {
  let x = img, H = 128, C = 1;
  for (let i = 0; i < 3; i++) {
    x = convRelu(x, H, H, C, W[`c${i}_k`], W[`c${i}_b`]);
    C = W[`c${i}_k`].shape[3];
    x = maxPool(x, H, H, C);
    H = H / 2;
  }
  x = dense(x, W.d0_k, W.d0_b, true);          // Flatten is the same HWC order as Keras
  const z = dense(x, W.d1_k, W.d1_b, false)[0];
  return 1 / (1 + Math.exp(-z));                // Sigmoid
}

if (typeof module !== "undefined") module.exports = { loadWeights, predictPneumonia };
