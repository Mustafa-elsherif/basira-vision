// Basira in the browser: the same normalisation and network as the Python package.
// No library and no network request beyond loading the weights from this site.

const SIDE = 32, INNER = 20, THRESHOLD = 0.15, SAMPLES = 4;

function bilinear(img, h, w, y, x) {
  y = Math.min(Math.max(y, 0), h - 1);
  x = Math.min(Math.max(x, 0), w - 1);
  const y0 = Math.floor(y), x0 = Math.floor(x);
  const y1 = Math.min(y0 + 1, h - 1), x1 = Math.min(x0 + 1, w - 1);
  const fy = y - y0, fx = x - x0;
  const top = img[y0 * w + x0] * (1 - fx) + img[y0 * w + x1] * fx;
  const bottom = img[y1 * w + x0] * (1 - fx) + img[y1 * w + x1] * fx;
  return top * (1 - fy) + bottom * fy;
}

// img: Float32Array of h*w values in [0, 1], bright ink on a dark ground.
function normalize(img, h, w) {
  const out = new Float32Array(SIDE * SIDE);
  let top = h, bottom = -1, left = w, right = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (img[y * w + x] > THRESHOLD) {
        if (y < top) top = y;
        if (y > bottom) bottom = y;
        if (x < left) left = x;
        if (x > right) right = x;
      }
  if (bottom < 0) return out;
  const height = bottom - top + 1, width = right - left + 1;
  const side = Math.max(height, width);
  const y0 = top - (side - height) / 2, x0 = left - (side - width) / 2;
  const step = side / INNER, start = (SIDE - INNER) / 2;
  for (let i = 0; i < INNER; i++)
    for (let j = 0; j < INNER; j++) {
      let sum = 0;
      for (let a = 0; a < SAMPLES; a++)
        for (let b = 0; b < SAMPLES; b++) {
          const y = y0 + (i + (a + 0.5) / SAMPLES) * step - 0.5;
          const x = x0 + (j + (b + 0.5) / SAMPLES) * step - 0.5;
          if (y > -0.5 && y < h - 0.5 && x > -0.5 && x < w - 0.5) sum += bilinear(img, h, w, y, x);
        }
      out[(start + i) * SIDE + start + j] = sum / (SAMPLES * SAMPLES);
    }
  return out;
}

function decode(entry, key) {
  const raw = atob(entry[key]);
  const shape = entry[key + "_shape"];
  const count = shape.reduce((a, b) => a * b, 1);
  if (raw.length !== count * 4) throw new Error("a weight does not match its shape");
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const data = new Float32Array(bytes.buffer);
  if (!data.every(Number.isFinite)) throw new Error("invalid weight");
  return { data, shape };
}

function loadModel(payload) {
  if (payload.format !== "basira-1") throw new Error("unknown model format");
  if (payload.letters !== "ابتثجحخدذرزسشصضطظعغفقكلمنهوي" ||
      !Number.isFinite(payload.temperature) || payload.temperature <= 0)
    throw new Error("invalid alphabet or temperature");
  const expected = [[32,1,3,3],[32,32,3,3],null,[64,32,3,3],[64,64,3,3],
                    null,[128,64,3,3],null,[28,128]];
  if (!Array.isArray(payload.layers) || payload.layers.length !== expected.length)
    throw new Error("invalid layer count");
  expected.forEach((shape,i) => {
    const layer = payload.layers[i];
    const type = !shape ? "pool" : shape.length === 4 ? "conv" : "dense";
    if (layer.type !== type) throw new Error("unexpected layer type");
    if (!shape) return;
    if (JSON.stringify(shape) !== JSON.stringify(layer.weight_shape) ||
        JSON.stringify([shape[0]]) !== JSON.stringify(layer.bias_shape))
      throw new Error("invalid layer shape");
  });
  const layers = payload.layers.map((e) =>
    e.type === "pool" ? { type: "pool" } : { type: e.type, weight: decode(e, "weight"), bias: decode(e, "bias") });
  return { letters: [...payload.letters], temperature: payload.temperature, layers };
}

function conv(x, c, h, w, layer) {
  const [out, inn] = layer.weight.shape, k = layer.weight.data, bias = layer.bias.data;
  if (inn !== c) throw new Error("channel count does not match");
  const y = new Float32Array(out * h * w);
  for (let o = 0; o < out; o++) {
    const plane = o * h * w;
    for (let p = 0; p < h * w; p++) y[plane + p] = bias[o];
    for (let i = 0; i < c; i++) {
      const src = i * h * w, kern = (o * c + i) * 9;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const weight = k[kern + (dy + 1) * 3 + dx + 1];
          const ylo = Math.max(0, -dy), yhi = Math.min(h, h - dy);
          const xlo = Math.max(0, -dx), xhi = Math.min(w, w - dx);
          for (let r = ylo; r < yhi; r++) {
            const row = plane + r * w, from = src + (r + dy) * w + dx;
            for (let s = xlo; s < xhi; s++) y[row + s] += weight * x[from + s];
          }
        }
    }
    for (let p = 0; p < h * w; p++) if (y[plane + p] < 0) y[plane + p] = 0;
  }
  return y;
}

function pool(x, c, h, w) {
  const H = h >> 1, W = w >> 1, y = new Float32Array(c * H * W);
  for (let i = 0; i < c; i++)
    for (let r = 0; r < H; r++)
      for (let s = 0; s < W; s++) {
        const at = i * h * w + 2 * r * w + 2 * s;
        y[i * H * W + r * W + s] = Math.max(x[at], x[at + 1], x[at + w], x[at + w + 1]);
      }
  return y;
}

// Returns raw scores, one per letter.
function scores(model, image) {
  let x = image, c = 1, h = SIDE, w = SIDE;
  for (const layer of model.layers) {
    if (layer.type === "conv") { x = conv(x, c, h, w, layer); c = layer.weight.shape[0]; }
    else if (layer.type === "pool") { x = pool(x, c, h, w); h >>= 1; w >>= 1; }
    else {
      const mean = new Float32Array(c);
      for (let i = 0; i < c; i++) {
        let s = 0;
        for (let p = 0; p < h * w; p++) s += x[i * h * w + p];
        mean[i] = s / (h * w);
      }
      const [n] = layer.weight.shape, out = new Float32Array(n);
      for (let o = 0; o < n; o++) {
        let s = layer.bias.data[o];
        for (let i = 0; i < c; i++) s += layer.weight.data[o * c + i] * mean[i];
        out[o] = s;
      }
      return out;
    }
  }
  throw new Error("the model has no output layer");
}

function predict(model, image) {
  const raw = scores(model, image);
  const t = model.temperature, top = Math.max(...raw);
  const exp = Array.from(raw, (v) => Math.exp((v - top) / t));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map((v, i) => ({ letter: model.letters[i], probability: v / total }))
    .sort((a, b) => b.probability - a.probability);
}

const Basira = { normalize, loadModel, scores, predict };
if (typeof module !== "undefined") module.exports = Basira;
else globalThis.Basira = Basira;
