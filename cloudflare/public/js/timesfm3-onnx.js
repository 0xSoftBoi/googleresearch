/**
 * TimesFM-3 in the browser.
 *
 * Wraps the exported ONNX graph (scripts/export_onnx.py) with the same
 * pre/post-processing as timesfm3/forecaster.py: scale each series to zero
 * mean and unit variance in double precision, left-pad the context to a patch
 * multiple, crop history beyond the model's maximum context, roll the decode
 * forward for horizons beyond one pass (the model's own point forecasts become
 * context), map outputs back to original units, and repair quantile crossings.
 * The forecaster's detrend / symmetric / nonnegative / interpolate options are
 * Python-only.  Nothing leaves the page: the model file is fetched once and
 * every forecast runs in WebAssembly on the visitor's machine.
 *
 *   const model = await TimesFM3Browser.load({ort, modelUrl, metaUrl}, onProgress);
 *   const r = await model.forecast({targets: [[...]], horizon: 48});
 *   r.point[0], r.quantiles[0][step][q]
 */

const ROLE_TARGET = 0n, ROLE_PAST = 1n, ROLE_FUTURE = 2n;
const MAX_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/**
 * SeriesScale.fit without detrending: {center, scale, noise} from the finite
 * values of `context`. A constant context (standard deviation at most 16
 * epsilon of its largest magnitude) gets the unit 1 + |mean|, which the model's
 * own floor turns into narrow bands around the level; values within `noise` of
 * the center, the whole context included, are then to be read as the center.
 */
export function fitScale(context) {
  const x = context.filter(Number.isFinite);
  if (!x.length) return { center: 0, scale: 1, noise: 0 };
  const ref = x[x.length - 1];
  let largest = 0, peak = 0;
  for (const v of x) { largest = Math.max(largest, Math.abs(v)); peak = Math.max(peak, Math.abs(v - ref)); }
  const unit = peak || 1;
  let mean = 0, variance = 0;
  for (const v of x) mean += (v - ref) / unit / x.length;
  for (const v of x) variance += ((v - ref) / unit - mean) ** 2 / x.length;
  const center = ref + peak * mean, std = Math.sqrt(variance) * peak;
  const eps = 16 * Number.EPSILON * largest;
  if (std > eps) return { center, scale: std, noise: 0 };
  return { center, scale: 1 + Math.abs(center), noise: x.reduce((m, v) => Math.max(m, Math.abs(v - center)), eps) };
}

export class TimesFM3Browser {
  constructor(ort, session, meta) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.patch = meta.patch_len || 32;
    this.maxContext = meta.max_context_len || 2048;
    this.maxHorizon = meta.max_horizon_len || 256;
    this.levels = meta.quantiles || [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
  }

  /** ort: the onnxruntime-web module; onProgress(loadedBytes, totalBytes). */
  static async load({ ort, modelUrl, metaUrl, wasmPaths }, onProgress) {
    if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = Math.min(4, (navigator.hardwareConcurrency || 2));
    const meta = metaUrl ? await (await fetch(metaUrl)).json() : {};
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`model download failed: HTTP ${resp.status}`);
    const total = Number(resp.headers.get("content-length") || meta.onnx_bytes || 0);
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      if (onProgress) onProgress(loaded, total);
    }
    const buf = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    const session = await ort.InferenceSession.create(buf.buffer, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return new TimesFM3Browser(ort, session, meta);
  }

  async forecast({ targets, horizon, pastCovariates = [], futureCovariates = [], fixQuantileCrossing = true }) {
    if (!targets || !targets.length) throw new Error("At least one target series is required.");
    if (!(horizon > 0)) throw new Error("horizon must be positive.");
    // Values beyond float32, the model's input type, count as missing.
    const toArr = (s) => Float64Array.from(s, (v) => (v === null || v === undefined || Math.abs(v) > MAX_FLOAT32 ? NaN : Number(v)));
    const evolving = [...targets, ...pastCovariates].map(toArr);
    const known = futureCovariates.map(toArr);
    const context = evolving[0].length;
    for (const s of evolving) if (s.length !== context) throw new Error("All targets and past covariates must share one context length.");
    for (const s of known) if (s.length !== context + horizon) throw new Error(`Future covariates must cover context + horizon (${context + horizon} steps).`);

    // Statistics come from the context only, once; rolling chunks reuse them.
    const fit = (s) => fitScale(s.subarray(Math.max(0, context - this.maxContext), context));
    const apply = (s, m) => s.map((v) => (Math.abs(v - m.center) <= m.noise ? 0 : (v - m.center) / m.scale));
    const scales = evolving.map(fit);
    const knownScaled = known.map((s) => apply(s, fit(s)));

    const nTargets = targets.length;
    const pointChunks = [], quantChunks = [];
    let produced = 0;
    let ev = evolving.map((s, i) => Array.from(apply(s, scales[i])));
    while (produced < horizon) {
      const chunk = Math.min(horizon - produced, this.maxHorizon);
      const ctxLen = context + produced;
      const { point, quantiles } = await this._chunk(ev, nTargets, knownScaled.map((s) => Array.from(s.subarray(0, ctxLen + chunk))), chunk);
      pointChunks.push(point.slice(0, nTargets));
      quantChunks.push(quantiles.slice(0, nTargets));
      ev = ev.map((s, i) => s.concat(point[i]));
      produced += chunk;
    }
    const invert = (v, i) => v * scales[i].scale + scales[i].center;
    const point = pointChunks[0].map((_, i) => pointChunks.flatMap((c) => c[i].map((v) => invert(v, i))));
    let quantiles = quantChunks[0].map((_, i) => quantChunks.flatMap((c) => c[i].map((q) => q.map((v) => invert(v, i)))));
    if (fixQuantileCrossing) quantiles = quantiles.map((rows) => rows.map((q) => [...q].sort((a, b) => a - b)));
    return { point, quantiles, quantile_levels: this.levels };
  }

  async _chunk(evolving, nTargets, known, chunk) {
    const P = this.patch, context = evolving[0].length;
    const paddedContext = Math.min(this.maxContext, Math.ceil(context / P) * P);
    const leftPad = paddedContext - Math.min(context, paddedContext);
    const crop = Math.max(0, context - paddedContext);
    const hp = Math.ceil(chunk / P);
    const total = paddedContext + hp * P;
    const n = evolving.length + known.length;
    const values = new Float32Array(n * total);
    const observed = new Uint8Array(n * total);
    const roles = new BigInt64Array(n);
    const put = (row, t, v) => { const i = row * total + t; if (Number.isFinite(v)) { values[i] = v; observed[i] = 1; } };
    evolving.forEach((s, row) => { roles[row] = row < nTargets ? ROLE_TARGET : ROLE_PAST; for (let k = crop; k < context; k++) put(row, leftPad + (k - crop), s[k]); });
    known.forEach((s, j) => { const row = evolving.length + j; roles[row] = ROLE_FUTURE; for (let k = crop; k < context; k++) put(row, leftPad + (k - crop), s[k]); for (let k = 0; k < chunk; k++) put(row, paddedContext + k, s[context + k]); });
    const T = this.ort.Tensor;
    const feeds = {
      values: new T("float32", values, [1, n, total]),
      observed: new T("bool", observed, [1, n, total]),
      roles: new T("int64", roles, [1, n]),
      horizon_patches: new T("int64", BigInt64Array.from([BigInt(hp)]), [1]),
    };
    const out = await this.session.run(feeds);
    const pt = out.point.data, qt = out.quantiles.data, Q = this.levels.length;
    const rows = evolving.length, start = paddedContext;
    const point = [], quantiles = [];
    for (let r = 0; r < rows; r++) {
      const p = new Array(chunk), q = new Array(chunk);
      for (let k = 0; k < chunk; k++) {
        p[k] = pt[r * total + start + k];
        const base = ((r * total) + start + k) * Q;
        q[k] = Array.from(qt.subarray(base, base + Q));
      }
      point.push(p); quantiles.push(q);
    }
    return { point, quantiles };
  }
}
