// Trains the Find Your Fit sentiment head in a real browser (paste into the devtools console of any huggingface.co page).
// 1) samples labeled Amazon product reviews (SetFit/amazon_reviews_multi_en; 1-2 stars = negative, 3 = neutral, 4-5 = positive),
// 2) embeds them with the same Xenova/gte-small model the site uses (mean pooling + L2 norm, 384 dims),
// 3) trains a softmax-regression head with L2 regularization, picks the regularization strength on a validation split,
// 4) reports held-out test metrics and leaves the head JSON in window.__HEAD (copy it to assets/models/sentiment-head.json).
// Embeddings are checkpointed in IndexedDB so a page reload resumes instead of starting over.
window.__TR = { phase: 'start' };
(async () => {
  const S = window.__TR;
  const PER = { train: 900, validation: 200, test: 300 };
  const TOTAL = { train: 200000, validation: 5000, test: 5000 };
  const DS = 'SetFit/amazon_reviews_multi_en';
  const LABELS = ['negative', 'neutral', 'positive'];
  const cls = (l) => (l <= 1 ? 0 : l === 2 ? 1 : 2);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const db = await new Promise((res, rej) => { const q = indexedDB.open('fyf-train', 1); q.onupgradeneeded = () => q.result.createObjectStore('kv'); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
  const get = (k) => new Promise((res) => { const q = db.transaction('kv').objectStore('kv').get(k); q.onsuccess = () => res(q.result); q.onerror = () => res(undefined); });
  const put = (k, v) => new Promise((res) => { const t = db.transaction('kv', 'readwrite'); t.objectStore('kv').put(v, k); t.oncomplete = res; t.onerror = res; });
  try {
    async function rows(split, off) {
      for (let a = 0; a < 8; a++) {
        try { const r = await fetch(`https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(DS)}&config=default&split=${split}&offset=${off}&length=100`); if (r.ok) return (await r.json()).rows; } catch (e) { /* retry */ }
        await sleep(1500 * (a + 1));
      }
      return [];
    }
    async function sample(split, seed) {
      const cached = await get('data-' + split); if (cached) return cached;
      const b = [[], [], []]; const seen = new Set();
      const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
      while (b.some((x) => x.length < PER[split])) {
        const off = Math.floor(rand() * (TOTAL[split] - 100) / 100) * 100;
        if (seen.has(off)) continue; seen.add(off);
        for (const { row } of await rows(split, off)) { const c = cls(row.label); const t = String(row.text || '').trim(); if (t.length >= 15 && b[c].length < PER[split]) b[c].push({ t: t.slice(0, 400), y: c }); }
        S.phase = `fetch ${split} ${b.map((x) => x.length).join('/')}`;
      }
      const out = b.flat(); await put('data-' + split, out); return out;
    }
    const data = { train: await sample('train', 17), validation: await sample('validation', 23), test: await sample('test', 29) };
    S.phase = 'loading gte-small';
    const T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
    T.env.allowLocalModels = false;
    const ex = await T.pipeline('feature-extraction', 'Xenova/gte-small', { dtype: 'q8' });
    const X = {};
    const t0 = performance.now(); let done = 0;
    for (const split of ['train', 'validation', 'test']) {
      const rowsArr = data[split]; const vecs = [];
      for (let i = 0; i < rowsArr.length; i += 64) {
        const key = `emb-${split}-${i}`;
        let chunk = await get(key);
        if (!chunk) {
          chunk = [];
          for (let j = i; j < Math.min(i + 64, rowsArr.length); j += 8) {
            const o = await ex(rowsArr.slice(j, j + 8).map((r) => r.t), { pooling: 'mean', normalize: true });
            const d = o.dims[1];
            for (let r = 0; r < o.dims[0]; r++) chunk.push(Array.from(o.data.subarray(r * d, (r + 1) * d)));
            await sleep(15); // let the page breathe so tools and the UI stay responsive
          }
          await put(key, chunk);
        }
        vecs.push(...chunk); done += chunk.length;
        S.phase = `embed ${split} ${vecs.length}/${rowsArr.length}`;
        S.rate = (done / ((performance.now() - t0) / 1000)).toFixed(1) + ' texts/s';
      }
      X[split] = vecs;
    }
    // Softmax regression, full-batch Adam, L2 regularization chosen on the validation split.
    const d = 384, K = 3;
    const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
    const Y = { train: data.train.map((r) => r.y), validation: data.validation.map((r) => r.y), test: data.test.map((r) => r.y) };
    function train(lambda, epochs = 300) {
      const W = Array.from({ length: K }, () => new Float64Array(d)), b = new Float64Array(K);
      const mW = W.map(() => new Float64Array(d)), vW = W.map(() => new Float64Array(d)), mb = new Float64Array(K), vb = new Float64Array(K);
      const Xt = X.train, yt = Y.train, n = Xt.length, LR = 0.05;
      for (let ep = 1; ep <= epochs; ep++) {
        const gW = W.map(() => new Float64Array(d)), gb = new Float64Array(K);
        for (let i = 0; i < n; i++) {
          const x = Xt[i]; const z = W.map((w, c) => dot(w, x) + b[c]); const m = Math.max(...z);
          const e = z.map((v) => Math.exp(v - m)); const s = e[0] + e[1] + e[2];
          for (let c = 0; c < K; c++) { const g = e[c] / s - (c === yt[i] ? 1 : 0); gb[c] += g / n; const gw = gW[c]; for (let j = 0; j < d; j++) gw[j] += (g * x[j]) / n; }
        }
        for (let c = 0; c < K; c++) {
          for (let j = 0; j < d; j++) { const g = gW[c][j] + lambda * W[c][j]; mW[c][j] = 0.9 * mW[c][j] + 0.1 * g; vW[c][j] = 0.999 * vW[c][j] + 0.001 * g * g; W[c][j] -= LR * (mW[c][j] / (1 - 0.9 ** ep)) / (Math.sqrt(vW[c][j] / (1 - 0.999 ** ep)) + 1e-8); }
          mb[c] = 0.9 * mb[c] + 0.1 * gb[c]; vb[c] = 0.999 * vb[c] + 0.001 * gb[c] ** 2; b[c] -= LR * (mb[c] / (1 - 0.9 ** ep)) / (Math.sqrt(vb[c] / (1 - 0.999 ** ep)) + 1e-8);
        }
      }
      return { W, b };
    }
    function evaluate({ W, b }, split) {
      const conf = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      X[split].forEach((x, i) => { const z = W.map((w, c) => dot(w, x) + b[c]); conf[Y[split][i]][z.indexOf(Math.max(...z))]++; });
      const acc = (conf[0][0] + conf[1][1] + conf[2][2]) / X[split].length;
      const f1 = [0, 1, 2].map((c) => { const tp = conf[c][c], fp = conf[0][c] + conf[1][c] + conf[2][c] - tp, fn = conf[c][0] + conf[c][1] + conf[c][2] - tp; const p = tp / (tp + fp || 1), r = tp / (tp + fn || 1); return p + r ? 2 * p * r / (p + r) : 0; });
      return { accuracy: acc, macroF1: (f1[0] + f1[1] + f1[2]) / 3, f1, confusion: conf };
    }
    const sweep = [];
    let best = null;
    for (const lambda of [1e-4, 1e-3, 1e-2]) {
      S.phase = `train lambda=${lambda}`; await sleep(30);
      const m = train(lambda); const v = evaluate(m, 'validation');
      sweep.push({ lambda, valAccuracy: +v.accuracy.toFixed(4) });
      if (!best || v.accuracy > best.v.accuracy) best = { lambda, m, v };
    }
    const tr = evaluate(best.m, 'train'), te = evaluate(best.m, 'test');
    const r4 = (v) => Math.round(v * 1e4) / 1e4;
    window.__HEAD = {
      labels: LABELS,
      W: best.m.W.map((row) => Array.from(row, (v) => Math.round(v * 1e5) / 1e5)),
      b: Array.from(best.m.b, (v) => Math.round(v * 1e5) / 1e5),
      meta: {
        encoder: 'Xenova/gte-small (q8), mean pooling, L2-normalized, 384 dims',
        classifier: 'multinomial logistic regression (softmax), L2-regularized, full-batch Adam, 300 epochs',
        dataset: `${DS}: 1-2 stars = negative, 3 = neutral, 4-5 = positive; class-balanced random sample, reviews truncated to 400 characters`,
        trainSize: X.train.length, validationSize: X.validation.length, testSize: X.test.length,
        lambda: best.lambda, lambdaSweep: sweep,
        trainAccuracy: r4(tr.accuracy),
        testAccuracy: r4(te.accuracy), testMacroF1: r4(te.macroF1),
        testF1: { negative: r4(te.f1[0]), neutral: r4(te.f1[1]), positive: r4(te.f1[2]) },
        testConfusion: te.confusion, confusionNote: 'rows = true negative/neutral/positive, columns = predicted',
        chanceAccuracy: 0.3333,
        trainedWith: 'tests/fixtures/train-head-in-browser.js (Transformers.js 3.8.1 in Chrome)',
      },
    };
    window.__EX = ex;
    S.embedSecs = ((performance.now() - t0) / 1000).toFixed(0);
    S.phase = 'done';
  } catch (e) { S.phase = 'ERR ' + (e && e.message); }
})();
