// In-browser NLP for the Find Your Fit page. No server and no API calls: Transformers.js runs the models
// with ONNX Runtime Web (WebAssembly) in the visitor's browser. The library comes from jsDelivr and the model
// weights from the Hugging Face Hub; the browser caches both after the first visit.
//
//  - Sentence embeddings: Xenova/gte-small (int8-quantized, ~34 MB), mean pooling + L2 norm -> 384 dims
//    (chosen over all-MiniLM-L6-v2 and bge-small-en-v1.5 after a side-by-side test on this catalog; see README)
//  - Semantic search: cosine similarity between the query embedding and every catalog embedding
//  - 2D map: PCA of the 30 catalog embeddings (top-2 principal components); the query uses the same projection
//  - Sentiment: multinomial logistic regression (softmax) trained on gte-small embeddings of Amazon product reviews
//    (1-2 stars negative, 3 neutral, 4-5 positive); weights are a few KB of static JSON

import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

export const EMBED_MODEL = 'Xenova/gte-small';

env.allowLocalModels = false; // models come from the Hugging Face Hub, not from this site's /models/ path
env.useBrowserCache = true;   // cached in the Cache API after the first download

let extractor = null;
let classifier = null;
let classifierPromise = null;
let catalog = [];
let byId = new Map();
let items = [];          // [{ id, embedding, x, y }]
let pca = null;          // { mean, components: [pc1, pc2], explained: [r1, r2] }
let initPromise = null;

// Turns per-file download events from Transformers.js into one 0..1 progress value.
function progressTracker(onProgress, stage, label) {
  const files = new Map();
  return (e) => {
    if (e.status !== 'progress' || !e.total) return;
    files.set(e.file, { loaded: e.loaded, total: e.total });
    let loaded = 0, total = 0;
    for (const f of files.values()) { loaded += f.loaded; total += f.total; }
    const p = total ? loaded / total : 0;
    onProgress({ stage, progress: p, message: `${label}… ${Math.round(p * 100)}%` });
  };
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

async function embedMany(texts) {
  const out = await extractor(texts, { pooling: 'mean', normalize: true });
  const [n, d] = out.dims;
  return Array.from({ length: n }, (_, r) => Array.from(out.data.subarray(r * d, (r + 1) * d)));
}

async function embed(text) {
  return (await embedMany([String(text)]))[0];
}

// Text that represents a listing for embedding.
export const itemText = (it) => `${it.title}. ${it.description} Tags: ${(it.tags || []).join(', ')}.`;

// Top-2 principal components by power iteration with deflation. X: n x d rows.
export function fitPCA(X) {
  const n = X.length, d = X[0].length;
  const mean = new Array(d).fill(0);
  for (const v of X) for (let j = 0; j < d; j++) mean[j] += v[j] / n;
  const C = X.map((v) => v.map((x, j) => x - mean[j]));
  const components = [];
  for (let k = 0; k < 2; k++) {
    let w = Array.from({ length: d }, (_, j) => Math.sin(j + 1 + 7 * k)); // deterministic start
    for (let it = 0; it < 300; it++) {
      const s = C.map((r) => dot(r, w));
      let next = new Array(d).fill(0);
      C.forEach((r, i) => { for (let j = 0; j < d; j++) next[j] += r[j] * s[i]; });
      for (const p of components) { const c = dot(next, p); next = next.map((x, j) => x - c * p[j]); }
      const norm = Math.hypot(...next) || 1;
      next = next.map((x) => x / norm);
      const delta = next.reduce((a, x, j) => a + Math.abs(x - w[j]), 0);
      w = next;
      if (delta < 1e-9) break;
    }
    // Stable sign, so the map does not flip between visits.
    const big = w.reduce((m, x, j) => (Math.abs(x) > Math.abs(w[m]) ? j : m), 0);
    components.push(w[big] < 0 ? w.map((x) => -x) : w);
  }
  const total = C.reduce((a, r) => a + dot(r, r), 0) || 1;
  const explained = components.map((p) => C.reduce((a, r) => a + dot(r, p) ** 2, 0) / total);
  return { mean, components, explained };
}

function project(vec) {
  const c = vec.map((v, i) => v - pca.mean[i]);
  return { x: dot(c, pca.components[0]), y: dot(c, pca.components[1]) };
}

export function init(onProgress = () => {}) {
  if (!initPromise) initPromise = doInit(onProgress).catch((err) => { initPromise = null; throw err; });
  return initPromise;
}

async function doInit(onProgress) {
  onProgress({ stage: 'catalog', progress: 0, message: 'Loading catalog…' });
  const res = await fetch(new URL('../data/catalog.json', import.meta.url));
  if (!res.ok) throw new Error(`Could not load the catalog (HTTP ${res.status})`);
  catalog = await res.json();
  byId = new Map(catalog.map((it) => [it.id, it]));

  onProgress({ stage: 'embedder', progress: 0, message: 'Loading language model… 0%' });
  extractor = await pipeline('feature-extraction', EMBED_MODEL, {
    dtype: 'q8',
    progress_callback: progressTracker(onProgress, 'embedder', 'Loading language model'),
  });

  onProgress({ stage: 'catalog', progress: 1, message: 'Embedding the catalog…' });
  const vectors = [];
  for (let i = 0; i < catalog.length; i += 10) vectors.push(...(await embedMany(catalog.slice(i, i + 10).map(itemText))));
  pca = fitPCA(vectors);
  items = catalog.map((it, i) => ({ id: it.id, embedding: vectors[i], ...project(vectors[i]) }));
  onProgress({ stage: 'ready', progress: 1, message: 'Ready' });
}

export function getCatalog() { return catalog; }

export function catalogPoints() { return items.map(({ id, x, y }) => ({ id, x, y })); }

export function mapInfo() { return pca ? { explained: pca.explained.slice() } : null; }

export async function search(query, k = 6) {
  const q = await embed(query);
  // Both vectors are L2-normalized, so the dot product is the cosine similarity.
  const results = items
    .map(({ id, embedding }) => ({ item: byId.get(id), score: dot(q, embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
  return { results, queryPoint: project(q) };
}

// Sentiment = a small softmax-regression head trained on gte-small embeddings of labeled product reviews
// (weights in assets/models/sentiment-head.json, a few KB). It reuses the search encoder, so no second model downloads.
let headPromise = null;
export function loadSentiment(onProgress = () => {}) {
  if (head) return Promise.resolve();
  if (!headPromise) {
    onProgress({ stage: 'sentiment', progress: 0, message: 'Loading sentiment classifier… 0%' });
    headPromise = fetch(new URL('../models/sentiment-head.json', import.meta.url))
      .then((r) => { if (!r.ok) throw new Error(`Could not load the sentiment classifier (HTTP ${r.status})`); return r.json(); })
      .then((h) => { head = h; onProgress({ stage: 'sentiment', progress: 1, message: 'Loading sentiment classifier… 100%' }); })
      .catch((err) => { headPromise = null; throw err; });
  }
  return headPromise;
}
let head = null; // { labels, W: [3][384], b: [3], meta }

export function sentimentReady() { return Boolean(head); }
export function sentimentInfo() { return head ? head.meta : null; }

export async function sentiment(text, onProgress) {
  await Promise.all([loadSentiment(onProgress), initPromise]);
  const e = await embed(text);
  const logits = head.W.map((row, c) => dot(row, e) + head.b[c]);
  const m = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  const scores = {};
  head.labels.forEach((label, c) => { scores[label] = exps[c] / sum; });
  const label = head.labels.reduce((best, l) => (scores[l] > scores[best] ? l : best), head.labels[0]);
  return { label, confidence: scores[label], scores };
}
