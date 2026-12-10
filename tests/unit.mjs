#!/usr/bin/env node
// Pure unit tests (no browser) for the helpers in assets/js/nlp.js, plus sanity checks of the offline mock.
// nlp.js imports Transformers.js from jsDelivr, so a temp copy is written with that import pointed at
// tests/mock-transformers.mjs, and fetch() is stubbed so catalog.json and the sentiment head load from disk (or
// from a hand-made head). Usage: node tests/unit.mjs   (also run by node tests/e2e.mjs)
import { readFileSync, writeFileSync, mkdtempSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const CDN_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const MOCK = path.join(ROOT, 'tests', 'mock-transformers.mjs');
export const HEAD_PATH = path.join(ROOT, 'assets', 'models', 'sentiment-head.json');
export const PLACEHOLDER_HEAD_PATH = path.join(ROOT, 'tests', 'fixtures', 'sentiment-head.placeholder.json');
export const HEAD_LABELS = ['negative', 'neutral', 'positive'];
export const HEAD_DIMS = 384;
// The head the site serves: the trained one once it exists, else the offline placeholder (mock mode only).
export const servedHeadPath = () => (existsSync(HEAD_PATH) ? HEAD_PATH : PLACEHOLDER_HEAD_PATH);

const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a) => Math.sqrt(dot(a, a));

// Load nlp.js with the CDN import swapped for the mock. Throws if the import line is not where we expect it.
export async function loadNlpWithMock() {
  const src = readFileSync(path.join(ROOT, 'assets/js/nlp.js'), 'utf8');
  const quoted = new RegExp(`(['"])${CDN_URL.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')}\\1`);
  assert(quoted.test(src), `assets/js/nlp.js does not import ${CDN_URL}`);
  const dir = mkdtempSync(path.join(tmpdir(), 'hb-nlp-'));
  const file = path.join(dir, 'nlp.mjs');
  writeFileSync(file, src.replace(quoted, JSON.stringify(pathToFileURL(MOCK).href)));
  try { return await import(pathToFileURL(file).href); } finally { rmSync(dir, { recursive: true, force: true }); }
}

// Shape check for a sentiment head: { labels: the 3 classes, W: 3 x 384 finite numbers, b: 3 finite numbers }.
export function validateHead(h, dims = HEAD_DIMS) {
  const fin = (x) => typeof x === 'number' && Number.isFinite(x);
  assert(h && typeof h === 'object', 'head is not an object');
  assert(Array.isArray(h.labels) && h.labels.length === 3 && JSON.stringify([...h.labels].sort()) === JSON.stringify(HEAD_LABELS),
    `labels ${JSON.stringify(h.labels)} are not a permutation of ${HEAD_LABELS}`);
  assert(Array.isArray(h.W) && h.W.length === 3, `W has ${Array.isArray(h.W) ? h.W.length : 'no'} rows, expected 3`);
  h.W.forEach((row, i) => {
    assert(Array.isArray(row) && row.length === dims, `W[${i}] has ${Array.isArray(row) ? row.length : 'no'} columns, expected ${dims}`);
    assert(row.every(fin), `W[${i}] has non-finite values`);
  });
  assert(Array.isArray(h.b) && h.b.length === 3 && h.b.every(fin), `b must be 3 finite numbers, got ${JSON.stringify(h.b)}`);
  return `${h.W.length} x ${h.W[0].length}, labels [${h.labels}]`;
}

// fetch() stub for nlp.js under node: catalog.json from disk, sentiment-head.json from `headSource()`
// (an object, or a path to a JSON file). Records the URLs it was asked for.
function installFetch(headSource) {
  const orig = globalThis.fetch;
  const seen = [];
  const json = (obj) => ({ ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(obj)) });
  globalThis.fetch = async (u) => {
    const s = String(u); seen.push(s);
    if (s.endsWith('/data/catalog.json')) return json(JSON.parse(readFileSync(path.join(ROOT, 'assets/data/catalog.json'), 'utf8')));
    if (s.endsWith('/models/sentiment-head.json')) {
      const src = headSource();
      return json(typeof src === 'string' ? JSON.parse(readFileSync(src, 'utf8')) : src);
    }
    return { ok: false, status: 404, json: async () => { throw new Error('404'); } };
  };
  return { seen, restore: () => { globalThis.fetch = orig; } };
}

function rng(seed) { // mulberry32
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function checkPCA(pca, X, label) {
  const [a, b] = pca.components;
  const d = X[0].length;
  assert(a.length === d && b.length === d && pca.mean.length === d, `${label}: component/mean length != ${d}`);
  assert(Math.abs(norm(a) - 1) < 1e-6 && Math.abs(norm(b) - 1) < 1e-6, `${label}: norms ${norm(a)}, ${norm(b)}`);
  assert(Math.abs(dot(a, b)) < 1e-6, `${label}: components not orthogonal (dot ${dot(a, b)})`);
  const [e1, e2] = pca.explained;
  assert(e1 >= 0 && e2 >= 0 && e1 + e2 <= 1 + 1e-9, `${label}: explained ${e1}, ${e2}`);
  assert(e1 >= e2 - 1e-9, `${label}: explained not descending (${e1} < ${e2})`);
  // PC1 must capture at least as much variance as any random unit direction.
  const r = rng(7);
  const C = X.map((v) => v.map((x, j) => x - pca.mean[j]));
  const total = C.reduce((s, v) => s + dot(v, v), 0);
  for (let t = 0; t < 20; t++) {
    let w = Array.from({ length: d }, () => r() - 0.5); const n = norm(w); w = w.map((x) => x / n);
    const ev = C.reduce((s, v) => s + dot(v, w) ** 2, 0) / total;
    assert(ev <= e1 + 1e-6, `${label}: random direction explains ${ev} > PC1 ${e1}`);
  }
  return `explained ${(e1 * 100).toFixed(1)}% + ${(e2 * 100).toFixed(1)}%, |a.b| ${Math.abs(dot(a, b)).toExponential(1)}`;
}

export async function runUnitTests() {
  const out = [];
  const t = async (name, fn) => {
    try { out.push({ name, ok: true, detail: await fn() }); } catch (e) { out.push({ name, ok: false, detail: e && e.message || String(e) }); }
  };
  let nlp = null, mock = null;
  await t('U1 nlp.js loads with the CDN import replaced by the mock', async () => {
    nlp = await loadNlpWithMock();
    mock = await import(pathToFileURL(MOCK).href);
    for (const f of ['fitPCA', 'itemText', 'init', 'search', 'sentiment', 'loadSentiment', 'sentimentReady', 'sentimentInfo']) assert(typeof nlp[f] === 'function', `missing export ${f}`);
    assert(nlp.EMBED_MODEL === 'Xenova/gte-small', `EMBED_MODEL is ${nlp.EMBED_MODEL}`);
    assert(!('SENTIMENT_MODEL' in nlp), 'SENTIMENT_MODEL is still exported (sentiment should reuse the embedding model)');
    assert(nlp.sentimentReady() === false && nlp.sentimentInfo() === null, 'sentiment head loaded before loadSentiment()');
    return `embedding model ${nlp.EMBED_MODEL}; no SENTIMENT_MODEL export`;
  });
  if (!nlp) return out;
  const catalog = JSON.parse(readFileSync(path.join(ROOT, 'assets/data/catalog.json'), 'utf8'));

  await t('U2 itemText contains title, description and every tag', () => {
    for (const it of catalog) {
      const s = nlp.itemText(it);
      assert(s.includes(it.title) && s.includes(it.description), `${it.id}: title/description missing`);
      for (const tag of it.tags) assert(s.includes(tag), `${it.id}: tag "${tag}" missing`);
    }
    const bare = nlp.itemText({ title: 'T', description: 'D.' });
    assert(bare.includes('T') && bare.includes('D.') && !/undefined/.test(bare), `no-tags item: "${bare}"`);
    return `${catalog.length} items, e.g. "${nlp.itemText(catalog[0]).slice(0, 70)}…"`;
  });

  await t('U3 fitPCA on random 30x384 data: unit-norm orthogonal PCs, explained sums <= 1', () => {
    const r = rng(42);
    const X = Array.from({ length: 30 }, (_, i) => Array.from({ length: 384 }, (_, j) => (r() - 0.5) + (j < 3 ? (i % 3 === j ? 2 : 0) : 0)));
    return checkPCA(nlp.fitPCA(X), X, 'random');
  });

  await t('U4 fitPCA on mock catalog embeddings (same shape as the real 30x384)', async () => {
    const ex = await mock.pipeline('feature-extraction', nlp.EMBED_MODEL, { dtype: 'q8' });
    const { data, dims } = await ex(catalog.map(nlp.itemText), { pooling: 'mean', normalize: true });
    assert(dims[0] === catalog.length && dims[1] === 384, `dims ${dims}`);
    const X = Array.from({ length: dims[0] }, (_, i) => Array.from(data.subarray(i * 384, (i + 1) * 384)));
    X.forEach((v, i) => assert(Math.abs(norm(v) - 1) < 1e-5, `row ${i} norm ${norm(v)}`));
    const p1 = nlp.fitPCA(X), p2 = nlp.fitPCA(X);
    assert(JSON.stringify(p1.components) === JSON.stringify(p2.components), 'fitPCA is not deterministic');
    return checkPCA(p1, X, 'catalog');
  });

  await t('U5 mock guards the Transformers.js contract (only feature-extraction + gte-small + q8)', async () => {
    const rejects = async (p, what) => { let threw = false; try { await p(); } catch { threw = true; } assert(threw, `did not throw: ${what}`); };
    await rejects(() => mock.pipeline('feature-extraction', 'Xenova/bert-base-uncased', { dtype: 'q8' }), 'wrong embed model');
    await rejects(() => mock.pipeline('feature-extraction', nlp.EMBED_MODEL, { dtype: 'fp32' }), 'wrong dtype');
    await rejects(() => mock.pipeline('feature-extraction', nlp.EMBED_MODEL, {}), 'no dtype');
    await rejects(() => mock.pipeline('text-classification', 'Xenova/twitter-roberta-base-sentiment-latest', { dtype: 'q8' }), 'text-classification pipeline');
    await rejects(() => mock.pipeline('sentiment-analysis', nlp.EMBED_MODEL, { dtype: 'q8' }), 'sentiment-analysis task');
    await rejects(() => mock.pipeline('toString', nlp.EMBED_MODEL, { dtype: 'q8' }), 'prototype key as task');
    const ex = await mock.pipeline('feature-extraction', nlp.EMBED_MODEL, { dtype: 'q8' });
    await rejects(() => ex(['x'], { pooling: 'cls', normalize: true }), 'pooling cls');
    await rejects(() => ex(['x'], { pooling: 'mean' }), 'normalize missing');
    return 'ok';
  });

  await t('U6 sentiment head files have the expected shape (3 x 384, 3 biases, 3 labels)', () => {
    const parts = [`placeholder: ${validateHead(JSON.parse(readFileSync(PLACEHOLDER_HEAD_PATH, 'utf8')))}`];
    if (existsSync(HEAD_PATH)) {
      const h = JSON.parse(readFileSync(HEAD_PATH, 'utf8'));
      parts.push(`assets/models/sentiment-head.json: ${validateHead(h)}; meta ${h.meta && typeof h.meta === 'object' ? 'present' : 'MISSING'}`);
      assert(h.meta && typeof h.meta === 'object', 'assets/models/sentiment-head.json has no meta object (sentimentInfo() returns it)');
    } else parts.push('assets/models/sentiment-head.json not present yet (offline runs use the placeholder)');
    return parts.join('\n');
  });

  await t('U7 head shape validation rejects malformed heads', () => {
    const good = { labels: ['positive', 'negative', 'neutral'], W: [0, 1, 2].map(() => new Array(HEAD_DIMS).fill(0.1)), b: [0, 0, 0] };
    validateHead(good);
    const bad = {
      '2 rows': { ...good, W: good.W.slice(0, 2) },
      '4 rows': { ...good, W: [...good.W, good.W[0]] },
      '383 columns': { ...good, W: good.W.map((r, i) => (i === 1 ? r.slice(1) : r)) },
      '768 columns': { ...good, W: good.W.map((r) => [...r, ...r]) },
      'NaN weight': { ...good, W: good.W.map((r, i) => (i === 2 ? [NaN, ...r.slice(1)] : r)) },
      '2 biases': { ...good, b: [0, 0] },
      'no b': { labels: good.labels, W: good.W },
      'wrong labels': { ...good, labels: ['pos', 'neg', 'neu'] },
    };
    for (const [what, h] of Object.entries(bad)) {
      let threw = false; try { validateHead(h); } catch { threw = true; }
      assert(threw, `accepted a head with ${what}`);
    }
    return `rejected: ${Object.keys(bad).join(', ')}`;
  });

  // Fresh nlp.js instances (each loadNlpWithMock() is a new module) with fetch stubbed.
  const prevLoad = globalThis.__MOCK_LOAD_MS;
  globalThis.__MOCK_LOAD_MS = 1;
  try {
    await t('U8 sentiment() with a hand-made head: softmax(W.e + b) sums to 1, label = argmax, one shared pipeline', async () => {
      // Labels deliberately not in the usual order, to catch index/label mix-ups.
      const r = rng(1234);
      const head = {
        labels: ['positive', 'negative', 'neutral'],
        W: [0, 1, 2].map(() => Array.from({ length: HEAD_DIMS }, () => (r() - 0.5) * 6)),
        b: [0.3, -0.2, 0.1],
        meta: { heldout_accuracy: 0.5, note: 'unit-test head' },
      };
      validateHead(head);
      const f = installFetch(() => head);
      const before = (globalThis.__mockCalls || []).length;
      try {
        const inst = await loadNlpWithMock();
        await inst.init();
        assert(!f.seen.some((u) => u.endsWith('/models/sentiment-head.json')), 'sentiment head fetched by init() (should be on demand only)');
        assert(!inst.sentimentReady() && inst.sentimentInfo() === null, 'head ready before loadSentiment()');
        await inst.loadSentiment();
        assert(inst.sentimentReady(), 'sentimentReady() false after loadSentiment()');
        assert(JSON.stringify(inst.sentimentInfo()) === JSON.stringify(head.meta), `sentimentInfo() = ${JSON.stringify(inst.sentimentInfo())}`);
        const ex = await mock.pipeline('feature-extraction', inst.EMBED_MODEL, { dtype: 'q8' });
        const texts = ['Absolutely love it, best purchase ever!', 'Broke after one night and the seller never answered.',
          'Arrived on Thursday. Fits as described.', 'sparkly rhinestone outfit', 'warm faux fur coat for cold nights', 'x'];
        const labelsSeen = new Set();
        for (const text of texts) {
          const res = await inst.sentiment(text);
          const s = res.scores;
          assert(JSON.stringify(Object.keys(s).sort()) === JSON.stringify(HEAD_LABELS), `score keys ${Object.keys(s)}`);
          const vals = Object.values(s);
          assert(vals.every((v) => v > 0 && v < 1), `scores out of (0,1): ${vals}`);
          assert(Math.abs(vals.reduce((a, b) => a + b, 0) - 1) < 1e-9, `scores sum to ${vals.reduce((a, b) => a + b, 0)}`);
          const argmax = Object.keys(s).reduce((a, k) => (s[k] > s[a] ? k : a));
          assert(res.label === argmax && res.confidence === s[argmax], `label ${res.label} (${res.confidence}) != argmax ${argmax} (${s[argmax]})`);
          // Independent reference: softmax(W.e + b) on the mock embedding.
          const { data } = await ex([text], { pooling: 'mean', normalize: true });
          const z = head.W.map((row, c) => dot(row, Array.from(data)) + head.b[c]);
          const m = Math.max(...z); const ez = z.map((v) => Math.exp(v - m)); const sum = ez.reduce((a, b) => a + b, 0);
          head.labels.forEach((l, c) => assert(Math.abs(s[l] - ez[c] / sum) < 1e-6, `${l}: ${s[l]} != reference ${ez[c] / sum} for "${text}"`));
          labelsSeen.add(res.label);
        }
        const calls = (globalThis.__mockCalls || []).slice(before).length - 1; // minus the reference extractor above
        assert(calls === 1, `nlp.js made ${calls} pipeline() calls, expected 1 (sentiment must reuse the embedding pipeline)`);
        const fetched = f.seen.filter((u) => u.endsWith('/models/sentiment-head.json')).length;
        assert(fetched === 1, `sentiment head fetched ${fetched} times`);
        return `${texts.length} texts match the reference softmax; labels seen: [${[...labelsSeen]}]; head fetched once; nlp.js made 1 pipeline() call`;
      } finally { f.restore(); }
    });

    await t('U9 sentiment() with the served head file (real if present, else placeholder) on the mock embeddings', async () => {
      const file = servedHeadPath();
      const placeholder = file === PLACEHOLDER_HEAD_PATH;
      const f = installFetch(() => file);
      try {
        const inst = await loadNlpWithMock();
        await inst.init();
        const res = await Promise.all(['Absolutely love it, best purchase ever!', 'Broke after one night and the seller never answered.', 'Arrived on Thursday. Fits as described.']
          .map((x) => inst.sentiment(x)));
        res.forEach((x) => assert(Math.abs(Object.values(x.scores).reduce((a, b) => a + b, 0) - 1) < 1e-9, 'scores do not sum to 1'));
        const got = res.map((x) => x.label);
        // Only the placeholder is designed for the mock's features; a real head on mock embeddings is meaningless.
        if (placeholder) assert(JSON.stringify(got) === '["positive","negative","neutral"]', `placeholder head gave ${got}`);
        return `${path.relative(ROOT, file)}: [${got}]${placeholder ? '' : ' (real head on mock embeddings: labels not checked)'}`;
      } finally { f.restore(); }
    });
  } finally { globalThis.__MOCK_LOAD_MS = prevLoad; }
  return out;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const res = await runUnitTests();
  for (const r of res) console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.detail ? `\n      ${r.detail}` : ''}`);
  const failed = res.filter((r) => !r.ok).length;
  console.log(`\n${res.length - failed}/${res.length} unit checks passed`);
  process.exit(failed ? 1 : 0);
}
