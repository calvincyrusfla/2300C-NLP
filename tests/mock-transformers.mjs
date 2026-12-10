// Offline stand-in for https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1
//
// FOR OFFLINE CI ONLY. tests/e2e.mjs serves this file in place of the jsDelivr URL (default mode), and
// tests/unit.mjs imports it directly, so the site can be exercised where jsDelivr and huggingface.co are
// unreachable. The "embeddings" here are hashed bag-of-words features plus a small hand-written concept table,
// plus two polarity dims (POS_DIM / NEG_DIM, from a tiny lexicon with negation handling) so that a softmax head
// over the 384 dims (tests/fixtures/sentiment-head.placeholder.json) gives sensible labels. Scores produced with
// this mock say NOTHING about the quality of the real model (Xenova/gte-small) or the trained sentiment head
// (assets/models/sentiment-head.json); run `node tests/e2e.mjs --live=<deployed URL>` for that.
//
// It also guards the contract nlp.js has with Transformers.js: the only pipeline nlp.js may request is
// feature-extraction + Xenova/gte-small + dtype q8 (sentiment reuses it; there is no second model), so
// pipeline() throws on any other task, model or dtype, and the returned callable throws on unexpected options.
// Every pipeline() call is recorded in globalThis.__mockCalls ({ task, model, dtype, t }).
// globalThis.__MOCK_LOAD_MS (optional) sets the simulated download time in ms.

export const env = {};

const EXPECTED = { 'feature-extraction': 'Xenova/gte-small' };
const DEFAULT_LOAD_MS = { 'feature-extraction': 200 };
export const DIMS = 384;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- polarity lexicon (feeds POS_DIM / NEG_DIM) ----------
const POS = ['love', 'stunning', 'best', 'amazing', 'sweet', 'recommend', 'compliment', 'great', 'perfect', 'obsessed', 'awesome', 'happy', 'beautiful', 'worth', 'excellent', 'gorgeous', 'fantastic', 'good'];
const NEG = ['disappoint', 'terrible', 'awful', 'broke', 'broken', 'ruin', 'snag', 'popped', 'soaked', 'crooked', 'smelled', 'worst', 'bad', 'cheap', 'refund', 'hate', 'poor', 'never answered'];
const NEGATORS = new Set(['not', 'no', 'never', "isn't", "wasn't", "don't", "didn't", 'hardly']);

function polarity(text) {
  const lower = String(text).toLowerCase();
  const toks = lower.match(/[a-z']+/g) || [];
  let pos = 0, neg = 0;
  if (lower.includes('never answered')) neg += 1;
  toks.forEach((w, i) => {
    const p = POS.some((s) => w.startsWith(s)) ? 1 : NEG.some((s) => !s.includes(' ') && w.startsWith(s)) ? -1 : 0;
    if (!p) return;
    const negated = toks.slice(Math.max(0, i - 3), i).some((x) => NEGATORS.has(x));
    if ((p > 0) !== negated) pos++; else neg++;
  });
  return { pos, neg };
}

// ---------- embeddings ----------
// Concept groups: a token that starts with any stem (or a phrase found in the text) lights up the group's dim,
// so paraphrases such as "sparkly" / "glittery" / "rhinestone" land close together.
const CONCEPTS = {
  sparkle: ['sparkl', 'rhinestone', 'holo', 'glitter', 'sequin', 'crystal', 'shimmer', 'iridescent', 'shiny', 'shini', 'mirror', 'glam', 'metallic'],
  warm: ['warm', 'cozy', 'fleece', 'faux fur', 'fur', 'cold', 'night', 'chill', 'freez', 'toasty', 'sherpa', 'coat', 'jacket', 'plush', 'velvet'],
  glow: ['glow', 'uv', 'blacklight', 'reactive', 'neon', 'fluorescent', 'phosphor', 'el wire', 'el-wire', 'light up', 'led'],
  desert: ['desert', 'playa', 'sun', 'heat', 'hot', '100-degree', 'dust', 'scorch', 'breathable', 'airy', 'breez'],
  dance: ['danc', 'shuffl', 'jump', 'stomp', 'move', 'movement'],
  rain: ['rain', 'waterproof', 'storm', 'drizzle', 'mud', 'wet', 'downpour', 'poncho', 'soggy', 'water repellent'],
  kandi: ['kandi', 'bead', 'plur', 'trade', 'trading', 'friendship', 'gift', 'perler'],
  flow: ['flow', 'poi', 'hoop', 'wand', 'spin', 'toy', 'levitation', 'trails', 'orbit'],
  outfit: ['outfit', 'fit', 'bodysuit', 'set', 'top', 'two-piece', 'bikini', 'wear'],
  carry: ['pack', 'bag', 'pocket', 'storage', 'keychain', 'phone'],
};
const CONCEPT_NAMES = Object.keys(CONCEPTS);
const CONCEPT_WEIGHT = 2.2;
// Polarity dims right after the concept dims; hashed bag-of-words features fill the rest.
export const POS_DIM = CONCEPT_NAMES.length;
export const NEG_DIM = CONCEPT_NAMES.length + 1;
const FIRST_HASH_DIM = CONCEPT_NAMES.length + 2;
const POLARITY_WEIGHT = 2.5;
const STOP = new Set('a an and the of for to in on at with by from your you it its is are be as or that this so into over after up out than when while every any all just'.split(' '));

function hash(s) { // FNV-1a
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}
const stem = (w) => w.replace(/(ing|ies|es|s|y)$/, '') || w;
const tokens = (t) => String(t).toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) || [];

function embedOne(text) {
  const v = new Float32Array(DIMS);
  const lower = String(text).toLowerCase();
  const toks = tokens(lower);
  CONCEPT_NAMES.forEach((name, ci) => {
    let hits = 0;
    for (const s of CONCEPTS[name]) {
      if (s.includes(' ')) { if (lower.includes(s)) hits++; } else hits += toks.filter((w) => w === s || (s.length >= 3 && w.startsWith(s))).length;
    }
    if (hits) v[ci] += CONCEPT_WEIGHT * Math.sqrt(hits);
  });
  const { pos, neg } = polarity(lower);
  if (pos) v[POS_DIM] += POLARITY_WEIGHT * Math.sqrt(pos);
  if (neg) v[NEG_DIM] += POLARITY_WEIGHT * Math.sqrt(neg);
  for (const w of toks) {
    if (STOP.has(w)) continue;
    const h = hash(stem(w));
    v[FIRST_HASH_DIM + (h % (DIMS - FIRST_HASH_DIM))] += h & 0x80000000 ? 1 : 0.8;
  }
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < DIMS; i++) v[i] /= n;
  return v;
}

function featureExtraction() {
  return async (texts, opts = {}) => {
    if (opts.pooling !== 'mean') throw new Error(`mock-transformers: expected pooling 'mean', got ${JSON.stringify(opts.pooling)}`);
    if (opts.normalize !== true) throw new Error(`mock-transformers: expected normalize true, got ${JSON.stringify(opts.normalize)}`);
    const list = Array.isArray(texts) ? texts : [texts];
    if (!list.length || list.some((t) => typeof t !== 'string')) throw new Error('mock-transformers: feature-extraction expects a string or a non-empty string[]');
    const data = new Float32Array(list.length * DIMS);
    list.forEach((t, i) => data.set(embedOne(t), i * DIMS));
    return { data, dims: [list.length, DIMS] };
  };
}

// ---------- pipeline ----------
export async function pipeline(task, model, opts = {}) {
  if (!Object.hasOwn(EXPECTED, task)) throw new Error(`mock-transformers: unexpected task ${JSON.stringify(task)}`);
  if (model !== EXPECTED[task]) throw new Error(`mock-transformers: ${task} expected model ${EXPECTED[task]}, got ${JSON.stringify(model)}`);
  if (!opts || opts.dtype !== 'q8') throw new Error(`mock-transformers: expected dtype 'q8', got ${JSON.stringify(opts && opts.dtype)}`);
  (globalThis.__mockCalls ||= []).push({ task, model, dtype: opts.dtype, t: Date.now() });

  const cb = typeof opts.progress_callback === 'function' ? opts.progress_callback : () => {};
  const loadMs = Number(globalThis.__MOCK_LOAD_MS?.[task] ?? globalThis.__MOCK_LOAD_MS) || DEFAULT_LOAD_MS[task];
  const files = [['onnx/model_quantized.onnx', 4_000_000], ['tokenizer.json', 700_000]];
  for (const [file] of files) cb({ status: 'initiate', name: model, file });
  const steps = 5;
  for (let s = 1; s <= steps; s++) {
    await sleep(loadMs / steps);
    for (const [file, total] of files) cb({ status: 'progress', name: model, file, loaded: Math.round((total * s) / steps), total, progress: (100 * s) / steps });
  }
  for (const [file] of files) cb({ status: 'done', name: model, file });
  cb({ status: 'ready', task, model });
  return featureExtraction();
}
