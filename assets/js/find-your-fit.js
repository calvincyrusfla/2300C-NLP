// Find Your Fit: UI wiring for semantic search, the embedding map and review sentiment.
// Talks to the NLP layer only through the public interface of ./nlp.js.
import { init, getCatalog, catalogPoints, mapInfo, search, loadSentiment, sentimentReady, sentiment } from './nlp.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const TOP_K = 6;
const $ = (id) => document.getElementById(id);

// Category -> color slot + shape (shape is a second encoding so identity is not hue-only)
const CATEGORIES = [
  { name: 'Bodysuits & Sets', slot: 1, shape: 'circle' },
  { name: 'Crochet', slot: 2, shape: 'square' },
  { name: 'Chainmail', slot: 3, shape: 'triangle' },
  { name: 'Kandi', slot: 4, shape: 'diamond' },
  { name: 'Headwear', slot: 5, shape: 'square' },
  { name: 'Accessories', slot: 6, shape: 'triangle' },
  { name: 'Flow Toys', slot: 7, shape: 'circle' },
  { name: 'Pins & Patches', slot: 8, shape: 'diamond' },
  { name: 'Outerwear', slot: 9, shape: 'circle' },
];
const OTHER = { name: 'Other', slot: 3, shape: 'circle' };
const catInfo = (name) => CATEGORIES.find((c) => c.name === name) || OTHER;

const FALLBACK_REVIEWS = [
  'Obsessed with this set. The rhinestones caught every light and I got compliments all night.',
  'Shipping took about two weeks. The kandi is fine, pretty much what the photos showed.',
  'The clasp broke on the first night and the seller never answered my messages.',
];

// ---------- small DOM helpers (text only; never innerHTML with data) ----------
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') node.textContent = v;
    else if (k === 'class') node.className = v;
    else if (k === 'style') node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c) node.append(c);
  return node;
}
function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function shapeNode(shape, r, fill) {
  let node;
  if (shape === 'square') node = svgEl('rect', { x: -r * 0.88, y: -r * 0.88, width: r * 1.76, height: r * 1.76, rx: 1.5 });
  else if (shape === 'triangle') node = svgEl('path', { d: `M0 ${-r * 1.2} L${r * 1.1} ${r * 0.8} L${-r * 1.1} ${r * 0.8} Z` });
  else if (shape === 'diamond') node = svgEl('path', { d: `M0 ${-r * 1.25} L${r * 1.1} 0 L0 ${r * 1.25} L${-r * 1.1} 0 Z` });
  else node = svgEl('circle', { r });
  node.setAttribute('fill', fill);
  return node;
}

function swatch(cat) {
  const s = svgEl('svg', { width: 14, height: 14, viewBox: '-7 -7 14 14', 'aria-hidden': 'true' });
  s.append(shapeNode(cat.shape, 5, `var(--cat-${cat.slot})`));
  return s;
}

function starPath(R, r) {
  let d = '';
  for (let i = 0; i < 10; i++) {
    const rad = i % 2 ? r : R;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    d += (i ? 'L' : 'M') + (rad * Math.cos(a)).toFixed(2) + ' ' + (rad * Math.sin(a)).toFixed(2) + ' ';
  }
  return d + 'Z';
}

// ---------- loading state ----------
const actionButtons = () => [$('search-btn'), $('analyze-btn'), ...document.querySelectorAll('.fyf-chip')];
let modelReady = false;

function setProgress({ progress = 0, message = 'Loading language model' }) {
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
  // nlp.js messages may already end in "… 38%": strip that before adding the percentage once.
  $('status-text').textContent = `${message.replace(/\s*(?:[.…]+\s*\d+%)?[.…\s]*$/, '')}… ${pct}%`;
  $('status-bar').setAttribute('aria-valuenow', String(pct));
  $('status-bar').firstElementChild.style.width = pct + '%';
}

function setReady() {
  modelReady = true;
  $('status-text').textContent = 'Model ready. Search away.';
  $('status-bar').setAttribute('aria-valuenow', '100');
  $('status-bar').firstElementChild.style.width = '100%';
  $('status-note').textContent = 'Downloaded once from the Hugging Face Hub and cached by your browser, so next time it starts almost instantly. The model runs on your device: nothing you type leaves this page.';
  actionButtons().forEach((b) => { b.disabled = false; });
}

function setError(err) {
  console.warn('Find Your Fit: model failed to load', err);
  $('status-text').textContent = 'Something went sideways.';
  $('status-bar').hidden = true;
  $('status-error').hidden = false;
  $('status-error-detail').textContent = 'Check your connection and reload the page. If it keeps happening, your browser may not support WebAssembly.';
  actionButtons().forEach((b) => { b.disabled = true; });
}

// ---------- embedding map ----------
// Appends the real explained-variance figures of the PCA computed at init, so the caption stays accurate.
function showVariance() {
  const info = mapInfo();
  if (!info) return;
  const fmt = (r) => (r < 0.005 ? '<1' : String(Math.round(r * 100))) + '%';
  const [a, b] = info.explained;
  let text = ` On this catalog, PC1 and PC2 capture ${fmt(a)} and ${fmt(b)} of the variance (${fmt(a + b)} together)`;
  text += a + b < 0.5 ? ', so most of the structure lives in dimensions the map can’t show.' : '.';
  $('plot-variance').textContent = text;
}

const W = 600, H = 440, PAD = 34;
let plotState = null; // { scale, cx, cy } mapping

function computeMapping(pts) {
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = maxX - minX || 1, spanY = maxY - minY || 1;
  minX -= spanX * 0.06; maxX += spanX * 0.06; minY -= spanY * 0.06; maxY += spanY * 0.06;
  // uniform scale so the map does not stretch one principal axis more than the other
  const scale = Math.min((W - 2 * PAD) / (maxX - minX), (H - 2 * PAD) / (maxY - minY));
  const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2;
  return {
    sx: (x) => W / 2 + (x - midX) * scale,
    sy: (y) => H / 2 - (y - midY) * scale, // flip so +y is up
  };
}

function drawPlot(query = null) {
  const svg = $('plot');
  svg.replaceChildren();
  const catalog = getCatalog();
  const byId = new Map(catalog.map((it) => [it.id, it]));
  const pts = catalogPoints();
  const allPts = query ? [...pts, query.point] : pts;
  const { sx, sy } = computeMapping(allPts);
  plotState = { sx, sy };

  const defs = svgEl('defs');
  const grad = svgEl('linearGradient', { id: 'fyfStarGrad', x1: '0', y1: '0', x2: '1', y2: '1' });
  [['0', '#FF2E93'], ['0.55', '#B026FF'], ['1', '#00E5FF']].forEach(([o, c]) => grad.append(svgEl('stop', { offset: o, 'stop-color': c })));
  defs.append(grad);
  svg.append(defs);

  // recessive frame + axis hints
  svg.append(svgEl('rect', { x: 0.5, y: 0.5, width: W - 1, height: H - 1, rx: 14, fill: 'none', stroke: 'var(--border)' }));
  const ax1 = svgEl('text', { x: W - 14, y: H - 12, 'text-anchor': 'end', class: 'fyf-axis', 'aria-hidden': 'true' });
  ax1.textContent = 'PC 1 →';
  const ax2 = svgEl('text', { x: 14, y: 22, class: 'fyf-axis', 'aria-hidden': 'true' });
  ax2.textContent = '↑ PC 2';
  svg.append(ax1, ax2);

  const rankById = new Map();
  const scoreById = new Map();
  if (query) query.results.forEach((r, i) => { rankById.set(r.item.id, i + 1); scoreById.set(r.item.id, r.score); });

  // links from query to top-k (drawn first so they sit under markers)
  if (query) {
    const qx = sx(query.point.x), qy = sy(query.point.y);
    const links = svgEl('g', { 'aria-hidden': 'true' });
    for (const p of pts) {
      if (!rankById.has(p.id)) continue;
      links.append(svgEl('line', { x1: qx, y1: qy, x2: sx(p.x), y2: sy(p.y), class: 'fyf-link' }));
    }
    svg.append(links);
  }

  const layer = svgEl('g');
  // draw non-matches first, matches on top
  const ordered = [...pts].sort((a, b) => (rankById.has(a.id) ? 1 : 0) - (rankById.has(b.id) ? 1 : 0));
  for (const p of ordered) {
    const item = byId.get(p.id);
    if (!item) continue;
    const cat = catInfo(item.category);
    const rank = rankById.get(p.id);
    const label = rank
      ? `#${rank} ${item.title}, ${item.category}, ${scoreById.get(p.id).toFixed(2)} match`
      : `${item.title}, ${item.category}`;
    const g = svgEl('g', {
      class: 'fyf-pt' + (query && !rank ? ' fyf-dim' : ''),
      'data-id': p.id,
      transform: `translate(${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)})`,
      tabindex: '0',
      role: 'img',
      'aria-label': label,
    });
    const t = svgEl('title');
    t.textContent = label;
    g.append(t);
    g.append(svgEl('circle', { r: 11, fill: 'transparent', class: 'hit' })); // generous hit target
    if (rank) g.append(svgEl('circle', { r: 11, class: 'fyf-ring' }));
    const mk = shapeNode(cat.shape, rank ? 6.5 : 5.5, `var(--cat-${cat.slot})`);
    mk.classList.add('mk');
    g.append(mk);
    if (rank) {
      const rl = svgEl('text', { x: 13, y: -9, class: 'fyf-ranklabel' });
      rl.textContent = String(rank);
      g.append(rl);
    }
    g.dataset.tipTitle = item.title;
    g.dataset.tipMeta = rank ? `${item.category} · #${rank} · ${scoreById.get(p.id).toFixed(2)} match` : item.category;
    layer.append(g);
  }
  svg.append(layer);

  // the query marker: gradient star with a text-colored outline + label (shape and label, not hue alone)
  if (query) {
    const qx = sx(query.point.x), qy = sy(query.point.y);
    const q = svgEl('g', { transform: `translate(${qx.toFixed(1)} ${qy.toFixed(1)})`, class: 'fyf-pt', tabindex: '0', role: 'img', 'aria-label': `Your search: ${query.text}` });
    const t = svgEl('title');
    t.textContent = `Your search: “${query.text}”`;
    q.append(t);
    q.append(svgEl('circle', { r: 22, fill: 'var(--surface)', opacity: '0.85' }));
    q.append(svgEl('circle', { r: 20, class: 'hit', fill: 'none' }));
    q.append(svgEl('path', { d: starPath(17, 7.5), fill: 'url(#fyfStarGrad)', stroke: 'var(--text)', 'stroke-width': '2', 'stroke-linejoin': 'round' }));
    // keep the label inside the frame
    const right = qx < W - 130;
    const lbl = svgEl('text', { x: right ? 24 : -24, y: qy < 40 ? 30 : -18, 'text-anchor': right ? 'start' : 'end', class: 'fyf-qlabel' });
    lbl.textContent = 'Your search';
    q.append(lbl);
    q.dataset.tipTitle = 'Your search';
    q.dataset.tipMeta = `“${query.text}”`;
    svg.append(q);
  }
}

function wireTooltip() {
  const svg = $('plot'), tip = $('plot-tip'), wrap = $('plot-wrap');
  const show = (g) => {
    if (!g || !g.dataset.tipTitle) return;
    tip.replaceChildren(
      el('strong', { text: g.dataset.tipTitle, style: 'display: block' }),
      el('span', { text: g.dataset.tipMeta, style: 'color: var(--text-3)' }),
    );
    const box = g.getBoundingClientRect(), outer = wrap.getBoundingClientRect();
    let left = box.left + box.width / 2 - outer.left;
    left = Math.max(90, Math.min(outer.width - 90, left));
    tip.style.left = left + 'px';
    tip.style.top = box.top - outer.top + 'px';
    tip.hidden = false;
  };
  const hide = () => { tip.hidden = true; };
  svg.addEventListener('pointerover', (e) => show(e.target.closest('.fyf-pt')));
  svg.addEventListener('pointerout', (e) => { if (!e.relatedTarget || !e.relatedTarget.closest || !e.relatedTarget.closest('.fyf-pt')) hide(); });
  svg.addEventListener('focusin', (e) => show(e.target.closest('.fyf-pt')));
  svg.addEventListener('focusout', hide);
}

function drawLegend() {
  const present = new Set(getCatalog().map((it) => it.category));
  const cats = CATEGORIES.filter((c) => present.has(c.name));
  if ([...present].some((n) => !CATEGORIES.some((c) => c.name === n))) cats.push(OTHER);
  const items = cats.map((c) => el('li', {}, [swatch(c), document.createTextNode(c.name)]));
  const star = svgEl('svg', { width: 16, height: 16, viewBox: '-9 -9 18 18', 'aria-hidden': 'true' });
  star.append(svgEl('path', { d: starPath(8, 3.6), fill: '#B026FF', stroke: 'currentColor', 'stroke-width': '1.2' }));
  items.push(el('li', { style: 'font-weight: 600; color: var(--text)' }, [star, document.createTextNode('Your search')]));
  $('plot-legend').replaceChildren(...items);
}

// ---------- search results ----------
function truncate(s, n) {
  s = String(s || '');
  return s.length > n ? s.slice(0, n - 1).replace(/\s+\S*$/, '').replace(/[\s.,;:!?-]+$/, '') + '…' : s;
}

function resultCard({ item, score }, rank) {
  const cat = catInfo(item.category);
  const img = el('img', { src: item.image, alt: '', loading: 'lazy' });
  img.addEventListener('error', () => img.replaceWith(el('div', { class: 'fyf-img-fallback', 'aria-hidden': 'true' })), { once: true });
  const pct = Math.max(0, Math.min(1, score)) * 100;
  return el('li', {}, [
    el('article', { class: 'fyf-card', 'data-id': item.id }, [
      img,
      el('div', { class: 'fyf-card-body' }, [
        el('div', { style: 'display: flex; align-items: center; justify-content: space-between; gap: 10px' }, [
          el('span', { class: 'fyf-cat' }, [swatch(cat), document.createTextNode(item.category)]),
          el('span', { class: 'fyf-rank', text: '#' + rank, 'aria-label': 'Rank ' + rank }),
        ]),
        el('h3', { text: item.title, style: 'margin: 0; font-family: \'DM Serif Display\', serif; font-weight: 400; font-size: 23px; line-height: 1.2' }),
        el('div', { style: 'display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-size: 14px' }, [
          el('span', { text: 'by ' + item.maker, style: 'color: var(--text-3)' }),
          el('span', { text: '$' + Number(item.price).toLocaleString('en-US'), style: 'font-size: 18px; font-weight: 700; color: var(--text)' }),
        ]),
        el('p', { text: truncate(item.description, 120), style: 'margin: 0; font-size: 14px; line-height: 1.55; color: var(--text-2)' }),
        el('div', { style: 'margin-top: auto; padding-top: 10px; display: flex; flex-direction: column; gap: 6px' }, [
          el('span', { style: 'font-size: 13px; color: var(--text-2)' }, [
            el('strong', { text: score.toFixed(2), style: 'color: var(--text); font-size: 15px' }),
            document.createTextNode(' match'),
          ]),
          el('div', { class: 'fyf-score-track', 'aria-hidden': 'true' }, [el('div', { class: 'fyf-score-fill', style: `width: ${pct.toFixed(1)}%` })]),
        ]),
      ]),
    ]),
  ]);
}

async function runSearch(text) {
  const q = text.trim();
  const status = $('search-status');
  if (!q) { status.textContent = 'Type a description first, or pick an example.'; $('search-input').focus(); return; }
  if (!modelReady) return;
  const btn = $('search-btn');
  btn.disabled = true;
  status.textContent = 'Searching…';
  try {
    const { results, queryPoint } = await search(q, TOP_K);
    $('results').replaceChildren(...results.map((r, i) => resultCard(r, i + 1)));
    $('results-empty').hidden = true;
    drawPlot({ text: q, point: queryPoint, results });
    status.textContent = `Showing the ${results.length} closest listings for “${q}”.`;
  } catch (err) {
    console.warn('Find Your Fit: search failed', err);
    status.textContent = 'Search hit a snag. Try again in a moment.';
  } finally {
    btn.disabled = false;
  }
}

// ---------- sentiment ----------
const SENT = {
  positive: { label: 'Positive', icon: 'M5 12l5 5L20 7' },
  neutral: { label: 'Neutral', icon: 'M6 12h12' },
  negative: { label: 'Negative', icon: 'M6 6l12 12M18 6L6 18' },
};

function iconSvg(d, size = 20) {
  const s = svgEl('svg', { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '2.6', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' });
  s.append(svgEl('path', { d }));
  return s;
}

function renderSentiment(res) {
  const meta = SENT[res.label] || SENT.neutral;
  const rows = ['positive', 'neutral', 'negative'].map((k) => {
    const p = (res.scores[k] || 0) * 100;
    return el('div', { style: 'display: flex; flex-direction: column; gap: 6px' }, [
      el('div', { style: 'display: flex; justify-content: space-between; font-size: 14px' }, [
        el('span', { text: SENT[k].label, style: k === res.label ? 'font-weight: 700' : '' }),
        el('span', { text: p.toFixed(1) + '%', style: 'font-weight: 700' }),
      ]),
      el('div', { style: 'height: 12px; border-radius: 9999px; background: var(--surface); overflow: hidden', 'aria-hidden': 'true' }, [
        el('div', { style: `height: 12px; border-radius: 9999px; background: var(--bar-${k.slice(0, 3)}); width: ${p.toFixed(1)}%` }),
      ]),
    ]);
  });
  $('sentiment-result').replaceChildren(
    el('div', { style: 'display: flex; flex-direction: column; gap: 10px' }, [
      el('span', { text: 'Sentiment', style: 'font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-3)' }),
      el('span', { class: 'fyf-badge ' + res.label }, [iconSvg(meta.icon), document.createTextNode(meta.label)]),
      el('span', { style: 'font-size: 15px; color: var(--text-2)' }, [
        el('strong', { text: Math.round(res.confidence * 100) + '%', style: 'color: var(--text); font-size: 17px' }),
        document.createTextNode(' confidence'),
      ]),
    ]),
    el('div', { style: 'display: flex; flex-direction: column; gap: 12px', role: 'group', 'aria-label': 'Probability for each class' }, rows),
  );
}

// The sentiment classifier (a few KB of weights) is only fetched once the visitor shows interest in this section:
// focusing the review box, clicking a sample review or clicking Analyze. No automatic preload.
let sentimentLoad = null;  // in-flight load promise
let pendingText = null;    // latest text to analyze once the model is ready
let runToken = 0;

const panel = () => $('sentiment-result');
const muted = (text) => el('p', { text, style: 'margin: 0; font-size: 15px; color: var(--text-3); text-align: center' });

function showSentimentProgress(progress = 0) {
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
  const text = `Loading the sentiment classifier… ${pct}%`;
  let box = $('sent-progress');
  if (!box) {
    box = el('div', { id: 'sent-progress', style: 'display: flex; flex-direction: column; gap: 12px' }, [
      el('span', { text: 'Sentiment model', style: 'font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-3)' }),
      el('p', { id: 'sent-progress-text', style: 'margin: 0; font-size: 16px; font-weight: 600' }),
      el('div', { id: 'sent-progress-bar', class: 'fyf-progress', role: 'progressbar', 'aria-label': 'Sentiment model download progress', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0' }, [
        el('div', { class: 'fyf-progress-fill', style: 'width: 0%' }),
      ]),
      el('p', { id: 'sent-progress-note', style: 'margin: 0; font-size: 14px; line-height: 1.55; color: var(--text-3)' }),
    ]);
    // aria-busy holds back live-region announcements while the percentage ticks up
    panel().setAttribute('aria-busy', 'true');
    panel().replaceChildren(box);
  }
  $('sent-progress-text').textContent = text;
  $('sent-progress-bar').setAttribute('aria-valuenow', String(pct));
  $('sent-progress-bar').firstElementChild.style.width = pct + '%';
  $('sent-progress-note').textContent = pendingText
    ? 'Your review will be analyzed as soon as it finishes.'
    : 'Your browser caches it, so this only happens once. It runs on your device; your text stays here.';
}

function showSentimentLoadError(err) {
  console.warn('Find Your Fit: sentiment model failed to load', err);
  const retry = el('button', { type: 'button', class: 'fyf-btn-outline', text: 'Try again' });
  retry.addEventListener('click', () => {
    ensureSentiment().then(() => { if (pendingText) analyzeNow(pendingText); }).catch(() => {});
  });
  panel().setAttribute('aria-busy', 'false');
  panel().replaceChildren(el('div', { style: 'display: flex; flex-direction: column; gap: 12px' }, [
    el('p', { style: 'margin: 0; font-size: 15px; line-height: 1.55; color: var(--red)' }, [
      el('strong', { text: 'The sentiment classifier didn’t load.' }),
      document.createTextNode(' Check your connection and try again. Search above still works.'),
    ]),
    retry,
  ]));
}

// Starts (or joins) the one-time model download and resolves when the model is ready.
function ensureSentiment() {
  if (sentimentReady()) return Promise.resolve();
  if (!sentimentLoad) {
    showSentimentProgress(0);
    sentimentLoad = loadSentiment(({ progress }) => showSentimentProgress(progress))
      .then(() => {
        panel().setAttribute('aria-busy', 'false');
        if (!pendingText) panel().replaceChildren(muted('Sentiment model ready. Hit Analyze to read a review.'));
      })
      .catch((err) => { showSentimentLoadError(err); throw err; })
      .finally(() => { sentimentLoad = null; });
  }
  return sentimentLoad;
}

async function analyzeNow(t) {
  const token = ++runToken;
  try {
    const res = await sentiment(t);
    if (token !== runToken) return; // a newer request superseded this one
    pendingText = null;
    panel().setAttribute('aria-busy', 'false');
    renderSentiment(res);
  } catch (err) {
    if (token !== runToken) return;
    console.warn('Find Your Fit: sentiment failed', err);
    panel().setAttribute('aria-busy', 'false');
    panel().replaceChildren(el('p', { text: 'Couldn’t analyze that one. Try again.', style: 'margin: 0; color: var(--red)' }));
  }
}

async function runSentiment(text) {
  const t = text.trim();
  if (!t) {
    if (!sentimentLoad) panel().replaceChildren(muted('Paste or pick a review first.'));
    $('review-input').focus();
    return;
  }
  if (!modelReady) return;
  pendingText = t;
  if (!sentimentReady()) {
    // Analyze stays usable during the download; the latest text runs once the model is ready.
    try { await ensureSentiment(); } catch { return; }
    if (pendingText !== t) return; // a newer review was submitted while downloading
  }
  await analyzeNow(t);
}

async function loadSampleReviews() {
  let list = FALLBACK_REVIEWS;
  try {
    const res = await fetch(new URL('../data/sample-reviews.json', import.meta.url));
    if (res.ok) {
      const data = await res.json();
      const arr = Array.isArray(data) ? data : (data.reviews || data.samples || []);
      const texts = arr.map((r) => (typeof r === 'string' ? r : r && (r.text || r.review || r.body))).filter((s) => typeof s === 'string' && s.trim());
      if (texts.length) list = texts;
    }
  } catch (e) { /* fall back to built-in samples */ }
  const chips = list.slice(0, 6).map((text, i) => {
    const b = el('button', { type: 'button', class: 'fyf-chip', title: text, 'aria-label': `Load sample review ${i + 1}: ${text}` });
    b.textContent = '“' + truncate(text, 34) + '”';
    b.disabled = !modelReady;
    b.addEventListener('click', () => { $('review-input').value = text; runSentiment(text); });
    return b;
  });
  $('sample-chips').replaceChildren(...chips);
}

// ---------- boot ----------
function wire() {
  $('search-form').addEventListener('submit', (e) => { e.preventDefault(); runSearch($('search-input').value); });
  document.querySelectorAll('#example-chips .fyf-chip').forEach((chip) => {
    chip.addEventListener('click', () => { $('search-input').value = chip.textContent.trim(); runSearch(chip.textContent); });
  });
  $('sentiment-form').addEventListener('submit', (e) => { e.preventDefault(); runSentiment($('review-input').value); });
  // Focusing the review box is the first sign of interest: fetch the sentiment classifier.
  $('review-input').addEventListener('focus', () => { if (modelReady) ensureSentiment().catch(() => {}); });
  $('status-retry').addEventListener('click', () => location.reload());
  wireTooltip();
}

wire();
loadSampleReviews();
init(setProgress)
  .then(() => { setReady(); drawLegend(); drawPlot(); showVariance(); })
  .catch(setError);
