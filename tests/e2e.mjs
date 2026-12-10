#!/usr/bin/env node
// End-to-end checks for the static Headie Bazaar site (index.html + find-your-fit.html), plus the unit tests in
// tests/unit.mjs.
//
// Two modes:
//   node tests/e2e.mjs                  offline (default). Serves the repo with `python3 -m http.server` and
//                                       answers the Transformers.js import from jsDelivr with
//                                       tests/mock-transformers.mjs, so no model is downloaded. Until the trained
//                                       assets/models/sentiment-head.json exists, requests for it are answered
//                                       with tests/fixtures/sentiment-head.placeholder.json. Semantic-quality
//                                       checks (search relevance, sentiment accuracy) run but are reported as
//                                       "INFO (mock)" and do not affect the exit code: the mock says nothing about
//                                       the real models. Everything else (UI, plot, lazy sentiment loading,
//                                       progress UI, static-only network) is a hard PASS/FAIL.
//   node tests/e2e.mjs --live=<URL>     against a deployed site (e.g. --live=https://example.netlify.app/), with
//                                       the REAL models from jsDelivr + Hugging Face. All checks are hard.
// Options: --timeout=<ms>  embedding-model load timeout (default 60 s offline, 180 s live; env MODEL_TIMEOUT_MS)
//          --sentiment-timeout=<ms>  timeout for the first sentiment result, which needs the sentiment head
//                                    (a small JSON file) and the embedding model (default 30 s offline, 120 s
//                                    live; env SENTIMENT_TIMEOUT_MS)
// Prints PASS / FAIL / INFO per check and exits 1 if any hard check fails. Screenshots go to tests/screenshots/.
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import http from 'node:http';
import { readFileSync, mkdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { runUnitTests, CDN_URL, HEAD_PATH, PLACEHOLDER_HEAD_PATH } from './unit.mjs';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = await import('playwright')); } catch { ({ chromium } = require('playwright')); }

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SHOTS = path.join(ROOT, 'tests', 'screenshots');
const opt = (name) => { const a = process.argv.find((x) => x.startsWith(`--${name}=`)); return a ? a.slice(name.length + 3) : undefined; };
const LIVE = opt('live') ? (opt('live').endsWith('/') ? opt('live') : opt('live') + '/') : null;
const MOCK = !LIVE;
const MODEL_TIMEOUT = Number(opt('timeout') || process.env.MODEL_TIMEOUT_MS) || (LIVE ? 180000 : 60000);
const SENT_TIMEOUT = Number(opt('sentiment-timeout') || process.env.SENTIMENT_TIMEOUT_MS) || (LIVE ? 120000 : 30000);
const MOCK_SRC = readFileSync(path.join(ROOT, 'tests', 'mock-transformers.mjs'), 'utf8');
const MOCK_LOAD_MS = { 'feature-extraction': 300 }; // simulated embedding-model download time
// Sentiment is a softmax head over gte-small embeddings, loaded on demand from this one static file.
const HEAD_RE = /\/assets\/models\/sentiment-head\.json(?:[?#]|$)/;
const OLD_SENT_MODEL_RE = /twitter-roberta/i; // the former second model; must never be requested now
const headRequests = (ctx) => requests.filter((r) => r.ctx === ctx && HEAD_RE.test(r.url));
let usedPlaceholderHead = false;

const FONT_HOSTS = new Set(['fonts.googleapis.com', 'fonts.gstatic.com']);
const isHfHost = (h) => h === 'huggingface.co' || h.endsWith('.huggingface.co') || h === 'hf.co' || h.endsWith('.hf.co');
const catalog = JSON.parse(readFileSync(path.join(ROOT, 'assets/data/catalog.json'), 'utf8'));
const reviews = JSON.parse(readFileSync(path.join(ROOT, 'assets/data/sample-reviews.json'), 'utf8'));
const byId = new Map(catalog.map((c) => [c.id, c]));
const itemText = (it) => [it.title, it.description, ...(it.tags || [])].join(' ').toLowerCase();
const SPARKLE = /rhinestone|holo|holographic|sequin|sparkl|glitter|crystal|iridescent|metallic|shimmer/i;

// ---------- harness ----------
// kind: 'hard' (default) or 'semantic'. Semantic checks measure model quality: hard in live mode, INFO in mock mode.
const results = [];
const indent = (s) => String(s).replace(/\n/g, '\n      ');
async function check(name, fn, { semantic = false } = {}) {
  const info = semantic && MOCK;
  try {
    const detail = await fn();
    results.push({ name, ok: true, info });
    console.log(`${info ? 'INFO (mock) pass' : 'PASS'}  ${name}${detail ? `\n      ${indent(detail)}` : ''}`);
  } catch (err) {
    results.push({ name, ok: info, info });
    console.log(`${info ? 'INFO (mock) miss' : 'FAIL'}  ${name}\n      ${indent(err && err.message || err)}`);
  }
}
function note(name, msg) { results.push({ name, ok: true, info: true }); console.log(`INFO  ${name}\n      ${indent(msg)}`); }
function assert(cond, msg) { if (!cond) throw new Error(msg); }

function freePort() {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.unref();
    s.on('error', reject);
    s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => resolve(port)); });
  });
}
// node:http rather than fetch(): undici can crash on python's HTTP/1.0 responses when the body is not drained
const ping = (u) => new Promise((resolve) => {
  const req = http.get(u, (res) => { res.resume(); resolve(res.statusCode === 200); });
  req.on('error', () => resolve(false));
  req.setTimeout(1000, () => { req.destroy(); resolve(false); });
});
async function startServer() {
  const port = await freePort();
  const proc = spawn('python3', ['-m', 'http.server', String(port), '--bind', '127.0.0.1'], { cwd: ROOT, stdio: 'ignore' });
  const base = `http://127.0.0.1:${port}/`;
  for (let i = 0; i < 100; i++) {
    if (proc.exitCode !== null) throw new Error('http.server exited early');
    if (await ping(base)) return { proc, base, port };
    await new Promise((r) => setTimeout(r, 100));
  }
  proc.kill();
  throw new Error('http.server did not respond within 10s');
}

const isFontUrl = (u) => { try { return FONT_HOSTS.has(new URL(u).hostname); } catch { return false; } };
// Collect console errors / page errors / failed requests, ignoring Google Fonts failures only.
function watchErrors(page) {
  const errors = [];
  page.on('console', (m) => {
    if (m.type() !== 'error') return;
    const loc = m.location() && m.location().url;
    if (isFontUrl(loc) || /fonts\.(googleapis|gstatic)\.com/.test(m.text())) return;
    errors.push(`console: ${m.text()}${loc ? ` (${loc})` : ''}`);
  });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('requestfailed', (r) => { if (!isFontUrl(r.url())) errors.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`); });
  page.on('response', (r) => { if (r.status() >= 400 && !isFontUrl(r.url())) errors.push(`HTTP ${r.status()}: ${r.url()}`); });
  return errors;
}

// ---------- contexts ----------
const requests = []; // every request from every context: { url, ctx }
let browser;
async function newContext(label, opts) {
  const ctx = await browser.newContext(opts);
  ctx.on('request', (r) => requests.push({ url: r.url(), ctx: label }));
  if (MOCK) {
    // Exactly the URL nlp.js imports; module scripts are CORS requests, so send ACAO.
    await ctx.route((u) => u.href === CDN_URL, (route) => route.fulfill({
      status: 200, contentType: 'application/javascript', headers: { 'access-control-allow-origin': '*' }, body: MOCK_SRC,
    }));
    await ctx.addInitScript((ms) => { window.__MOCK_LOAD_MS = ms; }, MOCK_LOAD_MS);
    // Until the trained head exists, serve the placeholder at the real URL (checked per request, so the real
    // file is used as soon as it appears). The request URL is unchanged, so the on-demand checks still see it.
    await ctx.route((u) => HEAD_RE.test(u.pathname), (route) => {
      if (existsSync(HEAD_PATH)) return route.continue();
      usedPlaceholderHead = true;
      return route.fulfill({ status: 200, contentType: 'application/json', body: readFileSync(PLACEHOLDER_HEAD_PATH, 'utf8') });
    });
  }
  // Record every progressbar (other than the page-level #status-bar) that is visible at any moment.
  await ctx.addInitScript(() => {
    window.__progressSeen = [];
    const tick = () => {
      document.querySelectorAll('[role="progressbar"]').forEach((pb) => {
        if (pb.id === 'status-bar' || !pb.getClientRects().length || pb.closest('[hidden]')) return;
        const key = `${pb.id || '(no id)'} in #${pb.closest('[id]:not([role="progressbar"])')?.id || '?'} / section #${pb.closest('section')?.id || '?'}`;
        const now = Number(pb.getAttribute('aria-valuenow'));
        const seen = window.__progressSeen.find((s) => s.key === key);
        if (seen) { seen.values.add(now); seen.inReviews ||= !!pb.closest('#reviews'); } else window.__progressSeen.push({ key, values: new Set([now]), inReviews: !!pb.closest('#reviews') });
      });
    };
    setInterval(tick, 25);
  });
  return ctx;
}
const progressSeen = (page) => page.evaluate(() => window.__progressSeen.map((s) => ({ key: s.key, inReviews: s.inReviews, values: [...s.values].sort((a, b) => a - b) })));
const mockCalls = (page) => page.evaluate(() => (window.__mockCalls || []).map((c) => c.task));

// ---------- page helpers ----------
const pageTheme = (page) => page.$eval('#page', (e) => e.className);
const waitReady = (page) => page.waitForFunction(() => !document.getElementById('search-btn').disabled, null, { timeout: MODEL_TIMEOUT });

async function runSearch(page, q) {
  await page.fill('#search-input', q);
  await page.click('#search-btn');
  await page.waitForFunction((q) => {
    const t = document.getElementById('search-status').textContent;
    return t.startsWith('Showing') && t.includes(q);
  }, q, { timeout: 30000 });
  return page.$$eval('#results .fyf-card', (cards) => cards.map((c) => ({
    id: c.dataset.id || null,
    title: c.querySelector('h3')?.textContent.trim(),
    score: parseFloat(c.querySelector('strong')?.textContent),
  })));
}
function cardIds(cards) {
  return cards.map((c) => {
    if (c.id) return c.id;
    const hit = catalog.find((it) => it.title === c.title); // fallback if data-id is missing
    return hit ? hit.id : `?${c.title}`;
  });
}

// Plot geometry in viewBox units, parsed from the transforms find-your-fit.js writes.
async function readPlot(page) {
  return page.evaluate(() => {
    const svg = document.getElementById('plot');
    const vb = svg.viewBox.baseVal;
    const pos = (g) => { const m = /translate\(([-\d.]+)[ ,]+([-\d.]+)\)/.exec(g.getAttribute('transform') || ''); return m ? { x: +m[1], y: +m[2] } : null; };
    const star = svg.querySelector('path[fill="url(#fyfStarGrad)"]');
    return {
      vb: { w: vb.width, h: vb.height },
      points: [...svg.querySelectorAll('g.fyf-pt[data-id]')].map((g) => ({
        id: g.dataset.id, ...pos(g), ring: !!g.querySelector('.fyf-ring'), dim: g.classList.contains('fyf-dim'),
      })),
      allPts: svg.querySelectorAll('g.fyf-pt').length,
      query: star ? pos(star.closest('g')) : null,
      links: [...svg.querySelectorAll('line.fyf-link')].map((l) => ({ x1: +l.getAttribute('x1'), y1: +l.getAttribute('y1'), x2: +l.getAttribute('x2'), y2: +l.getAttribute('y2') })),
    };
  });
}

// Viewport screenshot with the target scrolled to just below the sticky header.
async function shot(page, sel, file) {
  await page.$eval(sel, (e) => window.scrollTo(0, e.getBoundingClientRect().top + window.scrollY - document.querySelector('header').offsetHeight - 16));
  await page.screenshot({ path: path.join(SHOTS, file) }).catch(() => {});
}

async function readSentiment(page) {
  return page.evaluate(() => {
    const root = document.getElementById('sentiment-result');
    const badge = root.querySelector('.fyf-badge');
    const label = ['positive', 'neutral', 'negative'].find((k) => badge.classList.contains(k)) || badge.textContent.trim().toLowerCase();
    const conf = parseFloat([...root.querySelectorAll('strong')].find((s) => /confidence/.test(s.parentElement.textContent)).textContent);
    const pct = {};
    root.querySelectorAll('[role="group"] > div').forEach((row) => {
      const spans = row.querySelectorAll('span');
      pct[spans[0].textContent.trim().toLowerCase()] = parseFloat(spans[1].textContent);
    });
    return { label, conf, pct };
  });
}
async function analyze(page, text, timeout = 30000) {
  await page.evaluate(() => document.getElementById('sentiment-result').replaceChildren());
  await page.fill('#review-input', text);
  await page.click('#analyze-btn', { timeout });
  await page.waitForSelector('#sentiment-result .fyf-badge', { timeout });
  return readSentiment(page);
}

// ---------- run ----------
mkdirSync(SHOTS, { recursive: true });
let server;
const cleanup = () => { try { server?.proc.kill(); } catch { /* ignore */ } };
process.on('SIGINT', () => { cleanup(); process.exit(130); });
process.on('exit', cleanup); // also covers crashes that bypass finally
process.on('uncaughtException', (e) => { console.log(`FAIL  harness crash: ${e && e.stack || e}`); cleanup(); process.exit(1); });

console.log(`Mode: ${MOCK ? 'offline (mock Transformers.js; semantic checks are INFO only)' : `LIVE ${LIVE} (real models)`}`);
console.log(`Timeouts: embedding model ${MODEL_TIMEOUT} ms, first sentiment result ${SENT_TIMEOUT} ms`);
if (MOCK) console.log(`Sentiment head: ${existsSync(HEAD_PATH) ? path.relative(ROOT, HEAD_PATH) : `${path.relative(ROOT, PLACEHOLDER_HEAD_PATH)} (assets/models/sentiment-head.json not present yet)`}`);
console.log('');

// 0. unit tests (no browser)
for (const u of await runUnitTests()) await check(u.name, () => { if (!u.ok) throw new Error(u.detail); return u.detail; });

try {
  let base;
  if (MOCK) { server = await startServer(); base = server.base; } else base = LIVE;
  const url = (p) => new URL(p, base).href;
  const siteOrigin = new URL(base).origin;
  browser = await chromium.launch();
  console.log(`\nSite ${base}\n`);

  // 1. index.html
  {
    const ctx = await newContext('index', { viewport: { width: 1280, height: 900 } });
    const page = await ctx.newPage();
    const errors = watchErrors(page);
    await page.goto(url('index.html'), { waitUntil: 'load' });
    await page.waitForTimeout(300);
    await check('1a index: no console/page errors', () => { assert(!errors.length, errors.join('\n')); });
    await check('1b index: nav has "Find Your Fit" -> find-your-fit.html', async () => {
      const links = await page.$$eval('header nav a', (as) => as.filter((a) => a.textContent.trim() === 'Find Your Fit').map((a) => a.getAttribute('href')));
      assert(links.includes('find-your-fit.html'), `found hrefs: ${JSON.stringify(links)}`);
    });
    await check('1c index: fee calculator updates on slider change', async () => {
      const before = await page.textContent('#calc-annual');
      await page.fill('#calc-price', '300');
      const after = await page.textContent('#calc-annual');
      const out = await page.textContent('#calc-price-out');
      assert(out.trim() === '$300', `#calc-price-out is ${out}`);
      assert(before !== after, `#calc-annual unchanged (${before})`);
      return `annual savings ${before} -> ${after}`;
    });
    await check('1d index: theme toggle switches hb-dark <-> hb-light', async () => {
      const t0 = await pageTheme(page);
      await page.click('#theme-toggle'); const t1 = await pageTheme(page);
      await page.click('#theme-toggle'); const t2 = await pageTheme(page);
      assert(t0 === 'hb-dark' && t1 === 'hb-light' && t2 === 'hb-dark', `${t0} -> ${t1} -> ${t2}`);
    });
    await ctx.close();
  }

  // 2-6: find-your-fit.html on desktop
  const ctx = await newContext('desktop', { viewport: { width: 1280, height: 900 } });
  const page = await ctx.newPage();
  const errors = watchErrors(page);
  await page.goto(url('find-your-fit.html'), { waitUntil: 'load' });

  await check('2a fyf: nav "Find Your Fit" has aria-current="page"', async () => {
    const cur = await page.$$eval('header nav a', (as) => as.filter((a) => a.textContent.trim() === 'Find Your Fit').map((a) => a.getAttribute('aria-current')));
    assert(cur.includes('page'), `aria-current values: ${JSON.stringify(cur)}`);
  });
  await check('2b fyf: theme toggle works and persists after reload', async () => {
    const t0 = await pageTheme(page);
    await page.click('#theme-toggle');
    const t1 = await pageTheme(page);
    const stored = await page.evaluate(() => localStorage.getItem('hb-theme'));
    await page.reload({ waitUntil: 'load' });
    const t2 = await pageTheme(page);
    await page.click('#theme-toggle'); // back to dark for the rest of the run
    const t3 = await pageTheme(page);
    assert(t0 === 'hb-dark' && t1 === 'hb-light' && stored === 'light' && t2 === 'hb-light' && t3 === 'hb-dark',
      `${t0} -> click ${t1} (stored ${stored}) -> reload ${t2} -> click ${t3}`);
  });

  let ready = false;
  await check('3  fyf: embedding model loads (search button enabled)', async () => {
    const t0 = Date.now();
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitReady(page);
    ready = true;
    const calls = MOCK ? ` mock pipeline calls: [${await mockCalls(page)}]` : '';
    return `ready in ${((Date.now() - t0) / 1000).toFixed(2)} s (status: "${(await page.textContent('#status-text')).trim()}")${calls}`;
  });

  if (ready) {
    await page.waitForFunction(() => document.querySelectorAll('#plot g.fyf-pt').length > 0, null, { timeout: 10000 }).catch(() => {});
    await check('5a plot before search: one point per item, no query marker, spread >= 40%', async () => {
      const p = await readPlot(page);
      const ids = p.points.map((q) => q.id);
      assert(p.points.length === catalog.length && p.allPts === catalog.length, `${p.points.length} data-id points / ${p.allPts} .fyf-pt, expected ${catalog.length}`);
      assert(new Set(ids).size === ids.length && ids.every((id) => byId.has(id)), 'point ids do not match catalog ids');
      assert(!p.query && !p.links.length, 'query marker or links present before any search');
      const xs = p.points.map((q) => q.x), ys = p.points.map((q) => q.y);
      const sx = (Math.max(...xs) - Math.min(...xs)) / p.vb.w, sy = (Math.max(...ys) - Math.min(...ys)) / p.vb.h;
      assert(sx >= 0.4 && sy >= 0.4, `degenerate plot: spans ${(sx * 100).toFixed(0)}% width, ${(sy * 100).toFixed(0)}% height`);
      return `${p.points.length} points, spread ${(sx * 100).toFixed(0)}% x ${(sy * 100).toFixed(0)}%`;
    });

    const fmt = (ids) => ids.map((id) => `${id} [${byId.get(id)?.category}]`).join(', ');
    let sparklyIds = null;
    await check('4a search "sparkly outfit for a desert festival": 6 cards with data-id, sorted scores in [-1,1]', async () => {
      const cards = await runSearch(page, 'sparkly outfit for a desert festival');
      const missing = cards.filter((c) => !c.id).length;
      sparklyIds = cardIds(cards);
      assert(!missing, `${missing} result cards lack data-id`);
      assert(cards.length === 6, `${cards.length} cards`);
      const s = cards.map((c) => c.score);
      assert(s.every((x) => Number.isFinite(x) && x >= -1 && x <= 1), `scores out of range: ${s}`);
      assert(s.every((x, i) => i === 0 || s[i - 1] >= x), `scores not descending: ${s}`);
      return `top 6: ${sparklyIds.map((id, i) => `${id} ${s[i].toFixed(2)}`).join(', ')}`;
    });
    await shot(page, '#results', 'dark-desktop-search.png');
    await check('4b sparkle items in top 3 of "sparkly outfit for a desert festival" (>= 2/3)', () => {
      assert(sparklyIds, 'no results');
      const hits = sparklyIds.slice(0, 3).filter((id) => SPARKLE.test(itemText(byId.get(id)))).length;
      assert(hits >= 2, `only ${hits}/3 sparkle items in top 3: ${fmt(sparklyIds.slice(0, 3))}`);
      return `top 3: ${fmt(sparklyIds.slice(0, 3))}`;
    }, { semantic: true });

    await check('5b plot after search: query marker in viewBox, top results linked + ringed', async () => {
      assert(sparklyIds, 'no search results to compare against');
      const p = await readPlot(page);
      assert(p.query, 'no query marker (gradient star) in #plot');
      assert(p.query.x >= 0 && p.query.x <= p.vb.w && p.query.y >= 0 && p.query.y <= p.vb.h, `query marker at ${p.query.x},${p.query.y} outside viewBox`);
      assert(p.points.length === catalog.length, `${p.points.length} points after search`);
      const ringed = p.points.filter((q) => q.ring).map((q) => q.id).sort();
      assert(JSON.stringify(ringed) === JSON.stringify([...sparklyIds].sort()), `ringed ${ringed} != results ${sparklyIds}`);
      assert(p.points.filter((q) => q.dim).length === catalog.length - sparklyIds.length, 'non-results not all dimmed');
      assert(p.links.length === sparklyIds.length, `${p.links.length} links, expected ${sparklyIds.length}`);
      for (const id of sparklyIds) {
        const pt = p.points.find((q) => q.id === id);
        const ok = p.links.some((l) => Math.abs(l.x1 - p.query.x) < 1 && Math.abs(l.y1 - p.query.y) < 1 && Math.abs(l.x2 - pt.x) < 1 && Math.abs(l.y2 - pt.y) < 1);
        assert(ok, `no link from query marker to ${id}`);
      }
      return `marker at (${p.query.x.toFixed(0)}, ${p.query.y.toFixed(0)}), ${p.links.length} links, ${ringed.length} rings`;
    });

    const topCheck = (name, q, pred) => check(name, async () => {
      const ids = cardIds(await runSearch(page, q));
      assert(ids.slice(0, 3).some((id) => byId.has(id) && pred(byId.get(id))), `top 3: ${fmt(ids.slice(0, 3))}`);
      return `top 3: ${fmt(ids.slice(0, 3))}`;
    }, { semantic: true });
    await topCheck('4c search "something warm for cold night sets": outerwear/warm in top 3', 'something warm for cold night sets',
      (it) => it.category === 'Outerwear' || /faux.?fur|fleece|warm|cozy|cold/i.test(itemText(it)));
    await topCheck('4d search "glows under blacklight": UV/glow in top 3', 'glows under blacklight',
      (it) => /uv|glow|blacklight|reactive|phosphor|neon/i.test(itemText(it)));
    await topCheck('4e search "LED spinning toy": Flow Toys in top 3', 'LED spinning toy', (it) => it.category === 'Flow Toys');
    await check('4f paraphrase: sparkly vs glittery queries share >= 3 of top 6', async () => {
      const a = sparklyIds || cardIds(await runSearch(page, 'sparkly outfit for a desert festival'));
      const b = cardIds(await runSearch(page, 'glittery fit for a hot sunny day festival'));
      const shared = a.filter((id) => b.includes(id));
      assert(shared.length >= 3, `shared ${shared.length}: [${shared}]\n  A: ${a}\n  B: ${b}`);
      return `shared ${shared.length}: ${shared.join(', ')}`;
    }, { semantic: true });

    // ---- 6. sentiment: lazy loading, progress UI, then results ----
    let sentimentOk = false;
    await check('6a sentiment head NOT requested before any sentiment interaction; one pipeline() so far', async () => {
      await page.waitForTimeout(MOCK ? 1000 : 3000); // give an (unwanted) idle preload a chance to show up
      const hits = headRequests('desktop').map((r) => r.url);
      assert(!hits.length, `sentiment-head.json requested before interaction:\n${hits.slice(0, 5).join('\n')}`);
      const old = requests.filter((r) => OLD_SENT_MODEL_RE.test(r.url)).map((r) => r.url);
      assert(!old.length, `twitter-roberta requested:\n${old.slice(0, 5).join('\n')}`);
      if (MOCK) {
        const calls = await mockCalls(page);
        assert(calls.length === 1 && calls[0] === 'feature-extraction', `pipeline() calls: [${calls}] (expected exactly [feature-extraction])`);
        return `pipeline() calls so far: [${calls}]; no sentiment-head.json request`;
      }
      return `${requests.filter((r) => r.ctx === 'desktop').length} requests so far, none for sentiment-head.json`;
    });

    let focusStarted = false;
    await check('6b focusing the review box requests sentiment-head.json', async () => {
      await page.evaluate(() => { window.__progressSeen.length = 0; });
      await page.focus('#review-input');
      for (let i = 0; i < (MOCK ? 40 : 200) && !(focusStarted = headRequests('desktop').length > 0); i++) await page.waitForTimeout(50);
      assert(focusStarted, 'no sentiment-head.json request after focusing #review-input');
      return `requested: ${headRequests('desktop')[0].url}${MOCK && usedPlaceholderHead ? ' (answered with the placeholder)' : ''}`;
    });

    await check('6c Analyze produces a result; head fetched once; still ONE pipeline() call total (feature-extraction)', async () => {
      const t0 = Date.now();
      await page.fill('#review-input', reviews[0].text);
      await page.click('#analyze-btn', { timeout: SENT_TIMEOUT });
      await page.waitForSelector('#sentiment-result .fyf-badge', { timeout: SENT_TIMEOUT });
      const secs = ((Date.now() - t0) / 1000).toFixed(1);
      const n = headRequests('desktop').length;
      assert(n === 1, `sentiment-head.json requested ${n} times`);
      if (MOCK) {
        const calls = await mockCalls(page);
        assert(calls.length === 1 && calls[0] === 'feature-extraction', `pipeline() calls: [${calls}] (expected exactly one, feature-extraction)`);
      }
      assert(!requests.some((r) => OLD_SENT_MODEL_RE.test(r.url)), 'twitter-roberta was requested');
      const r = await readSentiment(page);
      sentimentOk = true;
      // The head is a few KB, so a progress bar may flash or never be seen: report it, never fail on it.
      const seen = await progressSeen(page);
      const inPanel = seen.filter((s) => s.inReviews);
      note('6c-progress sentiment progress indicator', inPanel.length
        ? inPanel.map((s) => `${s.key}: aria-valuenow ${s.values.join(', ')}`).join('; ')
        : `no role=progressbar seen in #reviews (fine: the head is tiny)${seen.length ? `; seen elsewhere: ${seen.map((s) => s.key).join('; ')}` : ''}`);
      return `result "${r.label}" ${r.conf}% ${secs} s after Analyze`;
    });

    // 6f: #sentiment-metrics (held-out accuracy from sentimentInfo()) is optional UI; INFO when it is absent.
    const metrics = sentimentOk ? await page.evaluate(() => {
      const e = document.getElementById('sentiment-metrics');
      return e ? { text: e.textContent.trim(), hidden: !!e.closest('[hidden]') || !e.getClientRects().length } : null;
    }) : null;
    if (sentimentOk && !metrics) note('6f #sentiment-metrics (held-out accuracy)', 'element not in find-your-fit.html (yet); nothing to check');
    else if (metrics && !metrics.text && MOCK && usedPlaceholderHead) {
      note('6f #sentiment-metrics (held-out accuracy)', 'element is empty, but the placeholder head\'s meta has no real metrics; re-run once assets/models/sentiment-head.json exists');
    } else {
      await check('6f #sentiment-metrics (held-out accuracy from sentimentInfo()) is non-empty after the head loaded', () => {
        assert(sentimentOk, 'sentiment never produced a result');
        assert(metrics.text, '#sentiment-metrics exists but is empty after the head loaded');
        return `"${metrics.text.slice(0, 160)}"${metrics.hidden ? ' (element is hidden)' : ''}`;
      });
    }

    let rows = null;
    await check('6d sentiment output is consistent for every case (3 classes sum to 100%, label = max = confidence)', async () => {
      assert(sentimentOk, 'sentiment never produced a result');
      await page.click('#theme-toggle'); // light theme for the sentiment screenshot
      rows = []; const problems = [];
      const cases = [...reviews.map((r) => ({ ...r, sample: true })),
        { text: 'Absolutely love it, best purchase ever!', expected: 'positive' },
        { text: 'Broke after one night and the seller never answered.', expected: 'negative' }];
      for (const c of cases) {
        const r = await analyze(page, c.text);
        const vals = ['positive', 'neutral', 'negative'].map((k) => r.pct[k]);
        const sum = vals.reduce((a, b) => a + b, 0), max = Math.max(...vals);
        if (vals.some((v) => !Number.isFinite(v)) || Math.abs(sum - 100) > 1.5) problems.push(`sum ${sum.toFixed(1)} for "${c.text.slice(0, 40)}"`);
        if (Math.abs(r.conf - max) > 0.6) problems.push(`confidence ${r.conf}% != max ${max}% for "${c.text.slice(0, 40)}"`);
        if (r.pct[r.label] !== max) problems.push(`label ${r.label} is not the max class for "${c.text.slice(0, 40)}"`);
        rows.push({ ...c, ...r, ok: r.label === c.expected });
      }
      await shot(page, '#sentiment-form', 'light-desktop-sentiment.png');
      await page.click('#theme-toggle');
      assert(!problems.length, problems.join('\n'));
      return `${rows.length} reviews analyzed`;
    });
    await check('6e sentiment accuracy: >= 7/9 sample reviews and both extra cases match', () => {
      assert(rows && rows.length, 'no sentiment rows');
      const table = rows.map((r) => `${r.ok ? 'ok ' : 'XX '} exp ${r.expected.padEnd(8)} got ${r.label.padEnd(8)} ${String(r.conf).padStart(3)}%  ` +
        `pos ${r.pct.positive.toFixed(1).padStart(5)} neu ${r.pct.neutral.toFixed(1).padStart(5)} neg ${r.pct.negative.toFixed(1).padStart(5)}  ${r.sample ? '' : '[extra] '}"${r.text.slice(0, 50)}"`).join('\n');
      const matched = rows.filter((r) => r.sample && r.ok).length;
      const extraBad = rows.filter((r) => !r.sample && !r.ok).length;
      assert(matched >= 7 && !extraBad, `${matched}/${reviews.length} samples match, ${extraBad} extra cases wrong\n${table}`);
      return `${matched}/${reviews.length} samples match\n${table}`;
    }, { semantic: true });
  } else {
    for (const n of ['4 semantic search', '5 embedding plot', '6 sentiment']) await check(n, () => { throw new Error('skipped: model never became ready'); });
  }
  await check('2c fyf: no console/page errors during the desktop run', () => { assert(!errors.length, errors.join('\n')); });
  await ctx.close();

  // 7. mobile, both themes
  for (const theme of ['dark', 'light']) {
    await check(`7  mobile 375x812 ${theme}: no horizontal scroll, plot visible and narrower than viewport`, async () => {
      const mctx = await newContext(`mobile-${theme}`, { viewport: { width: 375, height: 812 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
      await mctx.addInitScript((t) => localStorage.setItem('hb-theme', t), theme);
      const m = await mctx.newPage();
      const merr = watchErrors(m);
      try {
        await m.goto(url('find-your-fit.html'), { waitUntil: 'load' });
        assert(await pageTheme(m) === `hb-${theme}`, `theme is ${await pageTheme(m)}`);
        await waitReady(m);
        await runSearch(m, 'sparkly outfit for a desert festival');
        const sw = await m.evaluate(() => document.scrollingElement.scrollWidth);
        const box = await m.locator('#plot').boundingBox();
        assert(sw <= 376, `scrollWidth ${sw} > 376`);
        assert(await m.locator('#plot').isVisible() && box && box.width > 0 && box.height > 0, 'plot not visible');
        assert(box.width < 375, `plot width ${box.width} >= viewport`);
        assert(!merr.length, merr.join('\n'));
        if (theme === 'dark') await shot(m, '#plot-wrap', 'dark-mobile.png');
        return `scrollWidth ${sw}, plot ${box.width.toFixed(0)}x${box.height.toFixed(0)}`;
      } finally { await mctx.close(); }
    });
  }

  // 8. network allow-list
  await check(MOCK ? '8  static-only (mock): only the local server, Google Fonts and the intercepted jsDelivr URL; no Hugging Face'
    : '8  network (live): only the site, Google Fonts, cdn.jsdelivr.net and Hugging Face hosts', () => {
    const allowed = (u) => {
      const p = new URL(u);
      if (p.protocol === 'data:' || p.protocol === 'blob:') return true;
      if (p.origin === siteOrigin || FONT_HOSTS.has(p.hostname)) return true;
      if (MOCK) return p.href === CDN_URL;
      return p.hostname === 'cdn.jsdelivr.net' || isHfHost(p.hostname);
    };
    const bad = [...new Set(requests.map((r) => r.url).filter((u) => !allowed(u)))];
    const hf = requests.filter((r) => { try { return isHfHost(new URL(r.url).hostname); } catch { return false; } }).length;
    assert(!bad.length, `${bad.length} disallowed requests:\n${bad.slice(0, 15).join('\n')}`);
    const old = [...new Set(requests.map((r) => r.url).filter((u) => OLD_SENT_MODEL_RE.test(u)))];
    assert(!old.length, `the removed twitter-roberta model was requested:\n${old.slice(0, 5).join('\n')}`);
    const cdn = requests.filter((r) => r.url.startsWith('https://cdn.jsdelivr.net/')).length;
    return `${requests.length} requests: ${cdn} jsDelivr, ${hf} Hugging Face, rest local/fonts`;
  });
} catch (err) {
  results.push({ name: 'harness', ok: false });
  console.log(`FAIL  harness error: ${err && err.stack || err}`);
} finally {
  await browser?.close().catch(() => {});
  cleanup();
}

const failed = results.filter((r) => !r.ok);
const hard = results.filter((r) => !r.info);
const infos = results.filter((r) => r.info);
console.log(`\n${hard.length - failed.length}/${hard.length} hard checks passed${failed.length ? `; failed: ${failed.map((f) => f.name.split(':')[0].trim()).join(', ')}` : ''}` +
  `${infos.length ? `; ${infos.length} INFO${MOCK ? ' (mock semantic checks / notes, not counted)' : ''}` : ''}`);
console.log(`Screenshots: ${path.relative(process.cwd(), SHOTS) || SHOTS}`);
process.exit(failed.length ? 1 : 0);
