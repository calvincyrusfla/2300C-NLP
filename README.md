# The Headie Bazaar — Vendor Landing Page

Static landing page for makers selling handmade festival wear on The Headie Bazaar.

## Structure

```
index.html                     # the vendor landing page
find-your-fit.html             # Find Your Fit: in-browser NLP demo (semantic search + review sentiment)
assets/css/styles.css          # theme tokens (dark/light), base styles, Find Your Fit styles
assets/js/main.js              # theme toggle + fee savings calculator
assets/js/nlp.js               # NLP layer: model loading, embeddings, search, PCA, sentiment
assets/js/find-your-fit.js     # Find Your Fit UI: status card, results, embedding map, sentiment panel
assets/data/catalog.json       # the 30 demo listings that are searched
assets/data/sample-reviews.json # sample reviews for the sentiment chips
assets/models/sentiment-head.json # trained sentiment classifier weights (3 x 384 + biases, with metrics)
assets/img/                    # placeholder artwork (SVG) and favicon
tests/e2e.mjs                  # end-to-end browser tests (Playwright); tests/unit.mjs: unit tests
tests/fixtures/train-head-in-browser.js # script that trained the sentiment head in a browser
netlify.toml                   # Netlify config (no build step, publishes repo root)
```

## Find Your Fit (NLP demo)

`find-your-fit.html` lets shoppers describe a look in their own words ("sparkly outfit for a desert festival") and
ranks the catalog by meaning, plots where the query lands on a 2D map of the catalog, and reads the tone of a pasted
customer review. All inference runs in the visitor's browser; there is no server and no API call, and nothing the
visitor types leaves the page.

**Models and runtime**

| Use | Model | Kind | Size (int8 ONNX) | Loaded |
| --- | --- | --- | --- | --- |
| Search + map | [`Xenova/gte-small`](https://huggingface.co/Xenova/gte-small) (port of `thenlper/gte-small`) | sentence encoder, 384-dim | ~34 MB | with the page |
| Sentiment | softmax head trained on gte-small embeddings (`assets/models/sentiment-head.json`) | 3-class linear classifier | a few KB | on demand |

Runtime: [Transformers.js](https://huggingface.co/docs/transformers.js) 3.8.1 on ONNX Runtime Web (WebAssembly).
The library is imported from jsDelivr and the model weights are fetched from the Hugging Face Hub on the first visit;
the browser caches both (weights in the Cache API, the library in its HTTP cache), so later visits start almost instantly. Nothing is bundled or built, so the site
stays a plain static site on Netlify.

**How it works**

- **Embeddings.** Each listing is embedded from `title + description + tags`; GTE token embeddings are
  mean-pooled and L2-normalized to a 384-dim unit vector. The 30 catalog embeddings are computed in the browser at load.
- **Search.** The query is embedded the same way. Cosine similarity is the dot product of the unit vectors; the top 6
  listings are shown with their scores.
- **Map.** PCA (top 2 principal components, by power iteration) is fit in the browser over the 30 catalog vectors, and
  the query is projected with the same components. The caption shows the share of variance PC1 and PC2 actually capture,
  computed at runtime.
- **Sentiment.** Transfer learning: the review is embedded with the same frozen gte-small encoder, then a
  multinomial logistic-regression (softmax) layer maps the 384-dim vector to negative / neutral / positive. The layer
  (384 × 3 weights + 3 biases) was trained on a class-balanced sample of `SetFit/amazon_reviews_multi_en` (English Amazon
  product reviews; 1–2 stars = negative, 3 = neutral, 4–5 = positive), with L2 strength picked on a validation split and
  accuracy reported on a held-out test split (see below). Training ran in a browser with the same Transformers.js model
  the site uses (`tests/fixtures/train-head-in-browser.js`). The weights load only when the visitor focuses the review box,
  clicks a sample review or clicks Analyze.

**Sentiment classifier results** (held-out test split, 900 class-balanced reviews; chance = 33.3%)

| Metric | Value |
| --- | --- |
| Accuracy | **69.2%** (train 75.1%) |
| Macro-F1 | 0.694 |
| F1 negative / neutral / positive | 0.764 / 0.572 / 0.747 |
| L2 strength (picked on validation) | 0.001 (val. accuracy 0.750 / **0.760** / 0.758 for 1e-4 / 1e-3 / 1e-2) |

Confusion matrix (rows = true, columns = predicted, order negative / neutral / positive):
`[[231, 61, 8], [71, 178, 51], [3, 83, 214]]`. Errors are almost all between neighbours: negative and positive are
confused only 11 times out of 600. On the page's demo reviews, the positive and negative examples and the mixed 3-star-style
neutral examples are classified correctly; a purely factual review ("Arrived on Thursday. Fits as described.") is read as
positive, because in star-rated data short factual reviews mostly come with 4–5 stars. That example is kept on purpose.

**Why gte-small (model comparison)**

Three small sentence encoders were compared on this catalog in a real browser, using 9 hand-labeled queries
(for example "sparkly outfit for a desert festival", "something warm for cold night sets", "it might rain all weekend",
"staying cool in brutal heat"), each with 3–4 listings judged relevant by hand. Metric: precision@3, the share of the top 3
results that are relevant (27 slots in all).

| Model | Size (int8) | Precision@3 |
| --- | --- | --- |
| `Xenova/all-MiniLM-L6-v2` | ~23 MB | 0.56 |
| `Xenova/bge-small-en-v1.5` (CLS pooling + query instruction) | ~34 MB | 0.67 |
| `Xenova/gte-small` | ~34 MB | **0.78** |

MiniLM ranked no sparkle items in the top 3 for either "sparkly…" query; gte-small put the holographic bodysuit first.
This is a tiny, hand-labeled test set, so treat the numbers as a sanity check rather than a benchmark.

**Tests**

```bash
node tests/e2e.mjs                      # offline: serves the repo and uses a stand-in model (no downloads)
node tests/e2e.mjs --live=<deployed-url> # runs the real models against a deployed site
```

**Limitations**

- First visit downloads ~34 MB for search; the sentiment classifier adds only a few KB.
- Neutral is the hardest class: 3-star reviews are usually mixed ("nice, but…") rather than factual, so plain
  statements like "Arrived Thursday." can still be read with some sentiment. Labels come from star ratings, which are noisy.
- The classifier is linear on top of a frozen 34 MB encoder; a fine-tuned transformer would be more accurate but far
  larger to download.
- The 2D map keeps only two of 384 dimensions, so distances on it are approximate; the ranking uses the full vectors.
- Needs a browser with WebAssembly; the demo catalog is 30 hand-written listings.

## Local preview

Any static server works, e.g.:

```bash
python3 -m http.server 8000
```

## Deploying on Netlify

Connect this repo in Netlify; it reads `netlify.toml` and publishes the repo root with no build command.
The footer newsletter form uses Netlify Forms — submissions show up under **Forms** in the Netlify dashboard once the site is deployed.

## Before launch

Items in `[square brackets]` on the page are placeholders from the design (founding-maker quotes, number of founding spots,
payout schedule, payment-processing policy, competitor-fee "as of" dates). Fill them in before going live.
