# The Headie Bazaar — Vendor Landing Page

Static landing page for makers selling handmade festival wear on The Headie Bazaar.

## Structure

```
index.html            # the page
assets/css/styles.css # theme tokens (dark/light) and base styles
assets/js/main.js     # theme toggle + fee savings calculator
assets/img/           # placeholder artwork (SVG) and favicon
netlify.toml          # Netlify config (no build step, publishes repo root)
```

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
