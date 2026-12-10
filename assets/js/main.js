(function () {
  var page = document.getElementById('page');

  // Theme toggle (dark by default, remembered per visitor)
  var toggle = document.getElementById('theme-toggle');
  if (!page || !toggle) return;
  function applyTheme(theme) {
    page.className = theme === 'light' ? 'hb-light' : 'hb-dark';
    toggle.setAttribute('aria-label', theme === 'light' ? 'Switch to dark theme' : 'Switch to light theme');
  }
  var saved = null;
  try { saved = localStorage.getItem('hb-theme'); } catch (e) {}
  applyTheme(saved || 'dark');
  toggle.addEventListener('click', function () {
    var next = page.className === 'hb-light' ? 'dark' : 'light';
    applyTheme(next);
    try { localStorage.setItem('hb-theme', next); } catch (e) {}
  });

  // Fee savings calculator
  var $ = function (id) { return document.getElementById(id); };
  var price = $('calc-price'), orders = $('calc-orders'), ship = $('calc-ship'), offsite = $('calc-offsite'), adsBtn = $('calc-ads');
  if (!price || !orders || !ship || !offsite || !adsBtn) return; // page has no calculator
  var ads = true;
  var fmt = function (n) { return '$' + Math.round(n).toLocaleString('en-US'); };

  function update() {
    var p = Number(price.value), o = Number(orders.value), s = Number(ship.value), off = Number(offsite.value);
    var gross = p + s;
    var etsyPer = 0.20 + gross * 0.065 + gross * 0.03 + 0.25 + gross * 0.15 * (off / 100);
    var headiePer = p * 0.05;
    var etsyMo = etsyPer * o + (ads ? 50 : 0);
    var headieMo = headiePer * o;
    var annual = Math.max(0, (etsyMo - headieMo) * 12);
    var max = Math.max(etsyMo, headieMo, 1);

    $('calc-price-out').textContent = fmt(p);
    $('calc-orders-out').textContent = o;
    $('calc-ship-out').textContent = fmt(s);
    $('calc-offsite-out').textContent = off + '%';
    $('calc-annual').textContent = fmt(annual);
    $('calc-etsy').textContent = fmt(etsyMo);
    $('calc-headie').textContent = fmt(headieMo);
    $('calc-etsy-bar').style.width = Math.round(etsyMo / max * 100) + '%';
    $('calc-headie-bar').style.width = Math.round(headieMo / max * 100) + '%';

    adsBtn.setAttribute('aria-pressed', ads ? 'true' : 'false');
    adsBtn.textContent = ads ? 'Yes' : 'No';
    adsBtn.style.background = ads ? '#B026FF' : 'transparent';
    adsBtn.style.color = ads ? '#FFFFFF' : 'inherit';
  }

  [price, orders, ship, offsite].forEach(function (el) { el.addEventListener('input', update); });
  adsBtn.addEventListener('click', function () { ads = !ads; update(); });
  update();
})();
