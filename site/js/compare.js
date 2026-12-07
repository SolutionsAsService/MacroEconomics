// Comprehensive comparison viewer. Reads data/compare.json (long-format,
// entity x indicator x year), draws SVG in the browser, no libraries.
// A year with no figure is a gap: nothing is interpolated or estimated.
(function () {
  var root = document.getElementById('compare-viewer');
  if (!root) return;
  var NS = 'http://www.w3.org/2000/svg';
  var $ = function (id) { return document.getElementById(id); };
  var status = $('cv-status'), list = $('cv-list'), chart = $('cv-chart'), table = $('cv-table');
  var add = $('cv-add'), pick = $('cv-pick'), xSel = $('cv-x'), ySel = $('cv-y'), mode = $('cv-mode');
  var data, selected = [], byCode = {}, canvas;

  function svg(tag, attrs) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  }
  function nfmt(v) {
    var a = Math.abs(v);
    if (a >= 1e12) return (v / 1e12).toFixed(1) + ' tn';
    if (a >= 1e9) return (v / 1e9).toFixed(1) + ' bn';
    if (a >= 1e6) return (v / 1e6).toFixed(1) + ' m';
    if (a >= 1000) return (v / 1000).toFixed(1) + ' k';
    if (a > 0 && a < 0.01) return v.toPrecision(2);
    return v.toLocaleString('en-US', { maximumFractionDigits: 2 });
  }
  function latest(s, code) {
    var pts = (s && s[code]) || [];
    return pts.length ? pts[pts.length - 1] : null;
  }
  function pointsFor(ind, code) { return (data.series[ind] && data.series[ind][code]) || []; }

  function chips() {
    list.textContent = '';
    selected.forEach(function (code) {
      var li = document.createElement('li');
      var span = document.createElement('span');
      span.textContent = (byCode[code] && byCode[code].name) || code;
      var b = document.createElement('button');
      b.type = 'button';
      b.textContent = '×';
      b.setAttribute('aria-label', 'Remove ' + span.textContent);
      b.addEventListener('click', function () {
        selected = selected.filter(function (c) { return c !== code; });
        chips(); draw();
      });
      li.append(span, b);
      list.append(li);
    });
  }

  function addCountry() {
    var v = pick.value.trim().toLowerCase();
    if (!data || !v) return;
    var hit = data.entities.filter(function (e) {
      return e.code.toLowerCase() === v || e.name.toLowerCase() === v;
    })[0];
    if (!hit) { status.textContent = 'No entity named ' + pick.value; return; }
    if (selected.length >= 8) { status.textContent = 'Up to eight entities at once.'; return; }
    if (selected.indexOf(hit.code) === -1) selected.push(hit.code);
    pick.value = '';
    chips(); draw();
  }

  function axes(w, h, pad, xLabel, yLabel) {
    var g = document.createDocumentFragment();
    var base = svg('line', { x1: pad, x2: w - 20, y1: h - pad, y2: h - pad, class: 'g-base' });
    var side = svg('line', { x1: pad, x2: pad, y1: 20, y2: h - pad, class: 'g-base' });
    g.append(base, side);
    var lx = svg('text', { x: w - 20, y: h - 10, 'text-anchor': 'end', class: 'lbl' });
    lx.textContent = xLabel;
    var ly = svg('text', { x: pad + 4, y: 16, class: 'lbl' });
    ly.textContent = yLabel;
    g.append(lx, ly);
    return g;
  }

  function scatter() {
    var indX = xSel.value, indY = ySel.value, w = 1000, h = 420, pad = 60;
    var metaX = data.indicators.filter(function (d) { return d.id === indX; })[0];
    var metaY = data.indicators.filter(function (d) { return d.id === indY; })[0];
    var pts = selected.map(function (c) {
      var a = latest(data.series[indX], c), b = latest(data.series[indY], c);
      return a && b ? { code: c, x: a[1], y: b[1], yearX: a[0], yearY: b[0] } : null;
    }).filter(Boolean);
    canvas = svg('svg', { viewBox: '0 0 ' + w + ' ' + h, role: 'img',
      'aria-label': 'Scatter plot of ' + (metaY ? metaY.label : indY) + ' against ' + (metaX ? metaX.label : indX) });
    canvas.append(axes(w, h, pad, metaX ? metaX.label : indX, metaY ? metaY.label : indY));
    var xs = pts.map(function (p) { return p.x; }), ys = pts.map(function (p) { return p.y; });
    var xmin = Math.min.apply(null, xs), xmax = Math.max.apply(null, xs);
    var ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
    var px = function (v) { return xmax === xmin ? w / 2 : pad + (v - xmin) / (xmax - xmin) * (w - pad - 20); };
    var py = function (v) { return ymax === ymin ? h / 2 : h - pad - (v - ymin) / (ymax - ymin) * (h - pad - 20); };
    pts.forEach(function (p) {
      canvas.append(svg('circle', { cx: px(p.x), cy: py(p.y), r: 6, class: 'g-red-dot' }));
      var t = svg('text', { x: px(p.x) + 9, y: py(p.y) - 8, class: 'val' });
      t.textContent = (byCode[p.code] && byCode[p.code].name) || p.code;
      canvas.append(t);
    });
    var head = '<tr><th scope="col">Entity</th><th scope="col">' + (metaX ? metaX.label : indX) + '</th><th scope="col">Year</th><th scope="col">' + (metaY ? metaY.label : indY) + '</th><th scope="col">Year</th></tr>';
    return { svg: canvas, table: head + pts.map(function (p) {
      return '<tr><th scope="row">' + ((byCode[p.code] && byCode[p.code].name) || p.code) + '</th><td class=num>' + nfmt(p.x) + '</td><td class=num>' + p.yearX + '</td><td class=num>' + nfmt(p.y) + '</td><td class=num>' + p.yearY + '</td></tr>';
    }).join(''), count: pts.length };
  }

  function timeline() {
    var ind = xSel.value, w = 1000, h = 420, pad = 60;
    var meta = data.indicators.filter(function (d) { return d.id === ind; })[0];
    var sets = selected.map(function (c) { return { code: c, pts: pointsFor(ind, c) }; })
      .filter(function (s) { return s.pts.length; });
    var all = sets.reduce(function (a, s) { return a.concat(s.pts); }, []);
    if (!all.length) { status.textContent = 'No figures for this combination.'; return null; }
    var y0 = Math.min.apply(null, all.map(function (p) { return p[0]; }));
    var y1 = Math.max.apply(null, all.map(function (p) { return p[0]; }));
    var vmax = Math.max.apply(null, all.map(function (p) { return p[1]; }));
    var vmin = Math.min.apply(null, all.map(function (p) { return p[1]; }));
    var px = function (y) { return y1 === y0 ? w / 2 : pad + (y - y0) / (y1 - y0) * (w - pad - 20); };
    var py = function (v) { return vmax === vmin ? h / 2 : h - pad - (v - vmin) / (vmax - vmin) * (h - pad - 20); };
    canvas = svg('svg', { viewBox: '0 0 ' + w + ' ' + h, role: 'img',
      'aria-label': 'Time series of ' + (meta ? meta.label : ind) + ' for the selected entities' });
    canvas.append(axes(w, h, pad, 'Year', meta ? meta.label : ind));
    var colours = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8'];
    sets.forEach(function (s, i) {
      // Break the line across gaps: a null year is absent from the points list.
      var segments = [], cur = [];
      s.pts.forEach(function (p, j) {
        if (j && p[0] !== s.pts[j - 1][0] + 1) { if (cur.length) segments.push(cur); cur = []; }
        cur.push(p);
      });
      if (cur.length) segments.push(cur);
      segments.forEach(function (seg) {
        var d = seg.map(function (p, j) { return (j ? 'L' : 'M') + px(p[0]).toFixed(1) + ',' + py(p[1]).toFixed(1); }).join(' ');
        canvas.append(svg('path', { d: d, fill: 'none', class: 'cv-line ' + colours[i % 8] }));
      });
      var last = s.pts[s.pts.length - 1];
      var t = svg('text', { x: px(last[0]) + 6, y: py(last[1]), class: 'val' });
      t.textContent = (byCode[s.code] && byCode[s.code].name) || s.code;
      canvas.append(t);
    });
    var head = '<tr><th scope="col">Entity</th><th scope="col">Year</th><th scope="col">' + (meta ? meta.label : ind) + '</th></tr>';
    return { svg: canvas, table: head + sets.map(function (s) {
      return s.pts.map(function (p) {
        return '<tr><th scope="row">' + ((byCode[s.code] && byCode[s.code].name) || s.code) + '</th><td class=num>' + p[0] + '</td><td class=num>' + nfmt(p[1]) + '</td></tr>';
      }).join('');
    }).join(''), count: sets.length };
  }

  function draw() {
    if (!data) return;
    var out = mode.value === 'scatter' ? scatter() : timeline();
    if (!out) return;
    chart.textContent = '';
    chart.append(out.svg);
    table.innerHTML = out.table;
    status.textContent = mode.value === 'scatter'
      ? out.count + ' entities with both indicators plotted; each uses its own latest year.'
      : out.count + ' series drawn; gaps are years with no figure.';
  }

  fetch('data/compare.json').then(function (r) { return r.json(); }).then(function (d) {
    data = d;
    d.entities.forEach(function (e) { byCode[e.code] = e; });
    var dl = $('cv-entities');
    d.entities.forEach(function (e) {
      var o = document.createElement('option');
      o.value = e.name;
      dl.append(o);
    });
    d.indicators.forEach(function (m) {
      [xSel, ySel].forEach(function (sel) {
        var o = document.createElement('option');
        o.value = m.id;
        o.textContent = m.label + ' (' + m.dataset + ')';
        sel.append(o);
      });
    });
    xSel.value = 'wdi_gdp_ppp_pc';
    ySel.value = 'atlas_hdi';
    ['USA', 'CHN', 'IND', 'DEU'].forEach(function (c) { selected.push(c); });
    chips(); draw();
    status.textContent = d.indicators.length + ' indicators across ' + d.entities.length + ' entities loaded.';
  }).catch(function () { status.textContent = 'Could not load data/compare.json.'; });

  add.addEventListener('click', addCountry);
  pick.addEventListener('keydown', function (e) { if (e.key === 'Enter') { e.preventDefault(); addCountry(); } });
  [xSel, ySel, mode].forEach(function (el) { el.addEventListener('change', draw); });
})();
