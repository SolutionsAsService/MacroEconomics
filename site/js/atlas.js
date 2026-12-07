// Filter the atlas list as you type; the page stays usable without JavaScript.
(function () {
  var box = document.getElementById('atlas-q');
  if (!box) return;
  var cards = Array.prototype.slice.call(document.querySelectorAll('[data-atlas-item]'));
  var status = document.getElementById('atlas-count');
  box.addEventListener('input', function () {
    var q = box.value.trim().toLowerCase(), n = 0;
    cards.forEach(function (c) {
      var hit = !q || (c.getAttribute('data-atlas-item') || '').indexOf(q) !== -1;
      c.hidden = !hit;
      if (hit) n++;
    });
    if (status) status.textContent = n + ' of ' + cards.length + ' pages';
  });
})();
