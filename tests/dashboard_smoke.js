// Executed after the generated page scripts in a temporary browser profile.
(() => {
  const all = selector => Array.from(document.querySelectorAll(selector));
  const assert = (ok, message) => { if (!ok) throw Error(message); };
  function painted(selector) {
    assert(!document.getElementById("interactive").hidden, "Dashboard fell back to static preview");
    const charts = all(selector);
    assert(charts.length, "No charts for " + selector);
    for (const canvas of charts) {
      const {width, height} = canvas;
      const pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data;
      assert(canvas.clientWidth && pixels.some((x,i) => i % 4 === 3 && x > 0), "Empty chart");
    }
  }
  function change(select, value) {
    select.value = value;
    select.dispatchEvent(new Event("change"));
  }
  function tab(name) {
    const btn = all("#pages button").find(b => b.textContent === name);
    assert(btn, "Missing " + name);
    btn.click();
  }
  try {
    assert(all("#tasks button").length, "Missing task buttons");
    for (const name of all("#tasks button").map(b => b.textContent)) {
      all("#tasks button").find(b => b.textContent === name).click();
      tab("Results");
      for (const key of Array.from(all("#results .filters select")[0].options, o => o.value)) {
        change(all("#results .filters select")[0], key);
        painted("#results canvas");
        assert(all("#results tbody tr").length, "Missing trial summaries");
      }
      tab("Training");
      for (const id of all("#run option").map(o => o.value)) {
        change(document.getElementById("run"), id);
        painted("#diagnostics canvas");
        if (all("#validation-chart canvas").length) painted("#validation-chart canvas");
      }
      tab("Checks");
      assert(all("#results tbody tr").length, "Missing diagnostics");
    }
    document.body.dataset.tested = "passed";
  } catch (error) {
    document.body.dataset.tested = error.message;
  }
})();
