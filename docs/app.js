"use strict";
// Drawing, prediction and the practice mode. Everything stays on this device.
(function () {
  const NAMES = "ألف باء تاء ثاء جيم حاء خاء دال ذال راء زاي سين شين صاد ضاد طاء ظاء عين غين فاء قاف كاف لام ميم نون هاء واو ياء".split(" ");
  const FAMILIES = ["بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق"];
  const SURE = 0.6;
  const pad = document.getElementById("pad"), ctx = pad.getContext("2d", { willReadFrequently: true });
  const result = document.getElementById("result"), target = document.getElementById("target");
  const nextButton = document.getElementById("next");
  let model = null, drawing = false, last = null, timer = 0, practice = null;

  function el(tag, text, cls) { const n = document.createElement(tag); if (text) n.textContent = text; if (cls) n.className = cls; return n; }
  function say(...nodes) { result.replaceChildren(...nodes); }
  function family(a, b) { return a !== b && FAMILIES.some((f) => f.includes(a) && f.includes(b)); }

  function reset() {
    clearTimeout(timer); drawing = false;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, pad.width, pad.height);
    ctx.strokeStyle = "#111"; ctx.lineWidth = 16; ctx.lineCap = ctx.lineJoin = "round";
    say(el("p", practice ? "اكتب الحرف المطلوب في المربع." : "ارسم حرفا في المربع.", "others"));
  }

  function point(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; }
  pad.addEventListener("pointerdown", (e) => { if (!model || !e.isPrimary) return; clearTimeout(timer); drawing = true; last = point(e); pad.setPointerCapture(e.pointerId); ctx.beginPath(); ctx.arc(last[0], last[1], 8, 0, 7); ctx.fillStyle = "#111"; ctx.fill(); });
  pad.addEventListener("pointermove", (e) => { if (!drawing || !e.isPrimary) return; const p = point(e); ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke(); last = p; });
  // Wait a moment after each stroke, because dots usually follow the body.
  pad.addEventListener("pointerup", (e) => { if (!drawing || !e.isPrimary) return; drawing = false; clearTimeout(timer); timer = setTimeout(guess, 500); });

  pad.addEventListener("pointercancel", (e) => { if (e.isPrimary) reset(); });

  function guess() {
    if (!model) return;
    const pixels = ctx.getImageData(0, 0, pad.width, pad.height).data;
    const image = new Float32Array(pad.width * pad.height);
    for (let i = 0; i < image.length; i++) image[i] = 1 - pixels[4 * i] / 255; // Dark ink becomes bright.
    const ranked = Basira.predict(model, Basira.normalize(image, pad.height, pad.width));
    if (ranked.every((r) => Math.abs(r.probability - ranked[0].probability) < 1e-6)) return reset();
    const best = ranked[0], name = NAMES[model.letters.indexOf(best.letter)];
    const percent = (p) => Math.round(p * 100) + "٪";
    const lines = [];
    if (practice) {
      if (best.letter === practice) lines.push(el("p", "أحسنت! هذا حرف " + name + ".", "guess good"));
      else if (family(best.letter, practice)) lines.push(el("p", "قريب جدا. يبدو كأنه حرف " + name + "، فانتبه لعدد النقاط ومكانها.", "guess warn"));
      else lines.push(el("p", "يبدو كأنه حرف " + name + ". حاول مرة أخرى.", "guess warn"));
    } else {
      const head = el("p", "", "guess"); head.append(el("b", best.letter), " ", (best.probability >= SURE ? "حرف " : "ربما حرف ") + name + " (" + percent(best.probability) + ")");
      lines.push(head);
      if (best.probability < SURE) lines.push(el("p", "لست متأكدا. جرب أن تكتب الحرف أكبر وأوضح.", "warn"));
    }
    const others = ranked.slice(1, 3).filter((r) => r.probability >= 0.01);
    if (others.length) lines.push(el("p", "احتمالات أخرى: " + others.map((r) => r.letter + " " + percent(r.probability)).join("، "), "others"));
    say(...lines);
  }

  function pick() {
    practice = model.letters[Math.floor(Math.random() * model.letters.length)];
    target.replaceChildren("اكتب حرف ", el("b", practice), " (" + NAMES[model.letters.indexOf(practice)] + ")");
    reset();
  }

  function setMode(on) {
    document.getElementById("mode-free").setAttribute("aria-pressed", String(!on));
    document.getElementById("mode-practice").setAttribute("aria-pressed", String(on));
    target.hidden = nextButton.hidden = !on;
    if (!model) return;
    if (on) pick(); else { practice = null; reset(); }
  }

  document.getElementById("clear").addEventListener("click", reset);
  nextButton.addEventListener("click", pick);
  document.getElementById("mode-free").addEventListener("click", () => setMode(false));
  document.getElementById("mode-practice").addEventListener("click", () => setMode(true));

  reset();
  say(el("p", "جار تحميل النموذج…", "others"));
  fetch("model.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); })
    .then((payload) => { model = Basira.loadModel(payload); setMode(document.getElementById("mode-practice").getAttribute("aria-pressed") === "true"); })
    .catch(() => say(el("p", "تعذر تحميل النموذج. أعد تحميل الصفحة.", "warn")));
})();
