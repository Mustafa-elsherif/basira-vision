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
    // The canvas stays transparent, so that only the ink is read and the ruling shows behind it.
    ctx.clearRect(0, 0, pad.width, pad.height);
    ctx.strokeStyle = ctx.fillStyle = "#24180f"; ctx.lineWidth = 16; ctx.lineCap = ctx.lineJoin = "round";
    say(el("p", practice ? "اكتب الحرف المطلوب على الورقة." : "ارسم حرفًا واحدًا على الورقة.", "note"));
  }

  function point(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; }
  pad.addEventListener("pointerdown", (e) => { if (!model || !e.isPrimary) return; clearTimeout(timer); drawing = true; last = point(e); pad.setPointerCapture(e.pointerId); ctx.beginPath(); ctx.arc(last[0], last[1], 8, 0, 7); ctx.fill(); });
  pad.addEventListener("pointermove", (e) => { if (!drawing || !e.isPrimary) return; const p = point(e); ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke(); last = p; });
  // Wait a moment after each stroke, because dots usually follow the body.
  pad.addEventListener("pointerup", (e) => { if (!drawing || !e.isPrimary) return; drawing = false; clearTimeout(timer); timer = setTimeout(guess, 500); });

  pad.addEventListener("pointercancel", (e) => { if (e.isPrimary) reset(); });

  function guess() {
    if (!model) return;
    const pixels = ctx.getImageData(0, 0, pad.width, pad.height).data;
    const image = new Float32Array(pad.width * pad.height);
    for (let i = 0; i < image.length; i++) image[i] = pixels[4 * i + 3] / 255; // Ink is bright, paper dark.
    const ranked = Basira.predict(model, Basira.normalize(image, pad.height, pad.width));
    if (ranked.every((r) => Math.abs(r.probability - ranked[0].probability) < 1e-6)) return reset();
    const best = ranked[0], name = NAMES[model.letters.indexOf(best.letter)];
    const percent = (p) => Math.round(p * 100).toLocaleString("ar-EG") + "٪";
    const head = el("div", "", "big guess");
    const words = el("p", (best.probability >= SURE ? "حرف " : "ربما حرف ") + name);
    words.append(el("span", "بثقة " + percent(best.probability), "sure"));
    head.append(el("b", best.letter), words);
    const lines = [head];
    if (practice) {
      if (best.letter === practice) lines.push(el("p", "أحسنت. هذا هو الحرف المطلوب.", "good"));
      else if (family(best.letter, practice)) lines.push(el("p", "قريب جدًا، فهما من عائلة واحدة. انتبه لعدد النقاط ومكانها.", "warn"));
      else lines.push(el("p", "ليس هو الحرف المطلوب. حاول مرة أخرى.", "warn"));
    } else if (best.probability < SURE) lines.push(el("p", "لست متأكدة. جرّب أن تكتب الحرف أكبر وأوضح.", "warn"));
    const bars = el("ol", "", "bars");
    bars.setAttribute("aria-label", "أول ثلاثة اختيارات");
    for (const r of ranked.slice(0, 3)) {
      const li = el("li"), bar = el("span", "", "bar"), fill = el("i");
      fill.style.width = Math.max(1, r.probability * 100) + "%";
      bar.append(fill);
      li.append(el("b", r.letter), bar, el("span", percent(r.probability)));
      bars.append(li);
    }
    lines.push(bars);
    say(...lines);
  }

  function pick() {
    practice = model.letters[Math.floor(Math.random() * model.letters.length)];
    document.getElementById("model-letter").textContent = practice;
    document.getElementById("model-name").textContent = "حرف " + NAMES[model.letters.indexOf(practice)];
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
  say(el("p", "تُفتح الكراسة…", "note"));
  fetch("model.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); })
    .then((payload) => { model = Basira.loadModel(payload); setMode(document.getElementById("mode-practice").getAttribute("aria-pressed") === "true"); })
    .catch(() => say(el("p", "تعذر تحميل النموذج. أعد تحميل الصفحة.", "warn")));
})();
