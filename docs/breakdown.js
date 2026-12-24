"use strict";
// The 28 letters as the network read them on the test scans, each coloured by how often it was right.
const grid = document.querySelector("#grid");
const report = document.querySelector("#breakdown");
const n = (x) => x.toLocaleString("ar-EG");
const percent = (a, b) => n(Math.round((100 * a) / b)) + "٪";
fetch("letters.json").then((r) => {
  if (!r.ok) throw Error();
  return r.json();
}).then((rows) => {
  const show = (i) => {
    const row = rows[i];
    for (const [j, b] of [...grid.children].entries()) b.setAttribute("aria-pressed", String(i === j));
    report.textContent = "من " + n(row.count) + " صورة لحرف " + row.name + "، قرأته الشبكة من أول اختيار في " + n(row.correct) +
      " صورة، وكان بين أول ثلاثة اختيارات في " + n(row.top3) + ".";
    if (row.confused_with) report.append(" وأكثر ما التبس به حرف «" + row.confused_with + "»، في " + n(row.confusion_count) + " منها.");
  };
  for (const [i, row] of rows.entries()) {
    const b = document.createElement("button");
    b.type = "button";
    const share = row.correct / row.count;
    // From the colour of paper to the colour of the ruling: the lower, the redder.
    const miss = Math.min(1, (1 - share) * 12);
    b.style.background = `color-mix(in oklab, #a4432a ${Math.round(miss * 70)}%, #efe3c8)`;
    if (miss > 0.6) b.style.color = "#fff8ec";
    const letter = document.createElement("b");
    letter.textContent = row.letter;
    const score = document.createElement("span");
    score.textContent = percent(row.correct, row.count);
    b.append(letter, score);
    b.setAttribute("aria-label", "حرف " + row.name + "، " + percent(row.correct, row.count));
    b.onclick = () => show(i);
    grid.append(b);
  }
  const worst = rows.reduce((w, r, i) => (r.correct / r.count < rows[w].correct / rows[w].count ? i : w), 0);
  show(worst);
}).catch(() => {
  report.textContent = "تعذّر تحميل نتائج الاختبار.";
});
