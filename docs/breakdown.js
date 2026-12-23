"use strict";
const picker = document.querySelector("#letter-picker");
const report = document.querySelector("#breakdown");
fetch("letters.json").then(r => {
  if (!r.ok) throw Error();
  return r.json();
}).then(rows => {
  for (const row of rows) {
    const option = document.createElement("option");
    option.textContent = row.letter + " · " + row.name;
    picker.append(option);
  }
  function render() {
    const row = rows[picker.selectedIndex];
    report.textContent = "من " + row.count + " صورة لحرف " + row.name +
      "، تعرّف النموذج عليه من أول اختيار في " + row.correct +
      " صورة، وظهر ضمن أفضل ثلاثة اختيارات في " + row.top3 + " صورة.";
    if (row.confused_with) report.append(" أكثر حرف التبس به هو «" +
      row.confused_with + "» في " + row.confusion_count + " من الصور.");
  }
  picker.onchange = render;
  picker.disabled = false;
  render();
}).catch(() => { report.textContent = "تعذّر تحميل نتائج الاختبار."; });
