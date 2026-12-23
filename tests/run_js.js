// Reads a JSON job on standard input and prints the browser code's answer.
const fs = require("fs");
const Basira = require("../docs/basira.js");
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
if (job.image) out.normalized = Array.from(Basira.normalize(Float32Array.from(job.image), job.h, job.w));
if (job.model) {
  const model = Basira.loadModel(JSON.parse(fs.readFileSync(job.model, "utf8")));
  out.scores = job.inputs.map((x) => Array.from(Basira.scores(model, Float32Array.from(x))));
  const started = process.hrtime.bigint();
  for (let i = 0; i < 20; i++) Basira.scores(model, Float32Array.from(job.inputs[0]));
  out.milliseconds = Number(process.hrtime.bigint() - started) / 20e6;
}
process.stdout.write(JSON.stringify(out));
