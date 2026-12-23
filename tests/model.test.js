const test = require("node:test");
const assert = require("node:assert/strict");
const {loadModel} = require("../docs/basira.js");
const payload = {format:"basira-1", letters:"ابتثجحخدذرزسشصضطظعغفقكلمنهوي", temperature:1};
test("reject invalid metadata before decoding model arrays",()=>{
  for(const temperature of [0, Infinity, NaN, -1])
    assert.throws(()=>loadModel({...payload, temperature}),/temperature/);
  assert.throws(()=>loadModel({...payload, letters:"ا"}),/alphabet/);
  assert.throws(()=>loadModel({...payload,layers:[]}),/count/);
  const layers=Array(9).fill({type:"conv",weight_shape:[32,9],bias_shape:[32]});
  assert.throws(()=>loadModel({...payload,layers}),/shape/);
});
