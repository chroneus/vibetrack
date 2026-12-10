// Run: node tests/test_steps.cjs
// Step alignment shared by the Images and Video tabs (web/js/steps.js).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const store = {};
const context = vm.createContext({
  window: { VT_PROJECT: 'fox' },
  localStorage: {
    getItem(k) { return k in store ? store[k] : null; },
    setItem(k, v) { store[k] = String(v); },
  },
});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../vibetrack/viewers/web/js/steps.js'), 'utf8'), context);
const plain = x => JSON.parse(JSON.stringify(x));

// Real image steps from the fox project: a 2k fine-tune logging every 500
// from 43000, and a 40k fine-tune logging every 2500 from 45000.
const crop = {}, sun = {};
for (let s = 43000; s <= 44500; s += 500) crop[s] = 'crop/' + s;
for (let s = 45000; s <= 82500; s += 2500) sun[s] = 'sun/' + s;
const byExp = { crop115: crop, sunburst186: sun };

// From start: +0 is each run's first frame, so both show at the slider start.
const tl = context.buildStepTimeline(byExp, 'start');
assert.equal(tl.mode, 'start');
assert.equal(tl.positions[0], 0);
assert.equal(tl.positions.at(-1), 37500);
assert.deepEqual(plain(tl.pick('crop115', 0)), { step: 43000, path: 'crop/43000', rel: 0, held: false });
assert.deepEqual(plain(tl.pick('sunburst186', 0)), { step: 45000, path: 'sun/45000', rel: 0, held: false });
// +1000: the run logging every 2500 keeps its +0 frame on screen.
const i1000 = tl.positions.indexOf(1000);
assert.deepEqual(plain(tl.pick('crop115', i1000)), { step: 44000, path: 'crop/44000', rel: 1000, held: false });
assert.deepEqual(plain(tl.pick('sunburst186', i1000)), { step: 45000, path: 'sun/45000', rel: 0, held: true });
// +2500: the short run has ended; the long one goes on.
const i2500 = tl.positions.indexOf(2500);
assert.deepEqual(plain(tl.pick('crop115', i2500)), { missing: 'ended', pos: 2500, lastRel: 1500 });
assert.equal(tl.pick('sunburst186', i2500).step, 47500);
assert.equal(context.stepMissingLabel(tl.pick('crop115', i2500), 'frame'), 'no frame · ended at +1500');
assert.equal(context.stepFrameLabel(tl, 'sunburst186', tl.pick('sunburst186', i1000)), 'step 45000 · +0 · held');
assert.equal(context.stepSliderLabel(tl, i2500), '+2500 / +37500');
assert.equal(tl.posOf('sunburst186', 47500), i2500);
assert.equal(tl.posOf('crop115', 44000), i1000);
// The last position both runs share is +1500.
assert.equal(tl.positions[tl.latestCommon()], 1500);
console.log('PASS: from start lines a fine-tune up with its sibling, holds and ends frames');

// Absolute: by step number, exact matches only (the pre-existing behaviour).
const abs = context.buildStepTimeline(byExp, 'absolute');
assert.equal(abs.positions[0], 43000);
assert.deepEqual(plain(abs.pick('sunburst186', 0)), { missing: 'absent', pos: 43000 });
assert.equal(abs.pick('crop115', 0).step, 43000);
assert.equal(context.stepMissingLabel(abs.pick('sunburst186', 0), 'frame'), 'no frame @ step 43000');
assert.equal(context.stepSliderLabel(abs, 0), 'Step 43000 / 82500');
// No step has frames from both runs, so latestCommon falls back to the end.
assert.equal(abs.latestCommon(), abs.positions.length - 1);
console.log('PASS: absolute mode keeps exact-step matching');

// A run that started at step 0 shows no "+N", which would repeat the step.
const zero = context.buildStepTimeline({ a: { 0: 'a0', 500: 'a500' }, b: { 40000: 'b0' } }, 'start');
assert.equal(context.stepFrameLabel(zero, 'a', zero.pick('a', 1)), 'step 500');
assert.equal(context.stepFrameLabel(zero, 'b', zero.pick('b', 0)), 'step 40000 · +0');

// The switch only matters when first steps differ.
assert.equal(context.stepAlignMatters(byExp), true);
assert.equal(context.stepAlignMatters({ a: { 0: 'x', 10: 'y' }, b: { 0: 'z' } }), false);
assert.equal(context.stepAlignMatters({ a: { 5: 'x' } }), false);

// Mode is remembered per project; anything unknown reads as "start".
assert.equal(context.stepAlignMode(), 'start');
context.setStepAlignMode('absolute');
assert.equal(store.vt_step_align_fox, 'absolute');
assert.equal(context.stepAlignMode(), 'absolute');
store.vt_step_align_fox = 'bogus';
assert.equal(context.stepAlignMode(), 'start');
console.log('PASS: labels, when the switch matters, and the remembered mode');
