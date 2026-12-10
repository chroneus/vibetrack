// Run: node tests/test_hparams_sort.cjs
// HParams table: newest run first by default, best result still marked.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const store = {};
const context = vm.createContext({
  localStorage: { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } },
});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../vibetrack/viewers/web/js/hparams.js'), 'utf8'), context);

const run = (name, startedAt, fid) => ({
  name,
  hparams: { lr: 1e-4 },
  scalars: { 'eval/fid': { steps: [100], values: [fid] } },
  run: startedAt === null ? { status: 'unknown' } : { started_at: startedAt },
});
const data = [
  run('old', 1792938615, 18.5),
  run('newest', 1796917241, 24.9),
  run('no_date', null, 30.0),
  run('middle', 1796855591, 19.9),
];
const names = rows => rows.map(r => r.run.name).join(',');

const byDate = context.buildHParamRows(data, 'eval/fid', 'min', 'date');
assert.equal(names(byDate), 'newest,middle,old,no_date', 'newest first, runs without a date last');
assert.equal(context._hpBestRow(byDate, 'min').run.name, 'old', 'best result is found in any order');

const byResult = context.buildHParamRows(data, 'eval/fid', 'min');
assert.equal(names(byResult), 'old,middle,newest,no_date', 'ranking by result is unchanged');

assert.equal(context._hpStartedAt(data[2]), null);
assert.match(context._hpFormatDate(1796917241), /^\d{4}-\d\d-\d\d \d\d:\d\d$/);
assert.equal(context._hpFormatDate(null), '');
// Direction: lower is better for losses and distance metrics, else higher.
for (const tag of ['train/loss', 'eval/fid_val_2048', 'val/lpips', 'eval/kid', 'mse', 'val_fid']) {
  assert.equal(context._defaultObjective(tag), 'min', tag);
}
for (const tag of ['eval/psnr', 'eval/ssim', 'acc', 'eval/fidelity', 'learning_rate/G']) {
  assert.equal(context._defaultObjective(tag), 'max', tag);
}
// The arrow's choice is remembered per tag; going back to the default forgets it.
assert.equal(context._hpObjectiveFor('eval/psnr'), 'max');
context._hpSetObjective('eval/psnr', 'min');
assert.equal(context._hpObjectiveFor('eval/psnr'), 'min');
assert.equal(context._hpObjectiveFor('eval/fid'), 'min', 'other tags keep their default');
context._hpSetObjective('eval/psnr', 'max');
assert.equal(store.vt_hp_objective_, '{}');

console.log('PASS: hparams rows sort by start date, newest first; best result kept; direction arrow remembered');
