// Run: node tests/test_logdir_info.cjs
// Settings → Project Info: one summary of where runs live (web/js/settings.js).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../vibetrack/viewers/web/js/settings.js'), 'utf8'), context);
const plain = x => JSON.parse(JSON.stringify(x));

// Project folder: every run in one parent → one editable row, as before.
assert.deepEqual(plain(context._logDirSummary([
  { name: 'a', log_dir: '/data/proj/2026-07-03_15-18-12' },
  { name: 'b', log_dir: '/data/proj/2026-07-03_17-02-50' },
])), { single: '/data/proj' });

// Central DB with each run in its own output folder (the apeira layout):
// one shared prefix instead of one "Log directory" row per run.
const out = '/samsung/projects/apeira/outputs';
const runs = ['fox_10-25', 'fox_crop115_2k_12-10', 'fox_sunburst186_40k_12-10']
  .map(n => ({ name: n, log_dir: `${out}/${n}/logs/fox` }));
assert.deepEqual(plain(context._logDirSummary(runs)), {
  common: out,
  folders: 3,
  runs: runs.map(r => ({ name: r.name, dir: r.log_dir })),
});

// Runs sharing nothing but the root, and runs without a log dir.
assert.equal(context._logDirSummary([{ name: 'a', log_dir: '/x/a/run' }, { name: 'b', log_dir: '/y/b/run' }]).common, '/');
assert.equal(context._logDirSummary([{ name: 'a', log_dir: '' }]), null);
assert.equal(context._logDirSummary([]), null);
console.log('PASS: log directories summarised as one folder or one shared prefix');
