// Run: node tests/test_scalar_groups.cjs
// Scalars tab: tags group on their prefix before "/", groups collapse and the
// collapsed set survives a reload (web/js/charts.js).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../vibetrack/viewers/web/js/charts.js'), 'utf8');
const store = {};
function load() {
  const context = vm.createContext({
    window: { VT_PROJECT: 'fox' },
    localStorage: {
      getItem(k) { return k in store ? store[k] : null; },
      setItem(k, v) { store[k] = String(v); },
    },
  });
  vm.runInContext(source, context);
  return context;
}
const plain = x => JSON.parse(JSON.stringify(x));

let ctx = load();
assert.deepEqual(plain(ctx._scalarGroupOf('learning_rate/D')), ['learning_rate', 'D']);
assert.deepEqual(plain(ctx._scalarGroupOf('eval/fid/val')), ['eval', 'fid/val']);
assert.deepEqual(plain(ctx._scalarGroupOf('loss')), ['', 'loss']);
assert.deepEqual(plain(ctx._scalarGroupOf('/odd')), ['', '/odd']);
assert.equal(ctx._scalarTitle('learning_rate/D'), 'D');
assert.equal(ctx._scalarTitle('loss'), 'loss');
console.log('PASS: a tag splits into group and name at the first slash');

const groups = ctx._groupScalarTags(['val/l1', 'loss', 'eval/fid', 'learning_rate/G', 'eval/fid_failed', 'acc', 'learning_rate/D']);
assert.deepEqual(plain(groups), [
  { name: '', items: ['loss', 'acc'] },
  { name: 'eval', items: ['eval/fid', 'eval/fid_failed'] },
  { name: 'learning_rate', items: ['learning_rate/G', 'learning_rate/D'] },
  { name: 'val', items: ['val/l1'] },
]);
const byTag = ctx._groupScalarTags([{ tag: 'b/x', kind: 'chart' }, { tag: 'a/y', kind: 'const' }], it => it.tag);
assert.deepEqual(plain(byTag.map(g => g.name)), ['a', 'b']);
assert.equal(ctx._scalarGroupCount([{ kind: 'chart' }, { kind: 'pr' }, { kind: 'const' }]), '2 charts · 1 constant');
assert.equal(ctx._scalarGroupCount([{ kind: 'const' }, { kind: 'const' }]), '2 constants');
console.log('PASS: ungrouped tags first, groups by name, counts');

// Collapsing persists per project and comes back after a reload.
function fakeSection(name) {
  const classes = new Set();
  const body = { innerHTML: 'charts' };
  const destroyed = [];
  return {
    dataset: { group: name },
    classList: {
      contains: c => classes.has(c),
      toggle: (c, on) => { if (on) classes.add(c); else classes.delete(c); },
    },
    querySelector: sel => (sel === '.scalar-group-body' ? body : { setAttribute() {} }),
    _charts: [{ destroy() { destroyed.push(name); } }],
    body, destroyed,
  };
}
ctx.window._charts = [];
const train = fakeSection('train');
ctx._setScalarGroupCollapsed(train, true);
assert.equal(train.classList.contains('collapsed'), true);
assert.deepEqual(plain(train.destroyed), ['train'], 'collapsing frees the group charts');
assert.equal(train.body.innerHTML, '');
assert.deepEqual(JSON.parse(store.vt_scalar_groups_collapsed_fox), ['train']);
ctx = load();
assert.equal(vm.runInContext("_collapsedGroups.has('train')", ctx), true, 'collapsed state survives a reload');
console.log('PASS: collapsed groups are remembered per project');
