// steps.js — lines media steps up across runs for the Images and Video tabs.
// Exposes: stepAlignMode, setStepAlignMode, stepAlignMatters,
// buildStepTimeline, stepSliderLabel, stepFrameLabel, stepMissingLabel,
// renderStepAlignToggle.
//
// Two modes:
//   'start'    — +0 is each run's first logged step of the tag, so a run
//                resumed or fine-tuned from step 45000 shows its first frame
//                next to another run's step 0. A run shows its latest frame
//                at or before the position ("held") and "ended" past its
//                last one.
//   'absolute' — runs line up by logged step number; a run without a frame
//                at exactly that step shows nothing.

function _stepAlignKey() {
  return 'vt_step_align_' + ((typeof window !== 'undefined' && window.VT_PROJECT) || '');
}

function stepAlignMode() {
  try { return localStorage.getItem(_stepAlignKey()) === 'absolute' ? 'absolute' : 'start'; } catch (e) { return 'start'; }
}

function setStepAlignMode(mode) {
  try { localStorage.setItem(_stepAlignKey(), mode === 'absolute' ? 'absolute' : 'start'); } catch (e) {}
}

// { exp: { step: path } } -> { exp: [sorted numeric steps] }
function _stepLists(byExp) {
  const lists = {};
  Object.keys(byExp).forEach(exp => {
    lists[exp] = Object.keys(byExp[exp]).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  });
  return lists;
}

// True when the runs' first steps differ, i.e. the two modes disagree.
function stepAlignMatters(byExp) {
  const firsts = Object.values(_stepLists(byExp)).filter(l => l.length).map(l => l[0]);
  return new Set(firsts).size > 1;
}

function buildStepTimeline(byExp, mode) {
  const lists = _stepLists(byExp);
  const exps = Object.keys(lists).filter(e => lists[e].length);
  const rel = mode !== 'absolute';
  const first = {};
  exps.forEach(e => { first[e] = lists[e][0]; });
  const posSet = new Set();
  exps.forEach(e => lists[e].forEach(s => posSet.add(rel ? s - first[e] : s)));
  const positions = [...posSet].sort((a, b) => a - b);

  // -> { step, path, rel, held } or { missing: 'ended' | 'absent', pos, lastRel }
  function pick(exp, i) {
    const steps = lists[exp] || [];
    const pos = positions[i];
    if (!steps.length || pos === undefined) return { missing: 'absent', pos };
    if (!rel) {
      if (byExp[exp][pos] === undefined) return { missing: 'absent', pos };
      return { step: pos, path: byExp[exp][pos], rel: pos - first[exp], held: false };
    }
    const lastRel = steps[steps.length - 1] - first[exp];
    if (pos > lastRel) return { missing: 'ended', pos, lastRel };
    let lo = 0, hi = steps.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (steps[mid] - first[exp] <= pos) lo = mid; else hi = mid - 1;
    }
    const step = steps[lo];
    return { step, path: byExp[exp][step], rel: step - first[exp], held: step - first[exp] !== pos };
  }

  function posOf(exp, step) {
    if (!(exp in first)) return -1;
    return positions.indexOf(rel ? step - first[exp] : step);
  }

  // Last position where every run shows a frame; the last position if none.
  function latestCommon() {
    for (let i = positions.length - 1; i >= 0; i--) {
      if (exps.every(e => !pick(e, i).missing)) return i;
    }
    return positions.length - 1;
  }

  return { mode: rel ? 'start' : 'absolute', positions, first, exps, pick, posOf, latestCommon };
}

// "+2500 / +37500" from start, "Step 47500 / 82500" absolute.
function stepSliderLabel(tl, i) {
  const pos = tl.positions[i], last = tl.positions[tl.positions.length - 1];
  return tl.mode === 'start' ? `+${pos} / +${last}` : `Step ${pos} / ${last}`;
}

// "step 47500 · +2500" (+ " · held"); the "+N" part only when the run did
// not start at step 0, where it would repeat the step.
function stepFrameLabel(tl, exp, r) {
  let s = 'step ' + r.step;
  if (tl.first[exp]) s += ' · +' + r.rel;
  if (r.held) s += ' · held';
  return s;
}

function stepMissingLabel(r, noun) {
  return r.missing === 'ended' ? `no ${noun} · ended at +${r.lastRel}` : `no ${noun} @ step ${r.pos}`;
}

// Fills a slot with the "Steps: From start | Absolute" switch, or hides it
// when no tag in that tab would look different between the modes.
function renderStepAlignToggle(slotId, visible) {
  const slot = document.getElementById(slotId);
  if (!slot) return;
  slot.innerHTML = '';
  slot.style.display = visible ? '' : 'none';
  if (!visible) return;
  const wrap = document.createElement('span');
  wrap.className = 'step-align';
  const lbl = document.createElement('span');
  lbl.className = 'step-align-label';
  lbl.textContent = 'Steps';
  wrap.appendChild(lbl);
  [
    ['start', 'From start', "Line runs up on their first frame: +0 is each run's first logged step"],
    ['absolute', 'Absolute', 'Line runs up by logged step number'],
  ].forEach(([mode, text, title]) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.title = title;
    b.classList.toggle('active', stepAlignMode() === mode);
    b.addEventListener('click', () => {
      if (stepAlignMode() === mode) return;
      setStepAlignMode(mode);
      // The mode is part of both grids' signatures, so they rebuild.
      buildImages();
      buildVideo();
    });
    wrap.appendChild(b);
  });
  slot.appendChild(wrap);
}
