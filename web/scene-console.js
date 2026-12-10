const tabs = [...document.querySelectorAll('.console-tabs [role=tab]')];

function showTab(tab, focus = false) {
  for (const item of tabs) {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected));
    item.tabIndex = selected ? 0 : -1;
    document.getElementById(item.getAttribute('aria-controls')).hidden = !selected;
  }
  if (focus) tab.focus();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => showTab(tab));
  tab.addEventListener('keydown', event => {
    const next = {ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: tabs.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    showTab(tabs[(next + tabs.length) % tabs.length], true);
  });
}
document.getElementById('scene-downloads').addEventListener('click', () => {
  const tab = document.getElementById('tab-files');
  showTab(tab, true);
  tab.closest('aside').scrollIntoView({block:'nearest'});
});

export function showPointTools() {
  showTab(document.getElementById('tab-readings'));
}

const pinTools = document.getElementById('pin-tools');
const pinButton = document.getElementById('pin-point');
const clearButton = document.getElementById('unpin-point');
const result = document.getElementById('pin-result');
const mobileReading = document.getElementById('mobile-reading');
const inspector = document.querySelector('aside.scene-console');
const viewer = document.querySelector('.surface-studio');
const readingVisibility = new IntersectionObserver(entries => {
  for (const entry of entries) {
    mobileReading.classList.toggle(entry.target === viewer ? 'near-viewer' : 'near-tools', entry.isIntersecting);
  }
});
readingVisibility.observe(document.getElementById('point-reading'));
readingVisibility.observe(viewer);
mobileReading.addEventListener('click', () => {
  showTab(document.getElementById('tab-readings'), true);
  inspector.scrollIntoView({block:'start'});
});
let current;
let pinned;

function renderPin() {
  pinTools.hidden = !current && !pinned;
  pinButton.disabled = !current;
  pinButton.textContent = pinned ? 'Replace pin' : 'Pin reading';
  clearButton.hidden = !pinned;
  result.textContent = '';
  if (!pinned) return;
  const value = sample => sample.value.toFixed(sample.digits) + sample.unit;
  const atPin = 'Pinned ' + pinned.label + ' at (' + pinned.x + ', ' + pinned.y + '): ' + value(pinned) + '.';
  if (!current || (current.x === pinned.x && current.y === pinned.y)) {
    result.textContent = atPin + ' Select another pixel to compare.';
    return;
  }
  if (current.label !== pinned.label) {
    result.textContent = atPin + ' This pixel has no comparable reading.';
    return;
  }
  const difference = Number((current.value - pinned.value).toFixed(pinned.digits));
  result.textContent = atPin + ' Current minus pinned: ' + (difference > 0 ? '+' : '') +
    difference.toFixed(pinned.digits) + pinned.unit + '.';
}

pinButton.addEventListener('click', () => { if (current) pinned = current; renderPin(); });
clearButton.addEventListener('click', () => { pinned = null; renderPin(); if (current) pinButton.focus(); });

export function resetConsole() {
  pinned = null;
  current = null;
  mobileReading.hidden = true;
  renderPin();
  showPointTools();
}

export function updatePointSample(reading, x, y) {
  current = null;
  if (reading) {
    const field = reading.metric ? 'elevation' : Number.isFinite(reading.rgb_surface_height_m) ? 'rgb_surface_height_m' : 'depth_rank';
    const value = reading[field];
    if (Number.isFinite(value)) {
      const rank = field === 'depth_rank';
      const label = {elevation:'surface elevation', rgb_surface_height_m:'RGB surface height', depth_rank:'depth rank'}[field];
      current = {value, x, y, label, digits:rank ? 3 : 2, unit:rank ? '' : ' m'};
    }
  }
  mobileReading.hidden = !current;
  if (current) {
    document.getElementById('mobile-reading-location').textContent = 'Pixel ' + x + ', ' + y;
    document.getElementById('mobile-reading-value').textContent = current.label + ' · ' + current.value.toFixed(current.digits) + current.unit;
  }
  renderPin();
}

export function showSceneStats(scene) {
  const {ground, metric, audit, measurements} = scene;
  const value = n => Number.isFinite(n) ? n.toFixed(2) : 'Unavailable';
  const size = measurements.working_size.join(' × ');
  const missingGround = ground || scene.groundError ? 'Unavailable' : 'Pending';
  const summary = metric ? [
    ['Reconstructed contrast', value(audit.base.contrast), 'm'],
    ['Alternative contrast', audit.alternative ? value(audit.alternative.contrast) : 'Infeasible', audit.alternative ? 'm' : ''],
    ['Added terrain roughness', audit.status === 'infeasible' ? '∞' : value(audit.margin), 'm'],
  ] : [
    ['Working grid', size, 'px'],
    ['Building outlines', ground?.roof_count?.toLocaleString() ?? missingGround, ''],
    scene.depth_model.variant === 'fused' ?
      ['Median roof estimate', ground?.roof_heights_m?.count ? value(ground.roof_heights_m.median) : missingGround, ground?.roof_heights_m?.count ? 'm' : ''] :
      ['Depth rank', 'Relative', ''],
  ];
  document.getElementById('scene-stats').replaceChildren(...summary.map(([label, number, unit]) => {
    const box = document.createElement('div');
    const title = document.createElement('dt');
    title.textContent = label;
    const reading = document.createElement('dd');
    reading.textContent = number;
    if (unit) {
      const suffix = document.createElement('small');
      suffix.textContent = ' ' + unit;
      reading.append(suffix);
    }
    box.append(title, reading);
    return box;
  }));
}
