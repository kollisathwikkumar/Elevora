// The loupe samples the same raster displayed by each pane. The map and its
// picking overlays stay in their original coordinate system at every zoom.
const studio = document.getElementById('surface-studio');
const grid = document.getElementById('studio-grid');
const loupe = document.getElementById('studio-loupe');
const help = document.getElementById('studio-loupe-help');
const expand = document.getElementById('studio-expand');
const slider = document.getElementById('exaggeration');
const heightValue = document.getElementById('studio-height-value');
const panes = [...studio.querySelectorAll('.map')].map(map => {
  const image = map.querySelector('img');
  const caption = map.closest('figure').querySelector('figcaption');
  const status = document.createElement('div');
  status.className = 'studio-layer-status';
  status.setAttribute('role', 'status');
  status.hidden = true;
  for (const type of ['pointerdown','pointerup','click']) {
    status.addEventListener(type, event => event.stopPropagation());
  }
  const retry = document.createElement('button');
  retry.type = 'button';
  retry.textContent = 'Retry';
  retry.className = 'studio-retry';
  retry.setAttribute('aria-label', 'Retry ' + caption.querySelector('select').getAttribute('aria-label').toLowerCase());
  retry.hidden = true;
  caption.append(retry);
  const lens = document.createElement('span');
  lens.className = 'studio-lens';
  lens.setAttribute('aria-hidden', 'true');
  lens.hidden = true;
  map.append(lens, status);
  function setStatus(state) {
    map.dataset.rasterState = state;
    status.textContent = state === 'loading' ? 'Loading layer…' : state === 'failed' ? 'Layer unavailable' : '';
    status.hidden = state === 'ready';
    retry.hidden = state !== 'failed';
    redraw();
  }
  let source = '';
  function load(url, force = false) {
    if (url === source && !force) return;
    source = url;
    setStatus('loading');
    const address = new URL(url, location.href);
    if (force) address.searchParams.set('retry', String(Date.now()));
    image.src = address.href;
  }
  image.addEventListener('load', () => setStatus('ready'));
  image.addEventListener('error', () => setStatus('failed'));
  retry.addEventListener('click', () => {
    caption.querySelector('select:not(:disabled)')?.focus({preventScroll:true});
    if (caption.querySelector('select').disabled) map.focus({preventScroll:true});
    load(source, true);
  });
  return {map, lens, image, load};
});

export function setStudioRaster(map, url) {
  panes.find(pane => pane.map === map).load(url);
}

let sceneId, size, point, mode;
let magnifying = false;
let frame = 0;

function paint() {
  frame = 0;
  if (!size) return;
  const showPoint = point && mode !== 'mesh';
  const [width, height] = size;
  grid.textContent = showPoint
    ? 'Pixel  ' + (point[0] + 1) + ', ' + (point[1] + 1)
    : width + ' × ' + height + ' px';
  for (const {map, image, lens} of panes) {
    const visible = magnifying && showPoint && map.dataset.rasterState === 'ready' && !image.hidden && image.naturalWidth && map.clientWidth;
    lens.hidden = !visible;
    if (!visible) continue;
    const w = map.clientWidth, h = map.clientHeight;
    const radius = Math.min(54, w * .25, h * .25);
    const x = (point[0] + .5) / width * w;
    const y = (point[1] + .5) / height * h;
    const centre = (value, bound) => Math.max(radius, Math.min(bound - radius, value));
    lens.style.width = lens.style.height = 2 * radius + 'px';
    lens.style.left = (centre(x, w) - radius) + 'px';
    lens.style.top = (centre(y, h) - radius) + 'px';
    lens.style.backgroundImage = 'url("' + image.currentSrc + '")';
    lens.style.backgroundSize = (w * 3) + 'px ' + (h * 3) + 'px';
    lens.style.backgroundPosition = (radius - 3 * x) + 'px ' + (radius - 3 * y) + 'px';
  }
}

function redraw() {
  if (!frame) frame = requestAnimationFrame(paint);
}

function setLoupe(enabled) {
  magnifying = enabled;
  loupe.setAttribute('aria-pressed', String(enabled));
  help.hidden = !enabled || mode === 'mesh';
  if (size && enabled && !point) point = size.map(n => Math.floor(n / 2));
  if (!enabled) point = null;
  redraw();
}

loupe.addEventListener('click', () => setLoupe(!magnifying));
loupe.addEventListener('keydown', event => {
  if (!magnifying || !size) return;
  const delta = {ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1]}[event.key];
  if (event.key === 'Home') point = size.map(n => Math.floor(n / 2));
  else if (delta) point = point.map((p, i) => Math.max(0, Math.min(size[i] - 1, p + delta[i] * (event.shiftKey ? 10 : 1))));
  else return;
  event.preventDefault();
  redraw();
});

const observer = new ResizeObserver(redraw);
for (const {map} of panes) {
  observer.observe(map);
  function track(event) {
    if (!size) return;
    const box = map.getBoundingClientRect();
    if (!box.width || !box.height) return;
    point = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height]
      .map((v, i) => Math.max(0, Math.min(size[i] - 1, Math.floor(v * size[i]))));
    redraw();
  }
  map.addEventListener('pointermove', event => { if (event.pointerType !== 'touch') track(event); });
  map.addEventListener('pointerdown', track);
  map.addEventListener('click', event => { if (event.detail && event.pointerType !== 'touch') track(event); });
  map.addEventListener('pointerleave', () => { if (!magnifying) { point = null; redraw(); } });
}

function updateExpand() {
  const expanded = document.fullscreenElement === studio || studio.classList.contains('studio-wide');
  expand.setAttribute('aria-pressed', String(expanded));
  expand.setAttribute('aria-label', expanded ? 'Restore surface viewer size' : 'Expand surface viewer');
  expand.querySelector('span').textContent = expanded ? 'Restore' : 'Expand';
  redraw();
}

expand.addEventListener('click', async () => {
  if (document.fullscreenElement === studio) {
    await document.exitFullscreen();
  } else if (document.fullscreenEnabled && studio.requestFullscreen && !studio.classList.contains('studio-wide')) {
    try { await studio.requestFullscreen(); }
    catch { studio.classList.add('studio-wide'); }
  } else {
    studio.classList.toggle('studio-wide');
  }
  updateExpand();
});
document.addEventListener('fullscreenchange', updateExpand);
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || !studio.classList.contains('studio-wide')) return;
  studio.classList.remove('studio-wide');
  updateExpand();
});
slider.addEventListener('input', () => { heightValue.value = Number(slider.value).toFixed(1) + '×'; });

export function updateViewerStudio(scene, nextMode) {
  if (scene.id !== sceneId) {
    sceneId = scene.id;
    point = null;
    setLoupe(false);
    studio.classList.remove('studio-wide');
    updateExpand();
  }
  size = scene.measurements.working_size;
  mode = nextMode;
  studio.dataset.surfaceMode = mode;
  document.getElementById('studio-map-tools').hidden = mode === 'mesh';
  help.hidden = !magnifying || mode === 'mesh';
  redraw();
}
