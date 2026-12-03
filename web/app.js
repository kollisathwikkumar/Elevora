import { mountGlobe } from './globe.js';
import { mountGeneratingOrb } from './generating-orb.js';
import { mountAnimatedFooter } from './animated-footer.js';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const labels = {
  rgb: 'Orthophoto', rank: 'Depth rank', base: 'Reconstruction', alternative: 'Alternative surface',
  difference: 'Alternative − reconstruction', coarse: 'Coarse footprints',
  'canopy-preview': 'Canopy-reduced preview', 'canopy-mask': 'Detected canopy',
  'above-ground': 'Above local ground',
};
const maps = [$('#left-map'), $('#right-map')];
const state = {scene:null, mode:'compare', pair:null, picking:false, cursor:[14,14],
  layers:['base','alternative'], mesh:null, meshLayer:null, meshAbort:null, renderIndex:0, pending:false};

function message(node, value = '', isError = false) {
  node.textContent = value;
  node.classList.toggle('error', isError);
}

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error?.name === 'TypeError') {
      throw new Error(
        location.protocol === 'file:'
          ? 'Open Elevora through the local server URL rather than a file:// path.'
          : 'Could not reach the Elevora server. Check that the local server is running and retry.'
      );
    }
    throw error;
  }
  if (response.ok) return response.json();
  const info = await response.json().catch(() => ({}));
  throw new Error(info.error || `Request failed (${response.status}).`);
}
const post = (path, data) => api(path, data === undefined ? {method:'POST'} :
  {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
const sceneUrl = () => `/api/scene/${state.scene.id}`;
const formatted = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const metres = (value) => Number.isFinite(value) ? `${formatted(value)} m` : '—';
const residual = (value) => Number.isFinite(value) ? `${value.toExponential(2)} m` : '—';
const percent = (value) => `${formatted(value*100,1)}%`;
const pairSame = (first, second) => JSON.stringify(first) === JSON.stringify(second);
const text = (id, value) => { $(id).textContent = value; };

function replaceOptions(select, options, active) {
  select.replaceChildren(...options.map(([key, label]) => new Option(label, key)));
  if (options.some(([key]) => key === active)) select.value = active;
}

const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const smoothstep = (edge0, edge1, x) => {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
};

function updateTopbar() {
  const hero = $('#hero');
  const band = $('#scroll-globe');
  const light = hero.hidden;
  const darkSolid = !hero.hidden && band && !band.hidden && band.getBoundingClientRect().top <= 72;
  $('#topbar').classList.toggle('is-light', light);
  $('#topbar').classList.toggle('is-dark-solid', darkSolid);
}

const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let horizonRaf = 0;
let horizonPhase = 0;

function setHorizonActive(active) {
  const bg = $('#horizon-bg');
  const dome = $('#horizon-dome');
  if (!bg || !dome) return;
  cancelAnimationFrame(horizonRaf);
  horizonRaf = 0;
  if (!active) {
    bg.classList.remove('is-entering');
    bg.hidden = true;
    return;
  }
  const wasHidden = bg.hidden;
  bg.hidden = false;
  if (wasHidden) {
    bg.classList.remove('is-entering');
    void bg.offsetWidth;
  }
  requestAnimationFrame(() => bg.classList.add('is-entering'));
  if (reducedMotionQuery.matches) return;

  const tick = () => {
    horizonPhase += 0.016;
    const breath = (Math.sin(horizonPhase) + 1) * 0.5;
    const drift = Math.sin(horizonPhase * 0.65);
    dome.style.setProperty('--hz-lift', `${(breath * 14).toFixed(2)}px`);
    dome.style.setProperty('--hz-scale', (1 + breath * 0.008).toFixed(5));
    dome.style.setProperty('--hz-breath', breath.toFixed(4));
    dome.style.setProperty('--hz-x', `${(drift * 0.35).toFixed(3)}%`);
    horizonRaf = requestAnimationFrame(tick);
  };
  horizonRaf = requestAnimationFrame(tick);
}

function changePage(page) {
  const isLanding = page === 'landing';
  $('#hero').hidden = !isLanding;
  $('#scroll-globe').hidden = !isLanding;
  if (landingFooter) landingFooter.hidden = !isLanding;
  for (const name of ['workspace', 'research']) $(`#${name}`).hidden = name !== page;
  $$('[data-page]').forEach((item) => item.classList.toggle('nav-selected', item.dataset.page === page));
  if (page !== 'workspace') state.meshAbort?.abort();
  state.mesh?.visible(page === 'workspace' && state.mode === 'mesh');
  setHorizonActive(!isLanding);
  footerWave?.sync();
  window.scrollTo({top: 0, behavior: 'auto'});
  updateTopbar();
  updateScrollGlobe();
}

window.addEventListener('scroll', updateTopbar, {passive: true});
window.addEventListener('resize', updateTopbar, {passive: true});
updateTopbar();

const GLOBE_POSITIONS = [
  {top: 50, left: 75, scale: 1.4, opacity: 0.9},
  {top: 25, left: 50, scale: 0.9, opacity: 0.85},
  {top: 15, left: 90, scale: 2.0, opacity: 0.85},
  {top: 50, left: 50, scale: 1.8, opacity: 0.35},
];
const sgSections = $$('.sg-section');
const sgDotItems = $$('.sg-dot-item');
const sgDots = $$('.sg-dot');
const landingFooter = $('#landing-footer');
const footerWave = landingFooter ? mountAnimatedFooter(landingFooter, {barCount: 23}) : null;
const globe = mountGlobe($('#sg-globe-host'));
let sgActiveIndex = -1;
let sgLabelTimer = 0;
let sgLastY = window.scrollY;
let sgRaf = 0;

function showActiveDotLabel(index) {
  clearTimeout(sgLabelTimer);
  sgDotItems.forEach((item, i) => item.classList.toggle('show-label', i === index));
  sgLabelTimer = setTimeout(() => {
    sgDotItems.forEach((item) => item.classList.remove('show-label'));
  }, 1800);
}

function updateScrollGlobe() {
  const hero = $('#hero');
  const band = $('#scroll-globe');
  const stage = $('#sg-globe-stage');
  const host = $('#sg-globe-host');
  const progressBar = $('#sg-progress');
  const dotsWrap = $('#sg-dots');
  if (!band || band.hidden) {
    stage?.style.setProperty('--sg-stage-opacity', '0');
    progressBar?.classList.remove('is-active');
    dotsWrap?.classList.remove('is-active');
    globe.setVisible(false);
    return;
  }

  const vh = window.innerHeight || 1;
  const heroH = Math.max(1, hero.offsetHeight || vh);
  const heroP = clamp(window.scrollY / heroH, 0, 1);
  hero.style.setProperty('--hero-p', heroP.toFixed(4));
  hero.style.visibility = heroP >= 0.995 ? 'hidden' : 'visible';

  const rect = band.getBoundingClientRect();
  const enterFrac = (vh - rect.top) / vh;
  const enter = smoothstep(0.14, 0.72, enterFrac);
  const exit = smoothstep(0.12, 0.52, rect.bottom / vh);
  const stageOpacity = enter * exit;
  const active = stageOpacity > 0.02;
  const uiActive = rect.top <= 100 && rect.bottom > vh * 0.45;

  stage.style.setProperty('--sg-stage-opacity', stageOpacity.toFixed(4));
  host.style.setProperty('--sg-enter-scale', (0.88 + 0.12 * enter).toFixed(4));
  host.style.setProperty('--sg-enter-y', `${((1 - enter) * 32).toFixed(2)}px`);
  progressBar.classList.toggle('is-active', uiActive);
  dotsWrap.classList.toggle('is-active', uiActive);
  globe.setVisible(active);

  const scrollable = Math.max(1, band.offsetHeight - vh);
  const progress = clamp(-rect.top / scrollable, 0, 1);
  $('#sg-progress-fill').style.transform = `scaleX(${progress})`;

  const center = vh / 2;
  let nearest = 0;
  let minDist = Infinity;
  sgSections.forEach((sec, idx) => {
    const sRect = sec.getBoundingClientRect();
    const secCenter = sRect.top + sRect.height / 2;
    const secP = clamp((secCenter - center) / vh, -1, 1);
    sec.style.setProperty('--sec-p', secP.toFixed(4));
    const dist = Math.abs(secCenter - center);
    if (dist < minDist) {
      minDist = dist;
      nearest = idx;
    }
  });

  const pos = GLOBE_POSITIONS[nearest];
  const mover = $('#sg-globe-mover');
  mover.style.transform = `translate3d(${pos.left}vw, ${pos.top}vh, 0) translate3d(-50%, -50%, 0) scale3d(${pos.scale}, ${pos.scale}, 1)`;
  mover.style.opacity = String(pos.opacity);

  if (nearest !== sgActiveIndex) {
    sgActiveIndex = nearest;
    sgDots.forEach((dot, i) => dot.classList.toggle('is-active', i === nearest));
    if (uiActive) showActiveDotLabel(nearest);
  }
}

window.addEventListener('scroll', () => {
  const dy = window.scrollY - sgLastY;
  sgLastY = window.scrollY;
  globe.nudge(dy);
  if (!sgRaf) {
    sgRaf = requestAnimationFrame(() => {
      updateScrollGlobe();
      sgRaf = 0;
    });
  }
}, {passive: true});
window.addEventListener('resize', updateScrollGlobe, {passive: true});

const revealObserver = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (entry.isIntersecting) entry.target.classList.add('is-revealed');
  }
}, {threshold: 0.08, rootMargin: '0px 0px -4% 0px'});
sgSections.forEach((sec) => revealObserver.observe(sec));

sgDots.forEach((dot) => {
  dot.addEventListener('click', () => {
    const idx = Number(dot.dataset.sgTarget);
    sgSections[idx]?.scrollIntoView({behavior: 'smooth', block: 'center'});
  });
});

$$('[data-sg-action]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.sgAction;
    if (target === 'research') changePage('research');
    else {
      changePage('workspace');
      $('#import-panel').hidden = false;
    }
  });
});

$$('[data-footer-page]').forEach((link) => {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    const target = link.dataset.footerPage;
    changePage(target);
    if (target === 'workspace' && !state.scene) $('#import-panel').hidden = false;
  });
});

$$('[data-footer-section]').forEach((link) => {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    const idx = Number(link.dataset.footerSection);
    sgSections[idx]?.scrollIntoView({
      behavior: reducedMotionQuery.matches ? 'auto' : 'smooth',
      block: 'center',
    });
  });
});

updateScrollGlobe();

function newScene(scene) {
  state.scene = scene;
  $('#import-panel').hidden = true;
  const results = $('#scene-results');
  results.hidden = false;
  results.classList.remove('is-reconstructing', 'is-entering');
  void results.offsetWidth;
  if (!reducedMotionQuery.matches) {
    results.classList.add('is-entering');
    results.addEventListener('animationend', () => results.classList.remove('is-entering'), {once: true});
  }
  state.pair = scene.audit?.pair || null;
  state.mode = 'compare';
  state.layers = scene.metric ? ['base','alternative'] : ['rgb','rank'];
  state.meshLayer = 'above-ground';
  state.coverJob = null;
  state.picking = false;
  $('#cap').value = 2;
  $('#control-results').replaceChildren();
  render();
  changePage('workspace');
  $('#scene-title').focus({preventScroll: true});
}

function render() {
  const {scene} = state;
  if (!scene) return;
  const {audit, metric, geo} = scene;
  text('#scene-title', scene.name);
  text('#scene-kind', metric ? 'CUSTOM SCENE · METRIC' : 'CUSTOM SCENE · RELATIVE');
  text('#scene-description', metric ? 'The central observation window from your aerial image and coarse DSM.' :
    'Relative relief from the frozen depth model.');
  text('#k0-label', metric ? 'Reconstructed contrast' : 'Mean depth rank');
  text('#k0', metric ? metres(audit.base.contrast) : '0.50');
  text('#k1', metric && audit.status === 'infeasible' ? 'Infeasible' : metres(audit?.alternative?.contrast));
  text('#k2', metric && audit.status === 'infeasible' ? '∞' : metres(audit?.margin));
  text('#k3', metric ? '196' : 'Image only');
  text('#audit-badge', metric ? (audit.status === 'feasible' ? 'Feasible' : 'Infeasible') : 'Relative only');
  $('#audit-badge').classList.toggle('warn', metric && audit.status === 'infeasible');
  $('#metric-tools').hidden = !metric;
  $('#relative-hint').hidden = metric;
  renderInspection();
  if (metric) renderAudit();
  text('#scene-meta', [
    '512 × 512 working grid',
    metric ? `${formatted(geo.width, 1)} × ${formatted(geo.depth, 1)} m` : 'Dimensionless depth rank',
    geo.crs || (metric ? 'Local metric coordinates' : ''),
  ].filter(Boolean).join(' · '));
  renderExports();
  renderViewer();
}

function renderInspection() {
  const {canopy, metric} = state.scene;
  text('#canopy', canopy ? 'Show canopy preview' : 'Inspect tree canopy');
  text('#canopy-note', canopy ? `${percent(canopy.tree_fraction)} detected canopy · teal indicates interpolated ground · amber indicates no nearby support` :
    'Compare the surface with a canopy-reduced preview.');
  const fractions = canopy?.pair_fractions;
  $('#canopy-warning').hidden = !metric || !fractions?.some(value => value > 0);
  if (fractions) text('#canopy-warning', `Detected canopy covers ${percent(fractions[0])} of A and ${percent(fractions[1])} of B. This contrast may include tree height.`);
}

function renderAudit() {
  const {scene} = state;
  const audit = scene.audit;
  const index = scene.pairs.findIndex(pair => pairSame(pair, state.pair));
  const options = scene.pairs.map((_, i) => [String(i), `Automatic pair ${i+1}`]);
  options.push(['custom', 'Custom regions']);
  replaceOptions($('#pair'), options, index < 0 ? 'custom' : String(index));
  $('#pick-hint').hidden = !state.picking;
  $('#pick').textContent = state.picking ? 'Cancel region selection' : 'Pick regions on map';
  const values = [
    ['Base A / B', `${formatted(audit.base.high)} / ${formatted(audit.base.low)} m`],
    ['Alternative A / B', audit.alternative ? `${formatted(audit.alternative.high)} / ${formatted(audit.alternative.low)} m` : '—'],
    ['Base roughness', metres(audit.base.roughness)],
    ['Alternative roughness', metres(audit.alternative?.roughness)],
    ['Max footprint residual · base', residual(audit.base.residual)],
    ['Max footprint residual · alt.', residual(audit.alternative?.residual)],
    ['Shift · base / alt.', `${audit.base.shift.join(', ')} / ${audit.alternative?.shift.join(', ') || '—'} px`],
  ];
  $('#audit-details').replaceChildren(...values.map(([key, value]) => {
    const item = document.createElement('div');
    const dt = document.createElement('dt');
    dt.textContent = key;
    const dd = document.createElement('dd');
    dd.textContent = value;
    item.append(dt, dd);
    return item;
  }));
}

function url(kind, layer) {
  return `${sceneUrl()}/${kind}/${encodeURIComponent(layer)}?v=${state.scene.revision}`;
}

function renderExports() {
  const {scene} = state;
  const items = [
    [url('export', 'rank'), 'Depth rank TIFF'],
    [`${sceneUrl()}/meshes.zip`, 'Original textured meshes ZIP'],
  ];
  if (scene.metric) {
    items.unshift([url('export', 'base'), scene.geo.crs ? 'Reconstruction GeoTIFF' : 'Reconstruction TIFF']);
    if (scene.audit.alternative) items.splice(1, 0, [url('export','alternative'), scene.geo.crs ? 'Alternative GeoTIFF' : 'Alternative TIFF']);
    items.push([`${sceneUrl()}/audit.json`, 'Audit JSON']);
  }
  $('#exports').replaceChildren(...items.map(([href, label]) => {
    const link = document.createElement('a');
    link.className = 'export';
    link.href = href;
    link.textContent = `${label} ↓`;
    return link;
  }));
}

function drawSelections() {
  const {scene, pair, picking} = state;
  maps.forEach(map => {
    map.classList.toggle('picking', picking);
    const marks = (scene?.metric && pair ? pair : []).map(([row, col], index) => {
      const mark = document.createElement('span');
      mark.className = `selection ${index ? 'second' : ''}`;
      mark.style.cssText = `top:${(2+row)*3.125}%;left:${(2+col)*3.125}%;width:3.125%;height:3.125%`;
      mark.textContent = index ? 'B' : 'A';
      return mark;
    });
    if (picking && (map === document.activeElement)) {
      const mark = document.createElement('span');
      const [row,col] = state.cursor;
      mark.className = 'selection cursor';
      mark.style.cssText = `top:${(2+row)*3.125}%;left:${(2+col)*3.125}%;width:3.125%;height:3.125%;border-style:dotted;background:transparent`;
      marks.push(mark);
    }
    map.querySelector('.overlay').replaceChildren(...marks);
  });
}

function renderViewer() {
  const {scene, mode} = state;
  if (!scene) return;
  $$('.segmented button').forEach(button => {
    button.classList.toggle('chosen', button.dataset.mode === mode);
    button.setAttribute('aria-pressed', button.dataset.mode === mode);
  });
  $('#maps').hidden = mode === 'mesh';
  $('#maps').classList.toggle('single', mode !== 'compare');
  $('#mesh-panel').hidden = mode !== 'mesh';
  $('#map-legend').hidden = mode === 'mesh';
  state.mesh?.visible(mode === 'mesh');
  if (mode === 'mesh') {
    const options = [['above-ground', labels['above-ground']], ...scene.views
      .filter(key => !['difference','coarse','above-ground'].includes(key))
      .map(key => [key, key === 'rank' ? 'Raw depth rank' : key === 'base' ? 'Absolute elevation · reconstruction' : labels[key] || key])];
    replaceOptions($('#mesh-layer'), options, state.meshLayer);
    state.meshLayer = $('#mesh-layer').value;
    renderMesh();
    return;
  }
  state.meshAbort?.abort();
  const rasterOptions = [...new Set(['rgb', ...scene.views.filter(key => key !== 'above-ground'), ...(scene.metric ? ['alternative'] : []),
    ...(scene.canopy ? ['canopy-mask'] : [])])]
    .map(key => [key, labels[key] || key]);
  const layers = mode === 'compare' ? state.layers : [mode === 'rgb' ? 'rgb' : 'rank'];
  maps.forEach((map, index) => {
    const key = layers[index];
    if (!key) return;
    const select = index ? $('#right-layer') : $('#left-layer');
    replaceOptions(select, rasterOptions, key);
    select.disabled = mode !== 'compare';
    const img = map.querySelector('img');
    const none = map.querySelector('.empty-map');
    const exists = key === 'rgb' || (key === 'canopy-mask' && scene.canopy) || scene.views.includes(key);
    none.hidden = exists;
    img.hidden = !exists;
    map.style.aspectRatio = scene.metric ? '1' : `${scene.geo.width} / ${scene.geo.depth}`;
    if (!exists) none.textContent = key === 'alternative' ? 'No surface meets this contrast cap within the current model.' : 'View unavailable.';
    else {
      const src = url('image', key);
      if (img.getAttribute('src') !== src) img.src = src;
      img.alt = labels[key] || key;
    }
  });
  const isDiff = layers.includes('difference');
  const isCanopy = layers.includes('canopy-preview') || layers.includes('canopy-mask');
  const isRank = mode === 'depth' || !scene.metric || layers.includes('rank');
  const mixed = layers.some(key => key !== 'rank' && key !== 'rgb');
  const hideScale = mode === 'rgb';
  const scale = hideScale ? ['', ''] : isRank && !mixed ? ['0','1'] : isDiff ? ['Lower','Higher'] : scene.scale.map(metres);
  text('#minimum', scale[0]); text('#maximum', scale[1]);
  const legend = $('.legend>div:first-child');
  legend.style.visibility = hideScale ? 'hidden' : 'visible';
  $('.spectrum').style.background = isDiff ? 'linear-gradient(90deg,#1e3abb,#e9edee,#973013)' : '';
  $('.map-key').style.visibility = scene.metric ? 'visible' : 'hidden';
  text('#scale-note', hideScale ? 'RGB orthophoto' : isDiff ? 'Difference layer · centred at zero' :
    isCanopy ? 'Canopy preview · interpolation only' :
    isRank ? (mixed ? 'Depth rank uses its own 0–1 scale' : 'Depth rank · dimensionless') : 'Shared elevation scale');
  drawSelections();
}

async function renderMesh() {
  state.meshAbort?.abort();
  const abort = new AbortController();
  state.meshAbort = abort;
  const serial = ++state.renderIndex;
  const key = state.meshLayer;
  const host = $('#mesh-view');
  const datum = $('#mesh-datum');
  const current = () => serial === state.renderIndex && state.mode === 'mesh';
  const separateCrowns = key === 'above-ground' && $('#foliage').value === 'points';
  const modeled = key === 'above-ground' && $('#foliage').value === 'objects';
  $('#foliage').hidden = key !== 'above-ground';
  $('#mesh-texture').hidden = modeled;
  state.mesh?.visible(false);
  host.hidden = true;
  message(datum, key === 'above-ground' ? 'Estimating a local ground reference…' : 'Loading surface…');
  try {
    if (key === 'above-ground') {
      await inspectGround();
      if (!current()) return;
      const {ground, metric} = state.scene;
      if (ground.reason) {
        message(datum, `${ground.reason} Select ${metric ? 'Absolute elevation' : 'Raw depth rank'} to inspect the original surface.`);
        return;
      }
      const units = metric ? 'Estimated metres above local ground' : 'Relative object relief above local ground · no metre scale';
      const weak = ground.weak_ground_fraction > 0 ? ' · less certain where visible ground is sparse' : '';
      message(datum, units + weak);
    } else {
      message(datum, key === 'rank' ? 'Raw camera-relative depth rank · dimensionless' :
        key === 'canopy-preview' ? 'Canopy-reduced surface · near-ground interpolation and unsupported gaps' :
        'Absolute surface elevation · includes terrain slope');
    }
    host.hidden = false;
    if (!state.mesh) {
      const {TerrainView} = await import('./terrain.js');
      if (!current()) return;
      state.mesh = new TerrainView(host);
    }
    if (modeled) {
      const data = await api(sceneUrl() + '/objects', {signal: abort.signal});
      if (!current()) return;
      if (data.trees.length || data.buildings.length) {
        await state.mesh.setObjects(data,state.scene.geo,url('image','texture'),url('image','object-ground'),
          $('#exaggeration').value,!state.scene.metric,serial);
        if (current()) datum.textContent += ' · ' + data.trees.length + ' modeled crowns · ' + data.buildings.length +
          ' building outlines · branches, façade details and hidden ground are illustrative';
        return;
      }
      datum.textContent += ' · no supported object outlines; showing continuous relief';
      $('#mesh-texture').hidden = false;
    }
    const [response, vegetation] = await Promise.all([
      fetch(url('height', key) + '&detail=native', {signal: abort.signal}),
      separateCrowns ? fetch(sceneUrl() + '/foliage', {signal: abort.signal}) : null,
    ]);
    if (!response.ok) {
      const info = await response.json().catch(() => ({}));
      throw new Error(info.error || 'Could not load the elevation grid.');
    }
    const side = Number(response.headers.get('X-Grid-Side'));
    const height = new Float32Array(await response.arrayBuffer());
    if (side < 2 || height.length !== side*side) throw new Error('Incomplete elevation grid.');
    if (vegetation && !vegetation.ok) throw new Error('Could not load the vegetation layer.');
    const foliage = vegetation ? new Uint8Array(await vegetation.arrayBuffer()) : null;
    if (foliage && foliage.length !== 4*side*side) throw new Error('Incomplete vegetation layer.');
    if (!current()) return;
    state.mesh.setAppearance($('#mesh-texture').value);
    const texture = key === 'canopy-preview' ? 'canopy-texture' : 'texture';
    const relative = !state.scene.metric || key === 'rank';
    await state.mesh.setSurface({side, height, foliage}, state.scene.geo, url('image',texture), $('#exaggeration').value,
      relative, serial);
    if (current() && foliage) {
      const hasCrowns = foliage.some((v,i) => (i%4 === 3) && (v & 4));
      datum.textContent += hasCrowns ? ' · crown points show estimated foliage tops; ground beneath is inferred where supported' :
        ' · no elevated woody canopy detected';
    }
  } catch (error) {
    if (error.name === 'AbortError') return;
    if (current()) {
      host.hidden = true;
      message(datum, `3D viewer: ${error.message}`, true);
    }
  }
}

async function inspectGround() {
  const {id, ground} = state.scene;
  if (ground) return;
  if (state.coverJob?.id !== id) {
    state.coverJob = {id, result:post(`${sceneUrl()}/ground`)};
  }
  const job = state.coverJob;
  try {
    const result = await job.result;
    if (state.scene.id !== id) return;
    const layers = result.views.filter(key => ['canopy-preview','above-ground'].includes(key));
    state.scene = {...state.scene, canopy:result.canopy, ground:result.ground,
      revision:Math.max(result.revision, state.scene.revision), views:[...new Set([...state.scene.views, ...layers])]};
    renderInspection();
    const select = $('#mesh-layer');
    if (state.mode === 'mesh' && ![...select.options].some(option => option.value === 'canopy-preview')) {
      select.add(new Option(labels['canopy-preview'], 'canopy-preview'));
    }
  } finally {
    if (state.coverJob === job) state.coverJob = null;
  }
}

function setPending(pending) {
  state.pending = pending;
  for (const selector of ['#controls', '#audit-form button', '#pick', '#canopy', '#import-button', '#import-form [name=image]', '#import-form [name=coarse]']) {
    $(selector).disabled = pending;
  }
}

async function action(handler, waiting) {
  if (state.pending) return;
  setPending(true);
  message($('#status'), waiting);
  try {
    await handler();
    message($('#status'));
  } catch (error) {
    message($('#status'), error.message, true);
  } finally {
    setPending(false);
  }
}

async function runAudit() {
  if (state.pair?.length !== 2 || !$('#audit-form').reportValidity()) return;
  await action(async () => {
    state.scene = await post(`${sceneUrl()}/audit`, {pair:state.pair, cap:Number($('#cap').value)});
    state.pair = state.scene.audit.pair;
    render();
  }, 'Solving the capped surface and checking footprint residuals…');
}

function choosePoint(point) {
  if (!state.picking || state.pending || point.some(n => n < 0 || n > 27)) return;
  if (state.pair.length === 1 && pairSame(state.pair[0], point)) return;
  state.pair.push(point);
  if (state.pair.length === 2) {
    state.picking = false;
    renderAudit();
    runAudit();
  } else {
    text('#pick-hint','Region A set. Choose a distinct region B.');
  }
  drawSelections();
}

$('#brand-home').addEventListener('click', event => {
  event.preventDefault();
  changePage('landing');
});
$$('[data-page]').forEach(button => button.addEventListener('click', () => changePage(button.dataset.page)));
$$('.segmented button').forEach(button => button.addEventListener('click', () => {
  state.mode = button.dataset.mode;
  if (state.mode !== 'mesh') ++state.renderIndex;
  renderViewer();
}));
$('#left-layer').addEventListener('change', event => { state.layers[0] = event.target.value; renderViewer(); });
$('#right-layer').addEventListener('change', event => { state.layers[1] = event.target.value; renderViewer(); });
$('#mesh-layer').addEventListener('change', event => { state.meshLayer = event.target.value; renderMesh(); });
$('#mesh-texture').addEventListener('change', event => state.mesh?.setAppearance(event.target.value));
$('#foliage').addEventListener('change', renderMesh);
$('#exaggeration').addEventListener('input', event => state.mesh?.setScale(Number(event.target.value)));
$('#reset-camera').addEventListener('click', () => state.mesh?.reset());
$('#camera-mode').addEventListener('click', () => {
  if (!state.mesh) return;
  const fly = state.mesh.toggleFly();
  text('#camera-mode', fly ? 'Orbit navigation' : 'Fly navigation');
  text('#mesh-help', fly ? 'Click the scene for mouse look. Use W/A/S/D to fly, Q/E to descend/ascend, Esc to release.' :
    'Drag to orbit, right-drag to pan, and scroll to zoom.');
});
$('#pair').addEventListener('change', event => {
  if (event.target.value === 'custom') {
    beginPicking();
    return;
  }
  state.pair = state.scene.pairs[Number(event.target.value)];
  state.picking = false;
  runAudit();
});
$('#audit-form').addEventListener('submit', event => { event.preventDefault(); runAudit(); });

function beginPicking() {
  if (state.picking) return;
  state.mode = 'compare';
  state.layers[0] = 'rgb';
  state.picking = true;
  state.pair = [];
  render();
  maps[0].focus();
  drawSelections();
  text('#pick-hint','Pick A then B inside the dashed boundary. You can also use arrow keys and Enter.');
}
$('#pick').addEventListener('click', () => {
  if (state.picking) {
    state.picking = false;
    state.pair = state.scene.audit.pair;
    render();
  } else beginPicking();
});
maps.forEach(map => {
  map.addEventListener('click', event => {
    const box = map.getBoundingClientRect();
    choosePoint([Math.floor(32*(event.clientY-box.top)/box.height)-2,
      Math.floor(32*(event.clientX-box.left)/box.width)-2]);
  });
  map.addEventListener('keydown', event => {
    if (!state.picking) return;
    const delta = {ArrowUp:[-1,0], ArrowDown:[1,0], ArrowLeft:[0,-1], ArrowRight:[0,1]}[event.key];
    if (delta) {
      event.preventDefault();
      state.cursor = state.cursor.map((coord, i) => Math.max(0, Math.min(27, coord+delta[i])));
      drawSelections();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      choosePoint(state.cursor.slice());
    }
  });
});
$('#controls').addEventListener('click', () => action(async () => {
  state.scene = await post(`${sceneUrl()}/controls`);
  render();
  const box = $('#control-results');
  box.replaceChildren();
  const summary = document.createElement('p');
  summary.className = 'description';
  summary.textContent = 'Comparison layers are ready in the surface selectors.';
  box.append(summary);
}, 'Computing the reconstruction controls and area-to-point kriging…'));

$('#canopy').addEventListener('click', () => {
  if (!state.scene) return;
  action(async () => {
    if (!state.scene.canopy) await inspectGround();
    if (state.mode === 'mesh') state.meshLayer = 'canopy-preview';
    else {
      state.mode = 'compare';
      state.layers = ['canopy-mask','canopy-preview'];
    }
    render();
  }, 'Identifying tree canopy and checking the surrounding ground…');
});

const imageInput = $('#import-form [name=image]');
const dropZone = $('#image-drop');
const reconstructOrb = mountGeneratingOrb($('#reconstruct-orb'), {
  size: 240,
  depth: 1.0,
  speed: 2.0,
  duration: 2000,
  stagger: 100,
  pop: 1.15,
  restOpacity: 0.4,
  textSize: 1.2,
  tracking: 0,
  text: 'Generating',
  showText: true,
  highlightColor: '#ffffff',
  haloColor: '#a8eff2',
  coreColor: '#206781',
  haloColorAlt: '#ffca77',
  coreColorAlt: '#163a59',
  textColor: '#ffffff',
  playback: 'pause',
});

const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));
const motionMs = (ms) => reducedMotionQuery.matches ? 0 : ms;
const nextFrame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

async function startReconstructionAnimation() {
  const panel = $('#import-panel');
  const importView = $('#import-view');
  const stage = $('#reconstruct-stage');
  const results = $('#scene-results');

  if (!results.hidden) results.classList.add('is-reconstructing');
  importView.classList.remove('is-returning');
  importView.classList.add('is-leaving');
  panel.classList.remove('is-exiting');
  panel.classList.add('is-generating');

  await wait(motionMs(220));

  importView.hidden = true;
  importView.classList.remove('is-leaving');

  stage.classList.remove('is-exiting', 'is-completing', 'is-active');
  stage.hidden = false;

  reconstructOrb.setText('Generating');
  reconstructOrb.setPlayback('play');

  if (reducedMotionQuery.matches) {
    reconstructOrb.setPhase('active');
    stage.classList.add('is-active');
    return;
  }

  reconstructOrb.setPhase('entering');
  await nextFrame();
  stage.classList.add('is-active');
  reconstructOrb.setPhase('active');
}

async function finishReconstructionAnimation() {
  const panel = $('#import-panel');
  const importView = $('#import-view');
  const stage = $('#reconstruct-stage');

  stage.classList.add('is-completing');
  reconstructOrb.setPhase('completing');
  reconstructOrb.setText('Scene ready');

  await wait(motionMs(560));

  stage.classList.add('is-exiting');
  stage.classList.remove('is-active');
  reconstructOrb.setPhase('exiting');
  panel.classList.add('is-exiting');

  await wait(motionMs(340));

  reconstructOrb.setPlayback('pause');
  reconstructOrb.setPhase('idle');
  stage.hidden = true;
  stage.classList.remove('is-completing', 'is-exiting', 'is-active');
  panel.hidden = true;
  panel.classList.remove('is-generating', 'is-exiting');
  importView.hidden = false;
  $('#scene-results').classList.remove('is-reconstructing');
}

async function abortReconstructionAnimation() {
  const panel = $('#import-panel');
  const importView = $('#import-view');
  const stage = $('#reconstruct-stage');

  stage.classList.add('is-exiting');
  stage.classList.remove('is-active');
  reconstructOrb.setPhase('exiting');
  panel.classList.remove('is-generating');

  await wait(motionMs(240));

  reconstructOrb.setPlayback('pause');
  reconstructOrb.setPhase('idle');
  stage.hidden = true;
  stage.classList.remove('is-exiting', 'is-completing', 'is-active');
  importView.hidden = false;
  importView.classList.add('is-returning');
  $('#scene-results').classList.remove('is-reconstructing');
}

$('#open-import').addEventListener('click', () => {
  changePage('workspace');
  $('#import-panel').hidden = false;
  if (!state.pending) {
    $('#import-view').hidden = false;
    $('#reconstruct-stage').hidden = true;
    imageInput.focus();
  }
});

function showSelectedImage() {
  text('#selected-image', imageInput.files[0]?.name || '');
  message($('#import-status'));
}

imageInput.addEventListener('change', showSelectedImage);
dropZone.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = state.pending ? 'none' : 'copy';
  dropZone.classList.toggle('is-dragging', !state.pending);
});
dropZone.addEventListener('dragleave', event => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('is-dragging');
});
dropZone.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.classList.remove('is-dragging');
  if (state.pending) return;
  const files = event.dataTransfer.files;
  if (files.length !== 1) {
    message($('#import-status'), 'Drop one aerial image at a time.', true);
    return;
  }
  imageInput.files = files;
  showSelectedImage();
});

$('#import-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (state.pending) return;
  const form = event.currentTarget;
  const body = new FormData(form);
  const startedAt = performance.now();

  message($('#status'));
  message($('#import-status'));
  setPending(true);
  text('#import-button', 'Reconstructing…');

  const enterPromise = startReconstructionAnimation();
  try {
    const scene = await api('/api/scene', {method:'POST', body, signal:AbortSignal.timeout(120000)});
    await enterPromise;
    const minVisible = motionMs(850);
    const elapsed = performance.now() - startedAt;
    if (elapsed < minVisible) await wait(minVisible - elapsed);
    await finishReconstructionAnimation();
    newScene(scene);
    form.reset();
    form.querySelector('details').open = false;
    showSelectedImage();
  } catch (error) {
    await enterPromise;
    await abortReconstructionAnimation();
    const detail = error.name === 'TimeoutError' ? 'Reconstruction took more than two minutes. You can retry with the selected image.' : error.message;
    message($('#import-status'), detail, true);
  } finally {
    text('#import-button', 'Reconstruct scene');
    setPending(false);
  }
});
