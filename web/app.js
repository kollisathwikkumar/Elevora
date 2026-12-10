import { mountComparison, onMapTap } from './compare.js';
import { closeSiteMenu } from './atlas-navigation.js';
import { bindImagePicker, uploadScene } from './image-import.js';
import { resetConsole, showPointTools, showSceneStats, updatePointSample } from './scene-console.js';
import { setStudioRaster, updateViewerStudio } from './viewer-studio.js';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const labels = {
  rgb: 'Orthophoto', rank: 'Depth rank', base: 'Reconstruction', alternative: 'Alternative surface',
  difference: 'Alternative − reconstruction', coarse: 'Coarse footprints',
  'canopy-preview': 'Canopy-reduced preview', 'canopy-mask': 'Detected canopy',
  'above-ground': 'Above local ground', 'roof-outlines': 'Building outlines',
};
const maps = [$('#left-map'), $('#right-map')];
const comparison = mountComparison($('#maps'), $('#compare-tools'), $('#wipe-track'));
const state = {scene:null, mode:'compare', pair:null, picking:false, cursor:[14,14],
  probing:false, point:null, pointRequest:0,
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
const dimensions = (size) => size ? `${size.join(' × ')} px` : '—';
const percent = (value) => `${formatted(value*100,1)}%`;
const pairSame = (first, second) => JSON.stringify(first) === JSON.stringify(second);
const text = (id, value) => { $(id).textContent = value; };

function replaceOptions(select, options, active) {
  select.replaceChildren(...options.map(([key, label]) => new Option(label, key)));
  if (options.some(([key]) => key === active)) select.value = active;
}

const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let pageEntrance;
function revealPage(page) {
  pageEntrance?.revert();
  if (page === 'landing' || !window.gsap || reducedMotionQuery.matches) return;
  const targets = page === 'research' ? ['#research .heading', '#research .research-grid'] :
    [$('#scene-results').hidden ? '#import-heading' : '#scene-results .heading'];
  pageEntrance = window.gsap.from(targets, {y: 4, opacity: 0, duration: .22, stagger: .04,
    ease: 'power2.out', clearProps: 'transform,opacity'});
}
reducedMotionQuery.addEventListener('change', () => { if (reducedMotionQuery.matches) pageEntrance?.revert(); });
let reliefStarted = false;

function loadOverviewSurface() {
  if (reliefStarted) return;
  reliefStarted = true;
  import('./study-relief.js').then(module => module.mountStudyRelief()).catch(() => {
    reliefStarted = false;
  });
}

function changePage(page, record = true) {
  const isLanding = page === 'landing';
  const mobileNavFocus = $('#site-menu').getAttribute('aria-expanded') === 'true' && $('#section-navigation').contains(document.activeElement);
  closeSiteMenu();
  if (isLanding) loadOverviewSurface();
  $('#hero').hidden = !isLanding;
  if (landingFooter) landingFooter.hidden = !isLanding;
  for (const name of ['workspace', 'research']) $(`#${name}`).hidden = name !== page;
  document.body.dataset.page = page;
  if (!isLanding) document.body.classList.remove('is-scrolled');
  else window.dispatchEvent(new Event('elevora:overview-shown'));
  if (record && history.state?.elevoraPage !== page) {
    const hash = isLanding ? location.pathname + location.search : '#' + page;
    history.pushState({elevoraPage:page}, '', hash);
  }
  for (const item of $$('#section-navigation [data-page]')) {
    const selected = item.dataset.page === page;
    item.classList.toggle('nav-selected', selected);
    if (selected) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  }
  if (mobileNavFocus) $('#site-menu').focus({preventScroll:true});
  else if (document.activeElement?.closest('[hidden]')) {
    const active = $('#section-navigation [aria-current="page"]');
    (active?.offsetWidth ? active : $('#site-menu')).focus({preventScroll:true});
  }
  revealPage(page);
  const activeMesh = page === 'workspace' && !$('#scene-results').hidden && state.mode === 'mesh';
  if (!activeMesh && state.meshAbort) {
    state.meshNeedsRefresh = state.mode === 'mesh';
    state.meshAbort.abort();
  }
  state.mesh?.visible(activeMesh);
  if (activeMesh && state.meshNeedsRefresh) renderMesh();
  window.scrollTo({top: 0, behavior: 'instant'});
}

const landingFooter = $('#landing-footer');

$$('[data-sg-action]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.sgAction;
    if (target === 'research') changePage('research');
    else {
      changePage('workspace');
      if (!state.scene) $('#import-panel').hidden = false;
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

function newScene(scene, mode = 'compare') {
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
  state.mode = mode;
  state.layers = scene.metric ? ['base','alternative'] : ['rgb','rank'];
  state.meshLayer = 'above-ground';
  state.coverJob = null;
  state.picking = false;
  state.point = null;
  state.probing = false;
  state.pointRequest++;
  resetConsole();
  $('#return-scene').hidden = false;
  $('#point-reading').replaceChildren();
  text('#point-hint', 'Select a location to sample the reconstruction.');
  $('#cap').value = 2;
  $('#control-results').replaceChildren();
  render();
  if (!$('#workspace').hidden) {
    changePage('workspace');
    $('#scene-title').focus({preventScroll: true});
  }
  if (!scene.metric && !scene.ground) {
    inspectGround().then(() => {
      if (state.scene?.id !== scene.id) return;
      if (state.mode === 'compare' && state.layers[0] === 'rgb' && state.layers[1] === 'rank') state.layers[0] = 'roof-outlines';
      render();
    }).catch(error => {
      if (state.scene?.id === scene.id) {
        state.scene.groundError = true;
        showSceneStats(state.scene);
        message($('#status'), error.message, true);
      }
    });
  }
}

function renderMeasurements() {
  const {metric, audit, measurements, depth_model} = state.scene;
  const {coarse_count, source_size, working_size, score_percentiles} = measurements;
  const rows = metric ? [
    ['Reconstructed contrast', metres(audit.base.contrast)],
    ['Alternative contrast', audit.alternative ? metres(audit.alternative.contrast) : 'Infeasible'],
    ['Added terrain roughness', audit.status === 'infeasible' ? '∞' : metres(audit.margin)],
    ['Coarse observations', coarse_count.toLocaleString()],
  ] : [
    ['Source image', dimensions(source_size)],
    ['Working grid', dimensions(working_size)],
    [depth_model.variant === 'fused' ? 'Image height prior P5–P95 (m)' : 'Model score range (P5–P95)',
      score_percentiles ? score_percentiles.map(value => formatted(value)).join(' – ') : '—'],
  ];
  const modelLabel = {'base':'Depth Anything V2 Base', 'small':'Depth Anything V2 Small', 'fused':'FusedSeg-HE'}[depth_model.variant];
  if (!metric && state.scene.ground?.roof_count != null) {
    rows.push(['Building outlines', state.scene.ground.roof_count.toLocaleString()]);
    if (state.scene.ground.inferred_dividers != null)
      rows.push(['Additional outlines from separation', state.scene.ground.inferred_dividers.toLocaleString()]);
    const heights = state.scene.ground.roof_heights_m;
    if (heights) {
      rows.push(['Roofs with height estimates', heights.count.toLocaleString()]);
      if (heights.count) rows.push(['Median estimated roof height', metres(heights.median)]);
    }
  }
  renderRows($('#scene-measurements'), [['Depth model', modelLabel], ...rows]);
  $('#relative-scale-note').hidden = metric;
  if (!metric) text('#relative-scale-note', depth_model.variant === 'fused'
    ? 'Select an outlined roof for its estimated height above ground. Cropping the image can change the estimate.'
    : 'This backbone produces unitless relative relief.');
}

function render() {
  const {scene} = state;
  if (!scene) return;
  const {audit, metric, geo} = scene;
  text('#scene-title', scene.name);
  const imageHeight = !metric && scene.depth_model.variant === 'fused';
  text('#scene-kind', metric ? 'RGB + DSM · Metric elevation' : imageHeight ? 'RGB · Estimated heights' : 'RGB · Relative relief');
  text('#scene-description', metric ? 'The central observation window from your aerial image and coarse DSM.' :
    imageHeight ? 'Roof outlines and estimated heights from a single aerial image.' : 'Relative relief from the selected frozen model.');
  renderMeasurements();
  showSceneStats(scene);
  text('#audit-badge', metric ? (audit.status === 'feasible' ? 'Feasible' : 'Infeasible') : 'RGB only');
  $('#audit-badge').classList.toggle('warn', metric && audit.status === 'infeasible');
  $('#metric-tools').hidden = !metric;
  $('#relative-hint').hidden = metric;
  renderInspection();
  if (metric) renderAudit();
  text('#scene-meta', [
    dimensions(scene.measurements.working_size) + ' working grid',
    metric ? `${formatted(geo.width, 1)} × ${formatted(geo.depth, 1)} m` : 'Unitless depth-rank raster',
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
  renderRows($('#audit-details'), values);
}

function renderRows(list, values) {
  list.replaceChildren(...values.map(([key, value]) => {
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
    const name = document.createElement('span');
    name.className = 'export-filename';
    name.textContent = label;
    const arrow = document.createElement('span');
    arrow.setAttribute('aria-hidden','true');
    arrow.textContent = '↓';
    link.append(name, arrow);
    return link;
  }));
}

function drawSelections() {
  const {scene, pair, picking} = state;
  maps.forEach(map => {
    map.classList.toggle('picking', picking);
    map.classList.toggle('probing', state.probing);
    const marks = (scene?.metric && pair ? pair : []).map(([row, col], index) => {
      const mark = document.createElement('span');
      mark.className = `selection ${index ? 'second' : ''}`;
      mark.style.cssText = `top:${(2+row)*3.125}%;left:${(2+col)*3.125}%;width:3.125%;height:3.125%`;
      mark.textContent = index ? 'B' : 'A';
      return mark;
    });
    const focusedMap = map === document.activeElement || (comparison.swiping && maps.includes(document.activeElement));
    if (picking && focusedMap) {
      const mark = document.createElement('span');
      const [row,col] = state.cursor;
      mark.className = 'selection cursor';
      mark.style.cssText = `top:${(2+row)*3.125}%;left:${(2+col)*3.125}%;width:3.125%;height:3.125%;border-style:dotted;background:transparent`;
      marks.push(mark);
    }
    if (state.point) {
      const [width, height] = scene.measurements.working_size;
      const [row, col] = state.point;
      const mark = document.createElement('span');
      mark.className = 'point-marker';
      mark.style.left = (col + .5) / width * 100 + '%';
      mark.style.top = (row + .5) / height * 100 + '%';
      marks.push(mark);
    }
    map.querySelector('.overlay').replaceChildren(...marks);
  });
}

function renderViewer() {
  const {scene, mode} = state;
  if (!scene) return;
  updateViewerStudio(scene, mode);
  $$('.segmented button').forEach(button => {
    button.classList.toggle('chosen', button.dataset.mode === mode);
    button.setAttribute('aria-pressed', button.dataset.mode === mode);
  });
  $('#maps').hidden = mode === 'mesh';
  $('#maps').classList.toggle('single', mode !== 'compare');
  comparison.update(mode === 'compare', scene.metric ? 1 : scene.geo.width / scene.geo.depth);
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
    ...(scene.canopy ? ['canopy-mask'] : []), ...(scene.ground?.roof_count != null ? ['roof-outlines'] : [])])]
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
    const exists = key === 'rgb' || (key === 'canopy-mask' && scene.canopy) ||
      (key === 'roof-outlines' && scene.ground?.roof_count != null) || scene.views.includes(key);
    none.hidden = exists;
    img.hidden = !exists;
    map.style.aspectRatio = scene.metric ? '1' : `${scene.geo.width} / ${scene.geo.depth}`;
    if (!exists) none.textContent = key === 'alternative' ? 'No surface meets this contrast cap within the current model.' : 'View unavailable.';
    else {
      const src = url('image', key);
      setStudioRaster(map, src);
      img.alt = labels[key] || key;
    }
  });
  const isDiff = layers.includes('difference');
  const isCanopy = layers.includes('canopy-preview') || layers.includes('canopy-mask');
  const isRank = mode === 'depth' || !scene.metric || layers.includes('rank');
  const mixed = layers.some(key => !['rank','rgb','roof-outlines'].includes(key));
  const hideScale = mode === 'rgb' || layers.every(key => ['rgb','roof-outlines'].includes(key));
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
  if ($('#workspace').hidden || $('#scene-results').hidden) {
    state.meshNeedsRefresh = true;
    state.mesh?.visible(false);
    return;
  }
  state.meshNeedsRefresh = false;
  const abort = new AbortController();
  state.meshAbort = abort;
  const serial = ++state.renderIndex;
  const key = state.meshLayer;
  const host = $('#mesh-view');
  const datum = $('#mesh-datum');
  const loading = $('#mesh-loading');
  loading.hidden = false;
  const current = () => !abort.signal.aborted && serial === state.renderIndex && state.mode === 'mesh';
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
      const units = metric ? 'Estimated metres above local ground' : state.scene.depth_model.variant === 'fused'
        ? 'Image-only height estimates · horizontal scale unknown · vertical display exaggerated'
        : 'Relative object relief above local ground · no metre scale';
      const weak = ground.weak_ground_fraction > 0 ? ' · less certain where visible ground is sparse' : '';
      message(datum, units + (ground.source === 'Supplied bare-earth DTM' ? ' · supplied terrain reference' : '') + weak);
    } else {
      message(datum, key === 'rank' ? 'Frozen model output rank · dimensionless' :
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
      if (data.trees.length || data.shrubs?.length || data.grass_fraction || data.buildings.length) {
        await state.mesh.setObjects(data,state.scene.geo,url('image','texture'),url('image','object-ground'),
          $('#exaggeration').value,!state.scene.metric,serial);
        if (current()) datum.textContent += ' · ' + data.trees.length + ' trees · ' + (data.shrubs?.length || 0) + ' shrub clusters · ' + percent(data.grass_fraction || 0) + ' grass-like cover · ' + data.buildings.length +
          (data.footprint_source === 'mapped' ? ' mapped roof sections' : ' image-derived building outlines') +
          (data.buildings.some(b => b.height == null) ? ' · ' + data.buildings.filter(b => b.height == null).length + ' heights unavailable' : '') +
          ' · branches, façade details and hidden ground are illustrative';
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
  } finally {
    if (state.meshAbort === abort) {
      state.meshAbort = null;
      loading.hidden = true;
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
  for (const selector of ['#controls', '#audit-form button', '#pick', '#inspect-point', '#canopy', '#import-button', '#depth-model', '#rgb-roof-mode', '#import-form [name=image]', '#import-form [name=coarse]']) {
    $(selector).disabled = pending;
  }
  for (const input of document.querySelectorAll('#import-form [name=footprints], #import-form [name=terrain], #clear-image')) input.disabled = pending;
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
$$('#section-navigation [data-page]').forEach(button => button.addEventListener('click', () => changePage(button.dataset.page)));
$$('.segmented button').forEach(button => button.addEventListener('click', () => {
  state.mode = button.dataset.mode;
  state.probing = state.probing && state.mode === 'rgb';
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
  state.probing = false;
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
async function inspectPixel(row, col) {
  const request = ++state.pointRequest;
  const path = sceneUrl() + '/point?row=' + row + '&col=' + col;
  state.point = [row, col];
  showPointTools();
  updatePointSample(null);
  drawSelections();
  $('#point-reading').replaceChildren();
  text('#point-hint', 'Reading the selected pixel…');
  const display = reading => {
    const formatHeight = reading.metric ? metres : v => formatted(v, 3);
    const rows = [['Grid pixel (x, y)', (col + 1) + ', ' + (row + 1)]];
    rows.push(reading.metric ? ['Surface elevation', metres(reading.elevation)] :
      ['Depth rank (unitless)', formatted(reading.depth_rank, 3)]);
    if (reading.rgb_surface_height_m != null) rows.push(['Surface height at pixel (RGB only)', metres(reading.rgb_surface_height_m)]);
    else if (reading.above_ground !== null) rows.push([
      reading.metric ? 'Estimated height above ground' : 'Relative relief (unitless)',
      formatHeight(reading.above_ground)]);
    if (reading.estimated_height_m != null) rows.push(['Estimated roof height (RGB only)', metres(reading.estimated_height_m)]);
    else if (reading.modeled_roof_height != null) rows.push([
      reading.metric ? '3D roof height above ground' : '3D roof relief (unitless)',
      formatHeight(reading.modeled_roof_height)]);
    if (reading.roof_obscured) rows.push(['3D roof height', 'Unavailable · vegetation obscures the roof']);
    if (reading.roof_height_unavailable) rows.push(['3D roof height', 'Unavailable · insufficient height evidence']);
    renderRows($('#point-reading'), rows);
    updatePointSample(reading, col + 1, row + 1);
  };
  try {
    let reading = await api(path);
    if (request !== state.pointRequest) return;
    display(reading);
    if (reading.above_ground === null && !state.scene.ground) {
      text('#point-hint', 'Estimating the local ground reference…');
      await inspectGround();
      if (request !== state.pointRequest) return;
      reading = await api(path);
      if (request !== state.pointRequest) return;
      display(reading);
    }
    text('#point-hint', reading.above_ground === null ?
      'Local ground height unavailable at this point.' : 'Sampled from the reconstruction grid.');
  } catch (error) {
    if (request === state.pointRequest) text('#point-hint', error.message);
  }
}

$('#inspect-point').addEventListener('click', () => {
  state.probing = true;
  if (state.picking) state.pair = state.scene.audit.pair;
  state.picking = false;
  if (!comparison.swiping) {
    if (!state.scene.metric && state.scene.ground?.roof_count != null) {
      state.mode = 'compare';
      state.layers[0] = 'roof-outlines';
    } else state.mode = 'rgb';
  }
  render();
  maps[0].focus();
  text('#point-hint', 'Click a map to sample the reconstruction. Use Enter for the centre or arrow keys to move one pixel.');
});
maps.forEach((map, index) => {
  const canInspect = () => state.probing ||
    (state.mode === 'compare' && (state.layers[index] === 'roof-outlines' ||
      (comparison.swiping && state.layers.includes('roof-outlines'))));
  onMapTap(map, event => {
    const box = map.getBoundingClientRect();
    if (canInspect()) {
      const [w, h] = state.scene.measurements.working_size;
      inspectPixel(clamp(Math.floor((event.clientY-box.top)*h/box.height), 0, h-1),
        clamp(Math.floor((event.clientX-box.left)*w/box.width), 0, w-1));
      return;
    }
    choosePoint([Math.floor(32*(event.clientY-box.top)/box.height)-2,
      Math.floor(32*(event.clientX-box.left)/box.width)-2]);
  });
  map.addEventListener('keydown', event => {
    const delta = {ArrowUp:[-1,0], ArrowDown:[1,0], ArrowLeft:[0,-1], ArrowRight:[0,1]}[event.key];
    if (canInspect() && (delta || event.key === 'Enter')) {
      event.preventDefault();
      const [w, h] = state.scene.measurements.working_size;
      const [row, col] = state.point || [Math.floor(h/2), Math.floor(w/2)];
      inspectPixel(clamp(row+(delta?.[0] || 0), 0, h-1), clamp(col+(delta?.[1] || 0), 0, w-1));
      return;
    }
    if (!state.picking) return;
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
const showSelectedImage = bindImagePicker(imageInput, error => message($('#import-status'), error, Boolean(error)));
function showTransfer(active) {
  const preview = $('#transfer-preview');
  preview.replaceChildren();
  if (active) {
    const image = $('#photo-preview img');
    if (image) preview.append(image.cloneNode(false));
  }
  preview.hidden = !preview.childElementCount;
  $('#import-view').hidden = active;
  $('#reconstruct-stage').hidden = !active;
}

$('#open-import').addEventListener('click', () => {
  $('#scene-results').hidden = true;
  $('#import-panel').hidden = false;
  changePage('workspace');
  if (!state.pending) {
    $('#import-view').hidden = false;
    $('#reconstruct-stage').hidden = true;
    imageInput.focus();
  }
});

$('#return-scene').addEventListener('click', () => {
  if (!state.scene) return;
  $('#import-panel').hidden = true;
  $('#scene-results').hidden = false;
  changePage('workspace');
  $('#scene-title').focus({preventScroll: true});
});

function linkedScene() {
  return /^#workspace\/([0-9a-f]{32})\/3d$/.exec(location.hash)?.[1];
}

function pageFromHash() {
  if (linkedScene()) return 'workspace';
  const route = location.hash.slice(1);
  return document.getElementById(route)?.closest('main')?.id || 'landing';
}
async function restoreRoute() {
  const page = pageFromHash();
  if (document.body.dataset.page !== page) changePage(page, false);
  const id = linkedScene();
  if (id) {
    if (state.scene?.id !== id) {
      message($('#status'), 'Opening the reconstructed scene…');
      try {
        const scene = await post('/api/scene/' + id + '/ground');
        if (linkedScene() !== id || state.pending) return;
        message($('#status'));
        newScene(scene, 'mesh');
      } catch (error) {
        if (linkedScene() === id) message($('#status'), 'Could not open this scene. Import the image again to reconstruct it.', true);
        return;
      }
    } else if (state.mode !== 'mesh') {
      state.mode = 'mesh';
      renderViewer();
    }
    $('#surface-studio').scrollIntoView({block:'start', behavior:'instant'});
    return;
  }
  const section = document.getElementById(location.hash.slice(1));
  if (section && section.id !== page) section.scrollIntoView({block:'start', behavior:'instant'});
}
window.addEventListener('popstate', restoreRoute);
const initialPage = pageFromHash();
history.replaceState({elevoraPage:initialPage}, '');
document.body.dataset.page = 'landing';
if (initialPage !== 'landing') restoreRoute();
else {
  loadOverviewSurface();
  revealPage('landing');
}

$('#import-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (state.pending) return;
  const form = event.currentTarget;
  const body = new FormData(form);
  const progress = $('#image-transfer');
  progress.removeAttribute('value');
  progress.hidden = false;
  text('#reconstruct-status', 'Uploading imagery');
  text('#reconstruct-file', imageInput.files[0].name);

  message($('#status'));
  message($('#import-status'));
  setPending(true);
  text('#import-button', 'Reconstructing…');

  text('#transfer-count', '');
  showTransfer(true);
  try {
    const scene = await uploadScene(body, fraction => {
      progress.value = Math.round(fraction * 100);
      text('#transfer-count', progress.value + '% transferred');
    }, () => {
      progress.hidden = true;
      text('#transfer-count', 'Image transferred');
      text('#reconstruct-status', 'Reconstructing surface');
    });
    text('#reconstruct-status', 'Opening scene');
    showTransfer(false);
    newScene(scene);
    form.reset();
    form.querySelector('details').open = false;
    showSelectedImage();
  } catch (error) {
    showTransfer(false);
    const detail = error.name === 'TimeoutError' ? 'Reconstruction took more than two minutes. You can retry with the selected image.' : error.message;
    message($('#import-status'), detail, true);
  } finally {
    text('#import-button', 'Reconstruct scene');
    setPending(false);
  }
});
