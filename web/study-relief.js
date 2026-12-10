import * as THREE from 'three';

const asset = file => '/web/assets/relief/' + file;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const startYaw = 0.72;
const gridSize = 161;
const extent = 84;
const half = extent / 2;

const LAYER_THRESHOLDS = [0.16, 0.36, 0.56, 0.76];
const COLLAPSED_Y = [-1.8, -1.1, -0.4, 0.0];
const EXPANDED_Y = [-31.0, -10.5, 6.5, 31.0];

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/** Build the normalized [0..1] quantile/rank elevation array matching Depth Anything rank ordering. */
function buildRanks(heights) {
  const n = heights.length;
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => heights[a] - heights[b]);
  const ranked = new Float32Array(n);
  const denom = Math.max(1, n - 1);
  for (let i = 0; i < n; i++) ranked[order[i]] = i / denom;
  return ranked;
}

/** Layer 1: Dark beveled slab + 196 (14 x 14) coarse footprint elevation bars. */
function buildFootprintsLayer(heights, minH, rangeH) {
  const group = new THREE.Group();

  const baseGeo = new THREE.BoxGeometry(extent + 2, 1.4, extent + 2);
  const baseMat = new THREE.MeshStandardMaterial({
    color: 0x0e1116,
    roughness: 0.75,
    metalness: 0.2,
  });
  const baseSlab = new THREE.Mesh(baseGeo, baseMat);
  baseSlab.position.y = -0.85;
  group.add(baseSlab);

  const rimGeo = new THREE.EdgesGeometry(baseGeo);
  const rimMat = new THREE.LineBasicMaterial({color: 0x3b4450, transparent: true, opacity: 0.75});
  const rim = new THREE.LineSegments(rimGeo, rimMat);
  rim.position.y = -0.85;
  group.add(rim);

  const cells = 14;
  const step = gridSize / cells;
  const cellSpan = (extent - 6) / cells;
  const barGeo = new THREE.BoxGeometry(cellSpan * 0.86, 1, cellSpan * 0.86);
  const barMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.45,
    metalness: 0.15,
    transparent: true,
    opacity: 0.96,
  });
  const bars = new THREE.InstancedMesh(barGeo, barMat, cells * cells);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  const lowCol = new THREE.Color('#202630');
  const midCol = new THREE.Color('#6a7b7e');
  const highCol = new THREE.Color('#d79d80');
  const colA = new THREE.Color('#f19972');
  const colB = new THREE.Color('#77cde3');

  let idx = 0;
  for (let rz = 0; rz < cells; rz++) {
    const z0 = Math.floor(rz * step), z1 = Math.min(gridSize, Math.floor((rz + 1) * step));
    for (let rx = 0; rx < cells; rx++) {
      const x0 = Math.floor(rx * step), x1 = Math.min(gridSize, Math.floor((rx + 1) * step));
      let sum = 0, count = 0;
      for (let gz = z0; gz < z1; gz++) {
        const row = gz * gridSize;
        for (let gx = x0; gx < x1; gx++) {
          sum += heights[row + gx];
          count++;
        }
      }
      const norm = count ? clamp01(((sum / count) - minH) / rangeH) : 0;
      const barH = 0.65 + norm * 5.6;
      const px = -((extent - 6) / 2) + (rx + 0.5) * cellSpan;
      const pz = -((extent - 6) / 2) + (rz + 0.5) * cellSpan;
      dummy.position.set(px, barH * 0.5 - 0.15, pz);
      dummy.scale.set(1, barH, 1);
      dummy.updateMatrix();
      bars.setMatrixAt(idx, dummy.matrix);

      // Highlight the study audit roof (A) and road (B) cell pair.
      if (rz === 6 && rx === 5) color.copy(colA);
      else if (rz === 7 && rx === 6) color.copy(colB);
      else if (norm < 0.5) color.copy(lowCol).lerp(midCol, norm * 2);
      else color.copy(midCol).lerp(highCol, (norm - 0.5) * 2);
      bars.setColorAt(idx, color);
      idx++;
    }
  }
  bars.instanceMatrix.needsUpdate = true;
  if (bars.instanceColor) bars.instanceColor.needsUpdate = true;
  group.add(bars);

  return {
    group,
    materials: [baseMat, barMat, rimMat],
    setHighlight(focus, t) {
      const dim = THREE.MathUtils.lerp(0.35, 1.0, focus);
      barMat.opacity = dim;
      rimMat.opacity = 0.35 + focus * 0.55 + Math.sin(t * 2.1) * 0.06 * focus;
    },
  };
}

/** Layer 2: Monotonic pixel depth rank surface rendered as sculpted glowing wireframe + depth fill. */
function buildRankLayer(ranked) {
  const group = new THREE.Group();
  const seg = 52;
  const geo = new THREE.PlaneGeometry(extent, extent, seg, seg);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let j = 0; j <= seg; j++) {
    const gz = Math.round((j / seg) * (gridSize - 1));
    for (let i = 0; i <= seg; i++) {
      const gx = Math.round((i / seg) * (gridSize - 1));
      const r = ranked[gz * gridSize + gx];
      pos.setY(j * (seg + 1) + i, r * 10.5);
    }
  }
  geo.computeVertexNormals();

  const surfaceMat = new THREE.MeshLambertMaterial({
    color: 0x163846,
    emissive: 0x0b222c,
    transparent: true,
    opacity: 0.52,
    side: THREE.DoubleSide,
  });
  const surface = new THREE.Mesh(geo, surfaceMat);
  group.add(surface);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x6dd2e8,
    wireframe: true,
    transparent: true,
    opacity: 0.45,
  });
  const wire = new THREE.Mesh(geo, wireMat);
  wire.position.y = 0.06;
  group.add(wire);

  const borderGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(extent, 0.2, extent));
  const borderMat = new THREE.LineBasicMaterial({color: 0x5ca4b8, transparent: true, opacity: 0.45});
  const border = new THREE.LineSegments(borderGeo, borderMat);
  group.add(border);

  return {
    group,
    materials: [surfaceMat, wireMat, borderMat],
    setHighlight(focus, t) {
      surfaceMat.opacity = 0.16 + focus * 0.44;
      wireMat.opacity = 0.22 + focus * 0.56 + Math.sin(t * 2.4) * 0.07 * focus;
      borderMat.opacity = 0.2 + focus * 0.55;
    },
  };
}

/** Layer 3: Full 161 x 161 fitted 3D mountain terrain with 2 m contour map & solid cliff walls. */
function buildMountainLayer(heights, minH, rangeH, topoTexture) {
  const group = new THREE.Group();
  const plane = new THREE.PlaneGeometry(extent, extent, gridSize - 1, gridSize - 1);
  plane.rotateX(-Math.PI / 2);
  const xyz = plane.attributes.position;
  for (let i = 0; i < heights.length; i++) {
    const norm = clamp01((heights[i] - minH) / rangeH);
    xyz.setY(i, 0.8 + norm * 14.5);
  }
  plane.computeVertexNormals();
  plane.computeBoundingSphere();

  const perimeter = [];
  const last = gridSize - 1;
  for (let x = 0; x < last; x++) perimeter.push(x);
  for (let z = 0; z < last; z++) perimeter.push(z * gridSize + last);
  for (let x = last; x > 0; x--) perimeter.push(last * gridSize + x);
  for (let z = last; z > 0; z--) perimeter.push(z * gridSize);

  const wallVertices = [], colors = [];
  const bottom = new THREE.Color('#2c2823');
  const top = new THREE.Color('#b5aa94');
  for (let i = 0; i < perimeter.length; i++) {
    const a = perimeter[i], b = perimeter[(i + 1) % perimeter.length];
    for (const [index, high] of [[a, true], [b, false], [b, true], [a, true], [a, false], [b, false]]) {
      wallVertices.push(xyz.getX(index), high ? xyz.getY(index) : -1.2, xyz.getZ(index));
      (high ? top : bottom).toArray(colors, colors.length);
    }
  }
  const skirtGeo = new THREE.BufferGeometry();
  skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(wallVertices, 3));
  skirtGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  skirtGeo.computeVertexNormals();

  const topoMat = new THREE.MeshStandardMaterial({
    map: topoTexture,
    roughness: 0.72,
    metalness: 0.08,
    emissive: 0x1e1812,
    emissiveIntensity: 0.35,
  });
  const terrain = new THREE.Mesh(plane, topoMat);
  group.add(terrain);

  const wallMat = new THREE.MeshLambertMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    emissive: 0x0c0b09,
  });
  const walls = new THREE.Mesh(skirtGeo, wallMat);
  group.add(walls);

  return {
    group,
    materials: [topoMat, wallMat],
    setHighlight(focus, t) {
      topoMat.emissiveIntensity = 0.12 + focus * 0.36 + Math.sin(t * 1.9) * 0.05 * focus;
    },
  };
}

/** Layer 4: Source orthophoto plate with A/B 3.2 m contrast square markers. */
function buildOrthophotoLayer(aerialTexture) {
  const group = new THREE.Group();

  const plateGeo = new THREE.BoxGeometry(extent, 0.9, extent);
  const edgeMat = new THREE.MeshStandardMaterial({color: 0x242a32, roughness: 0.5, metalness: 0.35});
  const topMat = new THREE.MeshBasicMaterial({map: aerialTexture});
  const bottomMat = new THREE.MeshStandardMaterial({color: 0x12151a, roughness: 0.7});
  const slab = new THREE.Mesh(plateGeo, [edgeMat, edgeMat, topMat, bottomMat, edgeMat, edgeMat]);
  group.add(slab);

  const rimGeo = new THREE.EdgesGeometry(plateGeo);
  const rimMat = new THREE.LineBasicMaterial({color: 0x7b8898, transparent: true, opacity: 0.65});
  group.add(new THREE.LineSegments(rimGeo, rimMat));

  // Highlight A (roof) & B (road) 3.2 m audit frames on the orthophoto plate.
  function makeTargetFrame(x, z, hex) {
    const frameGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(5.8, 0.25, 5.8));
    const frameMat = new THREE.LineBasicMaterial({color: hex, transparent: true, opacity: 0.95});
    const frame = new THREE.LineSegments(frameGeo, frameMat);
    frame.position.set(x, 0.62, z);
    return {frame, frameMat};
  }
  const sqA = makeTargetFrame(-8.5, -2.5, 0xf29a74);
  const sqB = makeTargetFrame(-2.0, 4.0, 0x85dcf0);
  group.add(sqA.frame, sqB.frame);

  return {
    group,
    materials: [edgeMat, topMat, bottomMat, rimMat, sqA.frameMat, sqB.frameMat],
    setHighlight(focus, t) {
      rimMat.opacity = 0.4 + focus * 0.52;
      const pulse = 0.68 + 0.32 * Math.sin(t * 2.5);
      sqA.frameMat.opacity = focus * pulse + 0.25;
      sqB.frameMat.opacity = focus * pulse + 0.25;
    },
  };
}

/** 4 corner vertical alignment pillars connecting bottom Layer 1 to top Layer 4. */
function buildGuidePillars() {
  const pts = [];
  for (const x of [-half, half]) {
    for (const z of [-half, half]) {
      pts.push(x, 0, z, x, 1, z);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const mat = new THREE.LineBasicMaterial({
    color: 0x7d8896,
    transparent: true,
    opacity: 0,
  });
  const lines = new THREE.LineSegments(geo, mat);
  return {lines, geo, mat};
}

export function mountStudyRelief() {
  const story = document.querySelector('#mountain-story');
  const stickyStage = document.querySelector('.mt-stage');
  const stage = document.querySelector('#relief-stage');
  const poster = document.querySelector('#relief-poster');
  const scaleBar = document.querySelector('#terrain-scale');
  const reset = document.querySelector('#relief-reset');
  const help = document.querySelector('#relief-help');
  const chars = [...document.querySelectorAll('#mt-title .mt-ch')];
  const cards = [0, 1, 2, 3].map(i => document.querySelector(`.mt-card[data-mt-layer="${i}"]`));
  const jumpButtons = [0, 1, 2, 3].map(i => document.querySelector(`.mt-steps button[data-mt-jump="${i}"]`));
  const connPaths = [0, 1, 2, 3].map(i => document.querySelector(`#mt-connectors path[data-conn="${i}"]`));
  const connDots = [0, 1, 2, 3].map(i => document.querySelector(`#mt-connectors circle[data-dot="${i}"]`));
  const connectorSvg = document.querySelector('#mt-connectors');

  if (!story || !stickyStage || !stage) return;

  let renderer, meshScene, camera;
  let layers = [], pillars = null, dirLight = null;
  let normHeights = null, normRanks = null;
  let ready = false, inView = false, rafId = 0;
  let yaw = startYaw, smoothYaw = startYaw, activeYaw = startYaw;
  let dragging = null, userRotated = false;
  let targetScroll = 0, smoothScroll = 0;
  let lastTick = performance.now();
  const anchorVec = new THREE.Vector3();

  function sampleGrid(grid, x, z) {
    const u = clamp01((x + half) / extent) * (gridSize - 1);
    const v = clamp01((z + half) / extent) * (gridSize - 1);
    const ix = Math.min(gridSize - 2, Math.floor(u));
    const iz = Math.min(gridSize - 2, Math.floor(v));
    const fx = u - ix, fz = v - iz;
    const row0 = iz * gridSize, row1 = (iz + 1) * gridSize;
    return (
      (1 - fx) * (1 - fz) * grid[row0 + ix] +
      fx * (1 - fz) * grid[row0 + ix + 1] +
      (1 - fx) * fz * grid[row1 + ix] +
      fx * fz * grid[row1 + ix + 1]
    );
  }

  function layerAnchorLocal(i, isLeftCard, yawAngle) {
    const rightX = Math.cos(yawAngle), rightZ = -Math.sin(yawAngle);
    const frontX = Math.sin(yawAngle), frontZ = Math.cos(yawAngle);
    const sideSign = isLeftCard ? -1 : 1;
    // Aim 20.6 deg toward the camera-facing front rim so anchors stay continuous over 360 deg without back-face occlusion.
    const cosA = 0.936, sinA = 0.352;
    const dx = sideSign * rightX * cosA + frontX * sinA;
    const dz = sideSign * rightZ * cosA + frontZ * sinA;
    const t = half / Math.max(Math.abs(dx), Math.abs(dz));
    const bx = t * dx, bz = t * dz;

    let localY = 0.0;
    if (i === 0) {
      localY = -0.5;
    } else if (i === 1) {
      localY = normRanks ? sampleGrid(normRanks, bx, bz) * 10.5 : 3.5;
    } else if (i === 2) {
      const topY = normHeights ? (0.8 + sampleGrid(normHeights, bx, bz) * 14.5) : 6.0;
      localY = (-1.2 + topY) * 0.55;
    }
    return [bx, localY, bz];
  }

  function computeScrollProgress() {
    const rect = story.getBoundingClientRect();
    const scrollable = Math.max(1, story.offsetHeight - window.innerHeight);
    targetScroll = clamp01(-rect.top / scrollable);
  }

  function updateCalloutsAndTitle(p) {
    // Progressive letter mask sweep for "How It Works".
    const titleSpan = clamp01((p - 0.04) / 0.46);
    chars.forEach(ch => {
      const idx = Number(ch.dataset.i || 0);
      const charReveal = smoothstep(idx * 0.08, idx * 0.08 + 0.34, titleSpan);
      ch.style.opacity = String(0.06 + charReveal * 0.94);
      ch.style.transform = `translate3d(0, ${(1 - charReveal) * 8}px, 0)`;
      ch.style.filter = charReveal > 0.95 ? 'none' : `blur(${((1 - charReveal) * 3.5).toFixed(2)}px)`;
    });

    // Determine currently focused scroll layer band (-1 when collapsed at p < 0.16).
    let activeIdx = -1;
    for (let i = 0; i < LAYER_THRESHOLDS.length; i++) {
      if (p >= LAYER_THRESHOLDS[i]) activeIdx = i;
    }

    cards.forEach((card, i) => {
      if (!card) return;
      const reveal = smoothstep(LAYER_THRESHOLDS[i] - 0.04, LAYER_THRESHOLDS[i] + 0.08, p);
      card.classList.toggle('is-visible', reveal > 0.05);
      card.classList.toggle('is-active', i === activeIdx);
      card.style.setProperty('--mt-reveal', reveal.toFixed(3));
    });

    jumpButtons.forEach((btn, i) => {
      if (!btn) return;
      btn.setAttribute('aria-selected', String(i === activeIdx));
      btn.classList.toggle('is-revealed', p >= LAYER_THRESHOLDS[i]);
    });

    return activeIdx;
  }

  function updateConnectors(p, activeIdx, yawAngle = activeYaw) {
    if (!connectorSvg || !ready || !camera || window.innerWidth < 960) return;
    const stageRect = stickyStage.getBoundingClientRect();
    const canvasRect = stage.getBoundingClientRect();
    if (!stageRect.width || !stageRect.height || !canvasRect.width) return;

    connectorSvg.setAttribute('viewBox', `0 0 ${stageRect.width} ${stageRect.height}`);
    const expand = smoothstep(0.05, 0.25, p);

    for (let i = 0; i < layers.length; i++) {
      const card = cards[i], path = connPaths[i], dot = connDots[i];
      if (!card || !path || !dot) continue;
      const reveal = smoothstep(LAYER_THRESHOLDS[i] - 0.03, LAYER_THRESHOLDS[i] + 0.09, p);
      const visible = expand > 0.35 && reveal > 0.06;

      path.classList.toggle('is-active', i === activeIdx);
      dot.classList.toggle('is-active', i === activeIdx);
      path.style.opacity = visible ? String(reveal) : '0';
      dot.style.opacity = visible ? String(reveal) : '0';
      if (!visible) continue;

      const isLeftCard = i === 0 || i === 2;
      const [bx, localY, bz] = layerAnchorLocal(i, isLeftCard, yawAngle);
      anchorVec.set(bx, layers[i].group.position.y + localY, bz).project(camera);
      const bestX = canvasRect.left - stageRect.left + (anchorVec.x * 0.5 + 0.5) * canvasRect.width;
      const bestY = canvasRect.top - stageRect.top + (-anchorVec.y * 0.5 + 0.5) * canvasRect.height;

      const cardRect = card.getBoundingClientRect();
      const startX = isLeftCard ? cardRect.right - stageRect.left : cardRect.left - stageRect.left;
      const startY = (cardRect.top + cardRect.height * 0.5) - stageRect.top;
      const stem = isLeftCard ? 26 : -26;
      const cornerX = Math.abs(bestX - startX) > 36 ? startX + stem : (startX + bestX) * 0.5;
      path.setAttribute('d', `M ${startX.toFixed(1)} ${startY.toFixed(1)} L ${cornerX.toFixed(1)} ${startY.toFixed(1)} L ${bestX.toFixed(1)} ${bestY.toFixed(1)}`);
      dot.setAttribute('cx', bestX.toFixed(1));
      dot.setAttribute('cy', bestY.toFixed(1));
    }
  }

  function jumpToLayer(index) {
    const targetP = Math.min(0.96, LAYER_THRESHOLDS[index] + 0.07);
    const top = story.offsetTop + targetP * Math.max(0, story.offsetHeight - window.innerHeight);
    window.scrollTo({top, behavior: reduced.matches ? 'instant' : 'smooth'});
  }

  jumpButtons.forEach((btn, i) => btn?.addEventListener('click', () => jumpToLayer(i)));
  cards.forEach((card, i) => card?.addEventListener('click', () => jumpToLayer(i)));

  function tick(now) {
    rafId = 0;
    const dt = Math.min(0.05, (now - lastTick) / 1000);
    lastTick = now;
    if (!inView || document.hidden || document.querySelector('#hero')?.hidden) return;

    computeScrollProgress();
    if (reduced.matches) {
      smoothScroll = targetScroll;
      smoothYaw = yaw;
    } else {
      const k = 1 - Math.exp(-dt * 9);
      smoothScroll += (targetScroll - smoothScroll) * k;
      smoothYaw += (yaw - smoothYaw) * (1 - Math.exp(-dt * 10));
    }

    const activeIdx = updateCalloutsAndTitle(smoothScroll);

    if (ready) {
      const timeSec = now * 0.001;
      const expand = smoothstep(0.05, 0.25, smoothScroll);
      const idleSway = !dragging && !reduced.matches ? Math.sin(timeSec * 0.55) * 0.08 : 0;
      const currentYaw = smoothYaw + idleSway;
      activeYaw = currentYaw;

      // Interpolate each mountain layer's Y position & highlight focus.
      for (let i = 0; i < layers.length; i++) {
        layers[i].group.position.y = THREE.MathUtils.lerp(COLLAPSED_Y[i], EXPANDED_Y[i], expand);
        const isActive = activeIdx === -1 ? (i === 3 ? 1 : 0.25) : (i === activeIdx ? 1.0 : 0.44);
        layers[i].setHighlight(isActive, timeSec);
      }

      if (pillars) {
        const yBottom = layers[0].group.position.y - 1.2;
        const ySpan = (layers[3].group.position.y - 0.4) - yBottom;
        pillars.lines.position.y = yBottom;
        pillars.lines.scale.y = Math.max(0.01, ySpan);
        pillars.mat.opacity = expand * 0.28;
      }

      const orbitRadius = 174;
      const camY = THREE.MathUtils.lerp(136, 118, expand);
      const lookY = THREE.MathUtils.lerp(0.0, 2.5, expand);
      camera.position.set(orbitRadius * Math.sin(currentYaw), camY, orbitRadius * Math.cos(currentYaw));
      camera.lookAt(0, lookY, 0);
      camera.updateMatrixWorld();

      renderer.render(meshScene, camera);
      updateConnectors(smoothScroll, activeIdx, currentYaw);
    }

    if (!reduced.matches) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function requestTick() {
    if (!rafId && inView && !document.hidden && !document.querySelector('#hero')?.hidden) {
      lastTick = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  function stopTick() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    if (inView) requestTick();
    else stopTick();
  }, {threshold: 0.01}).observe(story);

  window.addEventListener('scroll', () => {
    computeScrollProgress();
    if (reduced.matches) {
      const activeIdx = updateCalloutsAndTitle(targetScroll);
      requestTick();
      if (ready) updateConnectors(targetScroll, activeIdx);
    } else {
      requestTick();
    }
  }, {passive: true});

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopTick();
    else requestTick();
  });

  window.addEventListener('elevora:overview-shown', () => {
    computeScrollProgress();
    requestTick();
  });

  async function start() {
    try {
      renderer = new THREE.WebGLRenderer({alpha: true, antialias: true, powerPreference: 'low-power'});
      const loader = new THREE.TextureLoader();
      const [heightsBuf, topo, aerial] = await Promise.all([
        fetch(asset('study-heights.bin')).then(r => {
          if (!r.ok) throw new Error('Study heights unavailable');
          return r.arrayBuffer();
        }),
        loader.loadAsync(asset('study-contours.webp')),
        loader.loadAsync(asset('study-aerial.webp')),
      ]);
      if (heightsBuf.byteLength !== gridSize * gridSize * 2) throw new Error('Invalid heights size');
      const heights = new Uint16Array(heightsBuf);
      let minH = Infinity, maxH = -Infinity;
      for (let i = 0; i < heights.length; i++) {
        if (heights[i] < minH) minH = heights[i];
        if (heights[i] > maxH) maxH = heights[i];
      }
      const rangeH = Math.max(1, maxH - minH);
      const ranked = buildRanks(heights);
      normHeights = Float32Array.from(heights, h => clamp01((h - minH) / rangeH));
      normRanks = ranked;

      meshScene = new THREE.Scene();
      camera = new THREE.OrthographicCamera(-80, 80, 72, -72, 1, 520);

      for (const tex of [aerial, topo]) {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
      }

      const l0 = buildFootprintsLayer(heights, minH, rangeH);
      const l1 = buildRankLayer(ranked);
      const l2 = buildMountainLayer(heights, minH, rangeH, topo);
      const l3 = buildOrthophotoLayer(aerial);
      layers = [l0, l1, l2, l3];
      layers.forEach(l => meshScene.add(l.group));

      pillars = buildGuidePillars();
      meshScene.add(pillars.lines);

      meshScene.add(new THREE.AmbientLight(0xdce5f0, 1.45));
      dirLight = new THREE.DirectionalLight(0xfff4e0, 1.75);
      dirLight.position.set(-60, 150, 70);
      meshScene.add(dirLight);
      const rimLight = new THREE.DirectionalLight(0x7acde2, 0.72);
      rimLight.position.set(80, 40, -90);
      meshScene.add(rimLight);

      const canvas = renderer.domElement;
      canvas.tabIndex = 0;
      canvas.setAttribute('role', 'group');
      canvas.setAttribute('aria-label', 'Exploded 3D elevation stack. Drag horizontally or use Left and Right arrow keys to rotate.');
      stage.append(canvas);
      renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
      ready = true;
      stage.classList.add('has-surface');

      function resize() {
        const width = stage.clientWidth, height = stage.clientHeight;
        if (!width || !height) return;
        const aspect = width / height;
        const halfHeight = Math.max(70, 72 / aspect);
        camera.left = -aspect * halfHeight;
        camera.right = aspect * halfHeight;
        camera.top = halfHeight;
        camera.bottom = -halfHeight;
        camera.updateProjectionMatrix();
        if (scaleBar) {
          scaleBar.style.setProperty('--bar-length', (20 * width / (camera.right - camera.left)) + 'px');
          scaleBar.hidden = false;
        }
        renderer.setSize(width, height, false);
        requestTick();
      }
      new ResizeObserver(resize).observe(stage);
      resize();

      function syncReset() {
        if (reset) reset.hidden = !userRotated;
        if (help) help.textContent = userRotated ? 'Custom angle · ← →' : 'Drag to rotate · ← →';
      }

      reset?.addEventListener('click', () => {
        yaw = startYaw;
        userRotated = false;
        syncReset();
        canvas.focus({preventScroll: true});
        requestTick();
      });

      canvas.addEventListener('keydown', e => {
        if (e.key === 'Home') {
          yaw = startYaw;
          userRotated = false;
        } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          yaw += e.key === 'ArrowLeft' ? -0.14 : 0.14;
          userRotated = true;
        } else {
          return;
        }
        e.preventDefault();
        syncReset();
        requestTick();
      });

      canvas.addEventListener('pointerdown', e => {
        if (!e.isPrimary || e.button !== 0) return;
        dragging = {id: e.pointerId, x: e.clientX};
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener('pointermove', e => {
        if (dragging?.id !== e.pointerId) return;
        yaw -= (e.clientX - dragging.x) * 0.008;
        dragging.x = e.clientX;
        userRotated = true;
        syncReset();
        requestTick();
      });
      canvas.addEventListener('pointerup', e => {
        if (dragging?.id === e.pointerId) dragging = null;
      });
      canvas.addEventListener('pointercancel', e => {
        if (dragging?.id === e.pointerId) dragging = null;
      });
      canvas.addEventListener('lostpointercapture', () => { dragging = null; });

      canvas.addEventListener('webglcontextlost', () => {
        ready = false;
        stopTick();
        stage.classList.remove('has-surface');
        canvas.hidden = true;
        if (scaleBar) scaleBar.hidden = true;
      });

      computeScrollProgress();
      requestTick();
    } catch {
      renderer?.dispose();
      updateCalloutsAndTitle(1);
    }
  }

  start();
}
