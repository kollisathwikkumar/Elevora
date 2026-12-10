import * as THREE from 'three';

const asset = file => '/web/assets/relief/' + file;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const startAngle = .67;
const orbitRate = 2 * Math.PI / 120_000; // One revolution every two minutes of visible playback.
const gridSize = 161;
const extent = 89.4; // Pixel-centre span of the 448 × 448 study interior at 0.2 m/pixel.

function surfaceMesh(heights) {
  const plane = new THREE.PlaneGeometry(extent, extent, gridSize - 1, gridSize - 1);
  plane.rotateX(-Math.PI / 2);
  const xyz = plane.attributes.position;
  for (let i = 0; i < heights.length; i++) xyz.setY(i, heights[i] / 100 - 11);
  plane.computeVertexNormals();
  plane.computeBoundingSphere();

  // Close the cut edges of the tile down to a constant display datum.
  const perimeter = [];
  const last = gridSize - 1;
  for (let x = 0; x < last; x++) perimeter.push(x);
  for (let z = 0; z < last; z++) perimeter.push(z * gridSize + last);
  for (let x = last; x > 0; x--) perimeter.push(last * gridSize + x);
  for (let z = last; z > 0; z--) perimeter.push(z * gridSize);
  const wallVertices = [], colors = [];
  const bottom = new THREE.Color('#8d8370'), top = new THREE.Color('#d1c5ab');
  for (let i = 0; i < perimeter.length; i++) {
    const a = perimeter[i], b = perimeter[(i + 1) % perimeter.length];
    for (const [index, high] of [[a, true], [b, false], [b, true], [a, true], [a, false], [b, false]]) {
      wallVertices.push(xyz.getX(index), high ? xyz.getY(index) : 0, xyz.getZ(index));
      (high ? top : bottom).toArray(colors, colors.length);
    }
  }
  const skirt = new THREE.BufferGeometry();
  skirt.setAttribute('position', new THREE.Float32BufferAttribute(wallVertices, 3));
  skirt.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  skirt.computeVertexNormals();
  return {plane, skirt};
}

export function mountStudyRelief() {
  const stage = document.querySelector('#relief-stage');
  const poster = document.querySelector('#relief-poster');
  const help = document.querySelector('#relief-help');
  const reset = document.querySelector('#relief-reset');
  const scaleBar = document.querySelector('#terrain-scale');
  const buttons = [...document.querySelectorAll('[data-relief]')];
  let view = 'contours', yaw = startAngle, renderer, meshScene, camera, frame = 0;
  let ready = false, tween, dragging;
  let inView = false, lastFrameTime = null;
  const blend = {value: 0};
  const images = {contours: 'contour-view.webp', aerial: 'aerial-view.webp'};

  function draw(time) {
    frame = 0;
    if (!ready || !inView || document.hidden) return;
    if (lastFrameTime !== null) yaw += (time - lastFrameTime) * orbitRate;
    lastFrameTime = time;
    camera.position.set(172 * Math.sin(yaw), 132, 172 * Math.cos(yaw));
    camera.lookAt(0, 28, 0);
    renderer.render(meshScene, camera);
    requestDraw();
  }

  function requestDraw() {
    if (!frame && ready && inView && !document.hidden) frame = requestAnimationFrame(draw);
  }

  function syncPlayback() {
    cancelAnimationFrame(frame);
    frame = 0;
    lastFrameTime = null;
    requestDraw();
  }

  function updateHelp() {
    const layer = view === 'contours' ? '2 m contours' : 'Aerial texture';
    help.textContent = ready ? layer + ' · drag to rotate' : layer;
    reset.hidden = !ready;
  }

  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncPlayback();
  }).observe(stage);
  document.addEventListener('visibilitychange', syncPlayback);

  function setView(next) {
    view = next;
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.relief === next));
    poster.src = asset(images[next]);
    poster.alt = next === 'aerial' ? 'Aerial imagery draped over the French study reconstruction.' :
      'French study reconstruction shown with two-metre elevation contours.';
    const target = next === 'aerial' ? 1 : 0;
    tween?.kill();
    if (ready && window.gsap && !reduced.matches) {
      tween = window.gsap.to(blend, {value: target, duration: .36, ease: 'power2.out', onUpdate: requestDraw});
    } else {
      blend.value = target;
      requestDraw();
    }
    updateHelp();
  }
  buttons.forEach(button => button.addEventListener('click', () => setView(button.dataset.relief)));
  reduced.addEventListener('change', () => setView(view));

  async function start() {
    try {
      renderer = new THREE.WebGLRenderer({alpha:true, antialias:true, powerPreference:'low-power'});
      const loader = new THREE.TextureLoader();
      const [heights, topo, aerial] = await Promise.all([
        fetch(asset('study-heights.bin')).then(r => {
          if (!r.ok) throw new Error('Study relief unavailable');
          return r.arrayBuffer();
        }), loader.loadAsync(asset('study-contours.webp')), loader.loadAsync(asset('study-aerial.webp')),
      ]);
      if (heights.byteLength !== gridSize * gridSize * 2) throw new Error('Invalid relief dimensions');
      meshScene = new THREE.Scene();
      camera = new THREE.OrthographicCamera(-75,75,50,-50,1,450);
      for (const texture of [aerial, topo]) {
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
      }
      const material = new THREE.MeshLambertMaterial({map: topo});
      material.onBeforeCompile = shader => {
        shader.uniforms.uAerial = {value:aerial};
        shader.uniforms.uBlend = blend;
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <map_pars_fragment>', '#include <map_pars_fragment>\nuniform sampler2D uAerial;\nuniform float uBlend;')
          .replace('#include <map_fragment>', 'diffuseColor *= mix(texture2D(map,vMapUv),texture2D(uAerial,vMapUv),uBlend);');
      };
      const {plane, skirt} = surfaceMesh(new Uint16Array(heights));
      const surface = new THREE.Mesh(plane, material);
      surface.castShadow = true;
      meshScene.add(surface);
      const edges = new THREE.MeshLambertMaterial({vertexColors:true,side:THREE.DoubleSide});
      edges.onBeforeCompile = shader => {
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying float vHeight;')
          .replace('#include <begin_vertex>', '#include <begin_vertex>\nvHeight = position.y + 511.0;');
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nvarying float vHeight;')
          .replace('#include <color_fragment>', `#include <color_fragment>
            float band = abs(mod(vHeight + 1.0, 2.0) - 1.0);
            float line = 1.0 - smoothstep(0.0, max(fwidth(vHeight), 0.08), band);
            diffuseColor.rgb *= 1.0 - line * 0.26;`);
      };
      const cutEdges = new THREE.Mesh(skirt, edges);
      cutEdges.castShadow = true;
      meshScene.add(cutEdges);
      meshScene.add(new THREE.AmbientLight(0xffffff, 1.75));
      const light = new THREE.DirectionalLight(0xfff9ed, 1.48);
      light.position.set(-45,130,50);
      light.castShadow = true;
      light.shadow.mapSize.set(1024,1024);
      Object.assign(light.shadow.camera, {left:-96, right:96, top:96, bottom:-96, far:320});
      light.shadow.camera.updateProjectionMatrix();
      light.shadow.normalBias = .2;
      meshScene.add(light);
      const ground = new THREE.Mesh(new THREE.PlaneGeometry(320,320), new THREE.ShadowMaterial({opacity:.13}));
      ground.rotation.x = -Math.PI / 2;
      ground.position.y = -.25;
      ground.receiveShadow = true;
      meshScene.add(ground);
      // Only the camera orbits. The model and its cast shadow stay fixed.
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      light.shadow.autoUpdate = false;
      light.shadow.needsUpdate = true;
      const canvas = renderer.domElement;
      canvas.tabIndex = 0;
      canvas.setAttribute('role','group');
      canvas.setAttribute('aria-label','Study surface rotation. Drag horizontally or use the left and right arrow keys. Press Home to reset.');
      stage.append(canvas);
      const pixelRatio = Math.min(2, devicePixelRatio || 1);
      renderer.setPixelRatio(pixelRatio);
      ready = true;
      function resize() {
        const width = stage.clientWidth, height = stage.clientHeight;
        if (!width || !height) return;
        const aspect = width / height;
        const halfHeight = Math.max(66, 73 / aspect);
        camera.left = -aspect * halfHeight; camera.right = aspect * halfHeight;
        camera.top = halfHeight; camera.bottom = -halfHeight;
        camera.updateProjectionMatrix();
        scaleBar.style.setProperty('--bar-length', (20 * width / (camera.right - camera.left)) + 'px');
        scaleBar.hidden = false;
        renderer.setSize(width, height, false);
        requestDraw();
      }
      new ResizeObserver(resize).observe(stage);
      resize();
      stage.classList.add('has-surface');
      updateHelp();
      reset.addEventListener('click', () => { yaw = startAngle; canvas.focus({preventScroll:true}); });
      canvas.addEventListener('keydown', e => {
        if (e.key === 'Home') yaw = startAngle;
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') yaw += e.key === 'ArrowLeft' ? -.13 : .13;
        else return;
        e.preventDefault();
      });
      canvas.addEventListener('pointerdown', e => {
        if (!e.isPrimary || e.button !== 0) return;
        dragging = {id:e.pointerId, x:e.clientX};
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener('pointermove', e => {
        if (dragging?.id !== e.pointerId) return;
        yaw -= (e.clientX - dragging.x) * .008;
        dragging.x = e.clientX;
      });
      canvas.addEventListener('lostpointercapture', () => { dragging = null; });
      canvas.addEventListener('webglcontextlost', () => {
        ready = false; stage.classList.remove('has-surface'); canvas.hidden = true; scaleBar.hidden = true; updateHelp();
      });
    } catch {
      renderer?.dispose();
      // The layer controls also work with the two pre-rendered study views.
      updateHelp();
    }
  }
  start();
}
