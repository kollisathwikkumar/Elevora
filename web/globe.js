import * as THREE from 'three';

export function mountGlobe(container) {
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    powerPreference: 'high-performance',
  });
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(dpr);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
  camera.position.set(0, 0, 4.6);

  const root = new THREE.Group();
  root.rotation.x = 0.22;
  root.rotation.z = -0.08;
  // Orient Earth so Europe / Africa / Middle East / Asia face the camera initially
  root.rotation.y = -2.35;
  scene.add(root);

  const loader = new THREE.TextureLoader();
  const colorMap = loader.load('/web/assets/earth-map.jpg');
  colorMap.colorSpace = THREE.SRGBColorSpace;
  colorMap.anisotropy = 8;

  const specularMap = loader.load('/web/assets/earth-specular.jpg');
  const cloudsMap = loader.load('/web/assets/earth-clouds.png');
  cloudsMap.colorSpace = THREE.SRGBColorSpace;

  // Lighting matching natural sunlit side + soft twilight limb
  const ambient = new THREE.AmbientLight(0xdbe7ff, 0.28);
  scene.add(ambient);

  const sun = new THREE.DirectionalLight(0xfff8ee, 2.35);
  sun.position.set(-2.4, 1.4, 2.6);
  scene.add(sun);

  const rimFill = new THREE.DirectionalLight(0x5d8fc4, 0.45);
  rimFill.position.set(2.5, -1.0, -1.8);
  scene.add(rimFill);

  // Earth surface
  const earthGeo = new THREE.SphereGeometry(1, 72, 72);
  const earthMat = new THREE.MeshPhongMaterial({
    map: colorMap,
    specularMap,
    specular: new THREE.Color(0x3a5878),
    shininess: 18,
    bumpMap: specularMap,
    bumpScale: 0.015,
  });
  const earthMesh = new THREE.Mesh(earthGeo, earthMat);
  root.add(earthMesh);

  // Soft drifting cloud layer
  const cloudGeo = new THREE.SphereGeometry(1.009, 64, 64);
  const cloudMat = new THREE.MeshPhongMaterial({
    map: cloudsMap,
    transparent: true,
    opacity: 0.38,
    depthWrite: false,
  });
  const cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
  root.add(cloudMesh);

  // Subtle atmospheric limb halo (Fresnel rim glow)
  const atmosGeo = new THREE.SphereGeometry(1.065, 64, 64);
  const atmosMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vPosView;
      void main() {
        vNormalView = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vPosView = -mv.xyz;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      varying vec3 vNormalView;
      varying vec3 vPosView;
      void main() {
        vec3 n = normalize(vNormalView);
        vec3 v = normalize(vPosView);
        float rim = pow(clamp(0.68 - dot(n, v), 0.0, 1.0), 3.4);
        vec3 col = vec3(0.46, 0.68, 0.92);
        gl_FragColor = vec4(col, rim * 0.55);
      }
    `,
  });
  scene.add(new THREE.Mesh(atmosGeo, atmosMat));

  // Inner soft atmospheric edge tint
  const innerRimGeo = new THREE.SphereGeometry(1.003, 64, 64);
  const innerRimMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `
      varying vec3 vNormalView;
      varying vec3 vPosView;
      void main() {
        vNormalView = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vPosView = -mv.xyz;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      varying vec3 vNormalView;
      varying vec3 vPosView;
      void main() {
        vec3 n = normalize(vNormalView);
        vec3 v = normalize(vPosView);
        float fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);
        gl_FragColor = vec4(0.55, 0.76, 0.96, fresnel * 0.34);
      }
    `,
  });
  scene.add(new THREE.Mesh(innerRimGeo, innerRimMat));

  function resize() {
    const rect = container.getBoundingClientRect();
    const size = Math.max(120, Math.round(Math.min(rect.width || 520, rect.height || 520)));
    renderer.setSize(size, size, false);
  }

  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let rafId = 0;
  let active = false;
  let scrollBoost = 0;

  function renderFrame() {
    if (!active) return;
    if (!reducedMotion.matches) {
      root.rotation.y += 0.0016 + scrollBoost;
      cloudMesh.rotation.y += 0.00035;
      scrollBoost *= 0.92;
    }
    renderer.render(scene, camera);
    rafId = requestAnimationFrame(renderFrame);
  }

  return {
    setVisible(visible) {
      if (visible === active) return;
      active = visible;
      if (active) {
        resize();
        renderFrame();
      } else {
        cancelAnimationFrame(rafId);
      }
    },
    nudge(delta) {
      scrollBoost = Math.max(-0.014, Math.min(0.014, scrollBoost + delta * 0.00016));
    },
  };
}
