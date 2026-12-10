import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
import {buildObjects} from './objects.js';

const FLOOR = -.007;

export class TerrainView {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({antialias:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.canvas = this.renderer.domElement;
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('aria-label','Interactive textured elevation surface');
    host.replaceChildren(this.canvas);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#282927');
    this.camera = new THREE.PerspectiveCamera(48,1,.005,100);
    this.orbit = new OrbitControls(this.camera, this.canvas);
    this.dirty = true;
    this.slopeAware = {value: true};
    this.orbit.addEventListener('change', () => { this.dirty = true; });
    this.orbit.addEventListener('start', () => { this.viewMoved = true; });
    this.orbit.enableDamping = true;
    this.orbit.maxPolarAngle = Math.PI*.5;
    this.keys = new Set();
    this.fly = false;
    this.active = true;
    this.lastTime = performance.now();
    this.ticket = 0;
    this.camera.rotation.order = 'YXZ';
    this.canvas.addEventListener('click', () => {
      if (this.fly && document.pointerLockElement !== this.canvas) {
        Promise.resolve(this.canvas.requestPointerLock()).catch(() => {});
      }
    });
    this._onMouseMove = e => {
      if (this.fly && document.pointerLockElement === this.canvas) {
        this.dirty = true;
        this.camera.rotation.y -= e.movementX * .002;
        this.camera.rotation.x = THREE.MathUtils.clamp(this.camera.rotation.x - e.movementY*.002,-1.52,1.52);
      }
    };
    this._onKeyDown = e => {
      if (!this.fly || !this.active || document.pointerLockElement !== this.canvas) return;
      if (/^[wasdqe]$/i.test(e.key)) { e.preventDefault(); this.keys.add(e.key.toLowerCase()); }
    };
    this._onKeyUp = e => this.keys.delete(e.key.toLowerCase());
    this._onClearKeys = () => this.keys.clear();
    document.addEventListener('mousemove', this._onMouseMove);
    document.addEventListener('keydown', this._onKeyDown);
    document.addEventListener('keyup', this._onKeyUp);
    document.addEventListener('pointerlockchange', this._onClearKeys);
    window.addEventListener('blur', this._onClearKeys);
    this.resize = new ResizeObserver(() => {
      if (!host.clientWidth || !host.clientHeight) return;
      this.renderer.setSize(host.clientWidth, host.clientHeight, false);
      this.camera.aspect = host.clientWidth / host.clientHeight;
      this.camera.updateProjectionMatrix();
      if (!this.viewMoved && !this.fly) this.reset();
      this.dirty = true;
    });
    this.resize.observe(host);
    this.reset();
    this.renderer.setAnimationLoop((now) => {
      const elapsed = Math.min((now-this.lastTime)/1000,.05);
      this.lastTime = now;
      if (!this.active || !this.host.clientWidth) return;
      if (this.fly) this.move(elapsed);
      else this.orbit.update();
      if (this.dirty) {
        this.renderer.render(this.scene,this.camera);
        this.dirty = false;
      }
    });
  }

  reset() {
    this.dirty = true;
    this.viewMoved = false;
    const bounds = new THREE.Box3();
    for (const layer of [this.objects, this.mesh, this.base, this.skirt, this.crowns]) {
      if (layer) bounds.expandByObject(layer);
    }
    if (bounds.isEmpty()) return;
    const centre = bounds.getCenter(this.orbit.target);
    const eye = new THREE.Vector3(.8, .82, 1).normalize();
    const right = new THREE.Vector3().crossVectors(this.camera.up, eye).normalize();
    const up = new THREE.Vector3().crossVectors(eye, right);
    const tanY = .90 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const tanX = tanY * this.camera.aspect;
    let left = Infinity, rightEdge = -Infinity, bottom = Infinity, top = -Infinity;
    // A tilted footprint projects off-center. Fit its four frustum planes together.
    for (const x of [bounds.min.x, bounds.max.x]) {
      for (const y of [bounds.min.y, bounds.max.y]) {
        for (const z of [bounds.min.z, bounds.max.z]) {
          const point = new THREE.Vector3(x, y, z).sub(centre);
          const depth = point.dot(eye), u = point.dot(right), v = point.dot(up);
          left = Math.min(left, u - depth*tanX);
          rightEdge = Math.max(rightEdge, u + depth*tanX);
          bottom = Math.min(bottom, v - depth*tanY);
          top = Math.max(top, v + depth*tanY);
        }
      }
    }
    const distance = Math.max(this.camera.near*2, (rightEdge-left)/(2*tanX), (top-bottom)/(2*tanY));
    centre.addScaledVector(right, (rightEdge+left)/2).addScaledVector(up, (top+bottom)/2);
    this.camera.position.copy(centre).addScaledVector(eye, distance);
    this.camera.lookAt(centre);
    this.orbit.update();
  }

  frameLayer(url) {
    const source = url.split('/image/')[0];
    if (!this.fly && (this.source !== source || !this.viewMoved)) this.reset();
    this.source = source;
  }

  visible(active) {
    this.active = active;
    this.dirty = true;
    if (!active) {
      this.keys.clear();
      if (document.pointerLockElement === this.canvas) document.exitPointerLock();
    }
  }

  toggleFly() {
    this.fly = !this.fly;
    this.orbit.enabled = !this.fly;
    if (!this.fly) {
      if (document.pointerLockElement === this.canvas) document.exitPointerLock();
      this.reset();
    }
    return this.fly;
  }

  move(seconds) {
    if (!this.keys.size) return;
    this.dirty = true;
    const yaw = this.camera.rotation.y;
    const forward = Number(this.keys.has('w')) - Number(this.keys.has('s'));
    const right = Number(this.keys.has('d')) - Number(this.keys.has('a'));
    const vertical = Number(this.keys.has('e')) - Number(this.keys.has('q'));
    const rate = .64 * seconds;
    this.camera.position.x += rate * (right*Math.cos(yaw) - forward*Math.sin(yaw));
    this.camera.position.z += rate * (-right*Math.sin(yaw) - forward*Math.cos(yaw));
    this.camera.position.y = Math.max(.02,this.camera.position.y + rate*vertical);
  }

  setScale(scale) {
    this.dirty = true;
    this.exaggeration = scale;
    if (this.mesh) this.mesh.scale.y = scale;
    if (this.crowns) this.crowns.scale.y = scale;
    if (this.objects) this.objects.scale.y = scale;
    if (this.skirt) {
      const positions = this.skirt.geometry.getAttribute('position');
      for (let i=0; i<this.edgeHeights.length; i++) positions.setY(2*i, this.edgeHeights[i]*scale);
      positions.needsUpdate = true;
      this.skirt.geometry.computeBoundingSphere();
    }
  }

  setAppearance(mode) {
    this.slopeAware.value = mode === 'slope-aware';
    this.dirty = true;
  }

  surfaceMaterial(texture, hasFoliage) {
    const material = new THREE.MeshBasicMaterial({map:texture, side:THREE.DoubleSide});
    if (hasFoliage) material.defines = {...material.defines, FOLIAGE_BASE:1};
    material.onBeforeCompile = shader => {
      shader.uniforms.slopeAware = this.slopeAware;
      shader.uniforms.toneLevel = {value: Math.max(0, Math.log2(Math.max(texture.image.width, texture.image.height)/64))};
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>
          varying vec3 surfaceNormal;
          #ifdef FOLIAGE_BASE
            attribute vec4 groundTone;
            varying vec4 groundColor;
          #endif`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          surfaceNormal = normal;
          #ifdef FOLIAGE_BASE
            groundColor = groundTone;
          #endif`);
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec3 surfaceNormal;
          uniform bool slopeAware;
          uniform float toneLevel;
          #ifdef FOLIAGE_BASE
            varying vec4 groundColor;
          #endif`)
        .replace('#include <map_fragment>', `#include <map_fragment>
          if (slopeAware) {
            vec3 n = normalize(surfaceNormal);
            float coverage = smoothstep(0.22, 0.65, abs(n.y));
            float light = 0.78 + 0.22 * dot(n, normalize(vec3(-0.55, 0.75, 0.36)));
            // Only the broad local tone is supported on poorly observed faces.
            vec3 tone = textureLod(map, vMapUv, toneLevel).rgb;
            vec3 shaded = mix(tone, vec3(dot(tone, vec3(.2126,.7152,.0722))), .28) * light;
            diffuseColor.rgb = mix(shaded, diffuseColor.rgb, coverage);
          }
          #ifdef FOLIAGE_BASE
            diffuseColor.rgb = mix(diffuseColor.rgb, sRGBTransferEOTF(vec4(groundColor.rgb,1.)).rgb, groundColor.a);
          #endif`);
    };
    return material;
  }

  createCrowns(positions, coordinates, spacing, texture) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions,3));
    geometry.setAttribute('aerialUv', new THREE.BufferAttribute(coordinates,2));
    const material = new THREE.ShaderMaterial({
      uniforms:{aerial:{value:texture}, spacing:{value:spacing}, viewportHeight:{value:1}},
      vertexShader:`attribute vec2 aerialUv;
        varying vec2 sampleUv;
        uniform float spacing, viewportHeight;
        void main() {
          sampleUv = aerialUv;
          vec4 eye = modelViewMatrix * vec4(position,1.);
          gl_Position = projectionMatrix * eye;
          gl_PointSize = clamp(.85 * spacing * viewportHeight * projectionMatrix[1][1] / max(.001,-eye.z), 1., 56.);
        }`,
      fragmentShader:`uniform sampler2D aerial;
        varying vec2 sampleUv;
        void main() {
          if (distance(gl_PointCoord,vec2(.5)) > .5) discard;
          gl_FragColor = vec4(texture2D(aerial,sampleUv).rgb,1.);
          #include <colorspace_fragment>
        }`
    });
    const crowns = new THREE.Points(geometry,material);
    crowns.onBeforeRender = renderer => { material.uniforms.viewportHeight.value = renderer.domElement.height; };
    return crowns;
  }

  addBase(width, depth, points, valid, n) {
    const thickness = .026;
    this.base = new THREE.Mesh(new THREE.BoxGeometry(width+.045, thickness, depth+.045),
      new THREE.MeshBasicMaterial({color:'#535451'}));
    this.base.position.y = FLOOR-thickness/2;

    const ring = [
      ...Array.from({length:n}, (_, i) => i),
      ...Array.from({length:n-1}, (_, i) => (i+2)*n-1),
      ...Array.from({length:n-1}, (_, i) => n*n-2-i),
      ...Array.from({length:n-2}, (_, i) => (n-2-i)*n),
    ];
    const wall = [], triangles = [];
    this.edgeHeights = [];
    for (let i=0; i<ring.length; i++) {
      const index = ring[i];
      const [x,y,z] = points.slice(3*index, 3*index+3);
      this.edgeHeights.push(y);
      wall.push(x,y,z,x,FLOOR,z);
      const next = (i+1)%ring.length;
      if (!valid || (valid[index] && valid[ring[next]])) {
        const a = 2*i, b = 2*next;
        triangles.push(a,a+1,b,b,a+1,b+1);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(wall,3));
    geometry.setIndex(triangles);
    this.skirt = new THREE.Mesh(geometry,
      new THREE.MeshBasicMaterial({color:'#434440',side:THREE.DoubleSide}));
    this.scene.add(this.base,this.skirt);
  }

  clearSurface() {
    const textures = new Set();
    for (const layer of [this.objects,this.mesh,this.base,this.skirt,this.crowns]) {
      if (!layer) continue;
      this.scene.remove(layer);
      layer.traverse(node => {
        node.geometry?.dispose();
        if (node.material?.map) textures.add(node.material.map);
        node.material?.dispose();
        if (node.isInstancedMesh) node.dispose();
      });
    }
    textures.forEach(texture => texture.dispose());
    this.objects = this.mesh = this.base = this.skirt = this.crowns = null;
  }

  dispose() {
    this.visible(false);
    this.renderer.setAnimationLoop(null);
    this.resize.disconnect();
    document.removeEventListener('mousemove', this._onMouseMove);
    document.removeEventListener('keydown', this._onKeyDown);
    document.removeEventListener('keyup', this._onKeyUp);
    document.removeEventListener('pointerlockchange', this._onClearKeys);
    window.removeEventListener('blur', this._onClearKeys);
    this.clearSurface();
    this.orbit.dispose();
    this.renderer.dispose();
  }

  async setObjects(data, geo, photoUrl, groundUrl, scale, relative, ticket) {
    this.ticket = ticket;
    this.active = true;
    const textures = await Promise.allSettled([photoUrl, groundUrl].map(url => new THREE.TextureLoader().loadAsync(url)));
    const failure = textures.find(result => result.status === 'rejected');
    if (failure || ticket !== this.ticket || !this.active) {
      textures.forEach(result => result.value?.dispose());
      if (failure) throw new Error('Could not load the modeled scene textures.');
      return;
    }
    for (const {value} of textures) {
      value.colorSpace = THREE.SRGBColorSpace;
      value.anisotropy = Math.min(16, this.renderer.capabilities.getMaxAnisotropy());
    }
    const group = buildObjects(data,geo,relative,textures[0].value,textures[1].value);
    this.clearSurface();
    this.objects = group;
    this.scene.add(group);
    this.setScale(this.exaggeration ?? Number(scale));
    this.frameLayer(photoUrl);
  }

  async setSurface(grid, geo, textureUrl, scale, relative, ticket) {
    this.ticket = ticket;
    this.active = true;
    const texture = await new THREE.TextureLoader().loadAsync(textureUrl);
    if (ticket !== this.ticket || !this.active) { texture.dispose(); return; }
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(16, this.renderer.capabilities.getMaxAnisotropy());
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    const span = Math.max(geo.width,geo.depth);
    const width = geo.width/span, depth = geo.depth/span;
    const zScale = relative ? .14 : 1/span;
    const n = grid.side;
    const geometry = new THREE.BufferGeometry();
    const points = new Float32Array(n*n*3), uv = new Float32Array(n*n*2);
    const foliage = grid.foliage;
    const groundTone = foliage ? new Uint8Array(n*n*4) : null;
    let crownCount = 0;
    if (foliage) for (let i=3; i<foliage.length; i+=4) if (foliage[i] & 4) crownCount++;
    const crownPositions = new Float32Array(crownCount*3), crownUv = new Float32Array(crownCount*2);
    let crownIndex = 0;
    const faces = new Uint32Array(6*(n-1)*(n-1));
    const valid = new Uint8Array(n*n);
    let used = 0;
    for (let row=0;row<n;row++) {
      for (let col=0;col<n;col++) {
        const i = row*n+col, u = (col+.5)/n, v = (row+.5)/n;
        valid[i] = Number.isFinite(grid.height[i]);
        points[3*i] = (u-.5)*width;
        points[3*i+1] = valid[i] ? grid.height[i]*zScale : 0;
        points[3*i+2] = (v-.5)*depth;
        uv[2*i] = u;
        uv[2*i+1] = 1-v;
        const flags = foliage?.[4*i+3] || 0;
        if (flags & 4) {
          crownPositions.set(points.subarray(3*i,3*i+3), 3*crownIndex);
          crownUv.set(uv.subarray(2*i,2*i+2), 2*crownIndex);
          crownIndex++;
        }
        if (flags & 1) {
          points[3*i+1] = 0;
          valid[i] = (flags & 2) !== 0;
          groundTone.set(foliage.subarray(4*i,4*i+3), 4*i);
          groundTone[4*i+3] = 255;
        }
      }
    }
    function triangle(a,b,c) {
      if (valid[a] && valid[b] && valid[c]) {
        // Ground beneath a crown may meet adjacent ground, but never bridge up to a roof.
        if (foliage && (groundTone[4*a+3] || groundTone[4*b+3] || groundTone[4*c+3]) &&
            Math.max(points[3*a+1],points[3*b+1],points[3*c+1]) > Math.max(width,depth)/n) return;
        faces[used++] = a; faces[used++] = b; faces[used++] = c;
      }
    }
    for (let row=0; row<n-1; row++) {
      for (let col=0; col<n-1; col++) {
        const a=row*n+col, b=a+1, c=a+n, d=c+1;
        // Connect the more level diagonal to avoid cutting across a ledge.
        if (valid[a] && valid[d] && (!valid[b] || !valid[c] ||
            Math.abs(grid.height[a]-grid.height[d]) < Math.abs(grid.height[b]-grid.height[c]))) {
          triangle(a,c,d); triangle(a,d,b);
        } else {
          triangle(a,c,b); triangle(b,c,d);
        }
      }
    }
    geometry.setAttribute('position',new THREE.BufferAttribute(points,3));
    geometry.setAttribute('uv',new THREE.BufferAttribute(uv,2));
    if (foliage) geometry.setAttribute('groundTone',new THREE.BufferAttribute(groundTone,4,true));
    geometry.setIndex(new THREE.BufferAttribute(faces.subarray(0,used),1));
    geometry.computeVertexNormals();
    this.clearSurface();
    this.mesh = new THREE.Mesh(geometry, this.surfaceMaterial(texture, Boolean(foliage)));
    this.crowns = crownCount ? this.createCrowns(crownPositions, crownUv, Math.sqrt(width*depth)/n, texture) : null;
    if (this.crowns) this.scene.add(this.crowns);
    this.addBase(width,depth,points,valid,n);
    this.scene.add(this.mesh);
    this.setScale(this.exaggeration ?? Number(scale));
    this.frameLayer(textureUrl);
  }
}
