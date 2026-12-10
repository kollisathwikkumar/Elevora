import * as T from 'three';

function randomSource(seed) {
  return () => { seed = (Math.imul(1664525,seed)+1013904223)>>>0; return seed/4294967296; };
}

// Transparent twig sprays retain a broken silhouette even when seen side-on.
function leafTexture() {
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=128;
  const ctx=canvas.getContext('2d'), random=randomSource(415);
  for(let k=0;k<7;k++){
    const x0=64,y0=115, x1=13+102*random(),y1=7+42*random();
    ctx.strokeStyle='#878774'; ctx.lineWidth=1.4;
    ctx.beginPath(); ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke();
    for(let j=1;j<=11;j++){
      const f=j/11, offset=(1-f*.66)*(j%2===0?1:-1)*10;
      const x=x0+(x1-x0)*f+offset, y=y0+(y1-y0)*f;
      const v=Math.round(165+90*random());
      ctx.fillStyle='rgb('+v+','+v+','+Math.round(v*.94)+')';
      ctx.beginPath();ctx.ellipse(x,y,3.1+random()*2,6+4*random(),offset*.065,0,Math.PI*2);ctx.fill();
    }
  }
  const tex=new T.CanvasTexture(canvas);tex.colorSpace=T.SRGBColorSpace;return tex;
}

function buildings(group,items,coord,zScale,photo,side,storey) {
  const roofs=[], uv=[], walls=[], colors=[], facadeUv=[];
  const touching = new Map();
  const edgeKey = (groupId, a, b) => {
    const ends = [a.join(','), b.join(',')].sort();
    return [groupId, ...ends].join('/');
  };
  for (const item of items) {
    if (item.attached_group == null || item.height == null) continue;
    for (const ring of item.rings) ring.forEach((point,j) => {
      const key = edgeKey(item.attached_group, point, ring[(j+1)%ring.length]);
      const neighbours = touching.get(key) || [];
      neighbours.push(item);
      touching.set(key, neighbours);
    });
  }
  for(const item of items){
    if(item.height == null) continue;
    const rings=item.rings.map(r=>r.map(([x,y])=>new T.Vector2(x,y)));
    const triangles=T.ShapeUtils.triangulateShape(rings[0],rings.slice(1)), verts=rings.flat();
    const h=item.height*zScale;
    const floors=Math.max(1,Math.min(18,Math.round(h/storey)));
    for(const tri of triangles) for(const i of tri) {
      const p=verts[i], [x,z]=coord(p.x,p.y); roofs.push(x,h,z);uv.push((p.x+.5)/side,1-(p.y+.5)/side);
    }
    for(const ring of rings) for(let j=0;j<ring.length;j++){
      const a=ring[j],b=ring[(j+1)%ring.length];
      let base=0;
      if (item.attached_group != null) {
        const neighbours = touching.get(edgeKey(item.attached_group, a.toArray(), b.toArray()));
        const adjacent = neighbours?.find(other => other !== item);
        if (adjacent) base = adjacent.height*zScale;
      }
      if (base >= h) continue;
      const [ax,az]=coord(a.x,a.y),[bx,bz]=coord(b.x,b.y);
      const angle=Math.atan2(bz-az,bx-ax);
      const tone=.54+.14*Math.cos(angle+.7);
      const bays=Math.max(1,Math.round(Math.hypot(bx-ax,bz-az)/(storey*1.55)));
      for(const [x,y,z] of [[ax,base,az],[ax,h,az],[bx,h,bz],[ax,base,az],[bx,h,bz],[bx,base,bz]]){
        walls.push(x,y,z);
        const t=tone*(y===0?.74:1);colors.push(t*.98,t*.95,t*.89);
        facadeUv.push(x===ax && z===az ? 0 : bays, y/h*floors);
      }
    }
  }
  function mesh(points, attr, vector, size, material){
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(points,3));
    g.setAttribute(attr,new T.Float32BufferAttribute(vector,size));
    group.add(new T.Mesh(g,material));return g;
  }
  mesh(roofs,'uv',uv,2,new T.MeshBasicMaterial({map:photo,side:T.DoubleSide}));
  const facade=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
  facade.onBeforeCompile = shader => {
    shader.vertexShader=shader.vertexShader.replace('#include <common>','#include <common>\nattribute vec2 bayUv; varying vec2 bay;')
      .replace('#include <begin_vertex>','#include <begin_vertex>\nbay = bayUv;');
    shader.fragmentShader=shader.fragmentShader.replace('#include <common>','#include <common>\nvarying vec2 bay;')
      .replace('#include <color_fragment>',`#include <color_fragment>
        vec2 p=fract(bay), fw=max(fwidth(bay),vec2(.003));
        vec2 opening=smoothstep(vec2(.13,.30)-fw,vec2(.13,.30)+fw,p)*
                     (1.-smoothstep(vec2(.85,.78)-fw,vec2(.85,.78)+fw,p));
        float glare=.5+.5*sin(floor(bay.x)*1.7+floor(bay.y)*.8);
        vec3 glass=mix(vec3(.095,.14,.17),vec3(.24,.32,.35),.52*p.y+.4*glare);
        float mullion=1.-smoothstep(.009,.009+fw.x,abs(p.x-.49));
        glass=mix(glass, diffuseColor.rgb*.82,mullion);
        float belt=1.-smoothstep(.015,.015+fw.y,p.y);
        diffuseColor.rgb=mix(diffuseColor.rgb*(1.-.13*belt),glass,opening.x*opening.y);`);
  };
  mesh(walls,'color',colors,3,facade).setAttribute('bayUv',new T.Float32BufferAttribute(facadeUv,2));
}

function vegetation(group,items,coord,zScale,dx,dz,shrub=false){
  if(!items.length)return;
  const limbs=[], sprays=[], shadowMatrices=[];
  const temp=new T.Object3D(), up=new T.Vector3(0,1,0), color=new T.Color();
  const leafCount=Math.max(64,Math.min(240,Math.floor(115000/items.length)));
  function branch(a,b,r){
    const delta=b.clone().sub(a);
    temp.position.copy(a).lerp(b,.5);temp.quaternion.setFromUnitVectors(up,delta.clone().normalize());
    temp.scale.set(r,delta.length(),r);temp.updateMatrix();limbs.push(temp.matrix.clone());
  }
  for(const item of items){
    const rand=randomSource(1+item.x*521+item.y);
    const [x,z]=coord(item.x,item.y);
    const rx=item.rx*dx,rz=item.ry*dz;
    // Limit shrub display height to its patch width. The sampled relief stays in the data.
    const h=shrub ? Math.min(item.height*zScale, 1.2*Math.min(rx,rz)) : item.height*zScale;
    const trunk=Math.min(h*.039,Math.min(rx,rz)*.105);
    const crownBase=shrub ? .04*h : h*(.22+.08*rand());
    const root=new T.Vector3(x,0,z), fork=new T.Vector3(x+rx*.08,crownBase,z-rz*.05);
    branch(root,fork,trunk);
    const [r,g,b]=item.color.map(c=>c/255);
    // Retain variation from the orthoimage, moderating blue shadow casts in foliage.
    color.setRGB(.60*r+.18,.67*g+.22,.46*b+.09,T.SRGBColorSpace);
    const clusters=[];
    for(let k=0;k<13;k++){
      const t=(k+.5)/13, angle=k*2.39996+rand()*.5;
      const width=Math.sqrt(1-Math.pow((t-.43)/.67,2))*.72;
      const end=new T.Vector3(x+rx*width*Math.cos(angle),h*((shrub ? .14 : .41)+(shrub ? .76 : .52)*t),z+rz*width*Math.sin(angle));
      const elbow=fork.clone().lerp(end,.54);elbow.y-=h*.06;
      branch(fork,elbow,trunk*(.36+.11*(1-t)));branch(elbow,end,trunk*.22);
      clusters.push(end);
    }
    for(let j=0;j<leafCount;j++){
      const c=clusters[j%clusters.length],angle=rand()*Math.PI*2;
      const rad=Math.sqrt(rand()), yy=(rand()-.5)*h*.21;
      temp.position.set(c.x+rx*.36*rad*Math.cos(angle),c.y+yy,c.z+rz*.36*rad*Math.sin(angle));
      temp.rotation.set((rand()-.5)*2.6,rand()*Math.PI*2,(rand()-.5)*2);
      temp.scale.set(rx*(.42+.22*rand()),Math.min(h*.21,(rx+rz)*.38),1);
      temp.updateMatrix();sprays.push([temp.matrix.clone(),color.clone().multiplyScalar(.75+.60*rand()+.20*(c.y/h))]);
    }
    temp.position.set(x,.00015,z);temp.rotation.set(-Math.PI/2,0,0);temp.scale.set(rx*2.3,rz*2.3,1);
    temp.updateMatrix();shadowMatrices.push(temp.matrix.clone());
  }
  const wood=new T.InstancedMesh(new T.CylinderGeometry(.52,1,1,7),new T.MeshLambertMaterial({color:0x756451}),limbs.length);
  limbs.forEach((m,i)=>wood.setMatrixAt(i,m));
  const leaves=new T.InstancedMesh(new T.PlaneGeometry(),new T.MeshLambertMaterial({
    map:leafTexture(),alphaTest:.30,side:T.DoubleSide,alphaToCoverage:true}),sprays.length);
  sprays.forEach(([m,c],i)=>{leaves.setMatrixAt(i,m);leaves.setColorAt(i,c);});
  const canvas=document.createElement('canvas');canvas.width=canvas.height=64;
  const ctx=canvas.getContext('2d'),grad=ctx.createRadialGradient(32,32,2,32,32,32);
  grad.addColorStop(0,'rgba(14,21,16,.43)');grad.addColorStop(1,'rgba(14,21,16,0)');
  ctx.fillStyle=grad;ctx.fillRect(0,0,64,64);
  const shadows=new T.InstancedMesh(new T.PlaneGeometry(),new T.MeshBasicMaterial({
    map:new T.CanvasTexture(canvas),transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}),shadowMatrices.length);
  shadowMatrices.forEach((m,i)=>shadows.setMatrixAt(i,m));group.add(wood,leaves,shadows);
}

export function buildObjects(data,geo,relative,photo,ground) {
  const group=new T.Group(),span=Math.max(geo.width,geo.depth);
  const width=geo.width/span,depth=geo.depth/span,side=data.side;
  const coord=(col,row)=>[((col+.5)/side-.5)*width,((row+.5)/side-.5)*depth];
  const scale = relative ? .14 : 1/span;
  const slab=new T.Mesh(new T.BoxGeometry(width+.012,.015,depth+.012),new T.MeshBasicMaterial({color:0x324757}));
  slab.position.y=-.008;group.add(slab);
  const plane=new T.Mesh(new T.PlaneGeometry(width,depth),new T.MeshBasicMaterial({map:ground}));
  plane.rotation.x=-Math.PI/2;group.add(plane);
  const sky=new T.HemisphereLight(0xfff9e9,0x929b82,1.65),sun=new T.DirectionalLight(0xfff7e8,1.5);
  sun.position.set(-1,2,.7);group.add(sky,sun);
  buildings(group,data.buildings,coord,scale,photo,side,relative ? .032 : 3.4/span);
  vegetation(group,data.trees,coord,scale,width/side,depth/side);
  vegetation(group,data.shrubs || [],coord,scale,width/side,depth/side,true);
  return group;
}
