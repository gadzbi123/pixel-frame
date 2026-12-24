// Light and shadow, shared by everything in a scene.
//
// Sunlight is a directional light. Three things can stand in its way:
//   near    shadow maps, four of them for ever larger parts of the view. The sun moves a little over its
//           own disc from sample to sample, so shadows are sharp at the foot and soft further out.
//   far     a distance field: a grid that knows how far away the nearest thing is. Walking through it
//           towards the sun gives soft shadows where the maps are too coarse. It also tells how much of the
//           sky a place sees, so things sit on the ground instead of floating over it.
//   above   clouds, which drift over the land together with their shadows.
import { THREE } from './stage.js';

const SIZE = 4096, PARTS = 4;                                    // the maps share one texture, two by two
const GRID = [128, 64, 128], LEVELS = 3, REACH = 16;             // cells across, grids inside each other, cells it looks around

export const cloudy = clouds => clouds ? `
// Clouds at one height, as a cover from 0 to 1 over the plan p (metres). Two copies drift, half a loop apart,
// and each fades out before it jumps back.
const float CLOUDS_AT = ${clouds.height.toFixed(1)};
float cover(vec2 p, float blur) {
  float a = fract(time), b = fract(time + .5), w = .5 - .5*cos(TURN*a), v = 1. - w;
  vec2 move = vec2(${clouds.drift.map(v => v.toFixed(2)).join(', ')}), q = (p - move*(a - .5))/${clouds.size.toFixed(1)}, k = (p - move*(b - .5))/${clouds.size.toFixed(1)};
  vec4 f = textureLod(noise, vec3(q*.25, .37), blur)*w + textureLod(noise, vec3(k*.25, .37), blur)*v;
  vec4 g = textureLod(noise, vec3(q*.9, .71), blur)*w + textureLod(noise, vec3(k*.9, .71), blur)*v;
  float n = .5 + (f.r*.62 + g.g*.30 + g.b*.16 - .54)/sqrt(w*w + v*v);
  return smoothstep(${(1 - clouds.cover - .10).toFixed(3)}, ${(1 - clouds.cover + .14).toFixed(3)}, n);
}
float underClouds(vec3 at) {
  float n = cover(at.xz + sun.xz/max(sun.y, .06)*(CLOUDS_AT - at.y), 1.5);
  ${clouds.clear ? `n *= smoothstep(.55, 1., length(at.xz - vec2(${clouds.clear[0].toFixed(1)}, ${clouds.clear[1].toFixed(1)}))/${clouds.clear[2].toFixed(1)});  // the sun always finds its way here` : ''}
  return mix(1., ${(clouds.dark ?? .22).toFixed(3)}, n);
}` : 'float underClouds(vec3 at) { return 1.; }';

// lamps: [{at, color, size}], small lights such as windows, lanterns and lava. fill: more directional lights
// without shadows of their own, such as a bright horizon: [{way, color}].
export const lighting = ({ lamps = [], fill = [], softness = 11 }) => `
uniform highp sampler2DShadow maps; uniform mat4 mapAt[${PARTS}]; uniform vec2 mapBias[${PARTS}];
uniform highp sampler3D field_; uniform vec4 fieldAt[${LEVELS}];
float speckle() { return fract(52.9829189*fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))) + seed*7.); }

float mapped(vec3 at, vec3 normal) {
  for (int i = 0; i < ${PARTS}; i++) {
    vec3 p = (mapAt[i]*vec4(at + normal*mapBias[i].x, 1.)).xyz;
    if (any(lessThan(p, vec3(.006))) || any(greaterThan(p, vec3(.994)))) continue;
    vec2 tile = vec2(i & 1, i >> 1)*.5;
    float a = speckle()*TURN, s = sin(a), c = cos(a), sum = 0.;
    for (int k = 0; k < 4; k++) {
      vec2 o = vec2(k & 1, k >> 1)*2. - 1.;
      sum += textureLod(maps, vec3(tile + .5*(p.xy + mat2(c, -s, s, c)*o*${(1.1/(SIZE/2)).toFixed(7)}), p.z - mapBias[i].y), 0.);
    }
    return sum*.25;
  }
  return 1.;
}
// Metres to the nearest thing that stands on the ground, as far as the grids know.
float field(vec3 p, out float cell) {
  for (int i = 0; i < ${LEVELS}; i++) {
    cell = fieldAt[i].w;
    vec3 q = (p - fieldAt[i].xyz)/cell;
    if (any(lessThan(q, vec3(1.))) || any(greaterThan(q, vec3(${GRID.map(n => n - 1 + '.').join(',')})))) continue;
    q.z += ${GRID[2]}.*float(i);
    return textureLod(field_, q/vec3(${GRID[0]}., ${GRID[1]}., ${GRID[2]*LEVELS}.), 0.).r*${REACH}.*cell;
  }
  return 1e4;
}
// How much of a light gets past the things in the field. far: how far away the light is.
float fieldShadow(vec3 at, vec3 normal, vec3 way, float far) {
  float cell, lit_ = 1.; field(at, cell);
  at += normal*cell*1.2;
  float t = cell*(1.2 + speckle());
  for (int i = 0; i < 26 && t < far; i++) {
    float gap = field(at + way*t, cell);
    lit_ = min(lit_, ${softness.toFixed(1)}*max(gap - cell*.35, 0.)/t);
    if (lit_ < .02) return 0.;
    t += clamp(gap*.9, cell*.55, far*.2 + 40.);
    if (gap > 9e3) break;
  }
  return smoothstep(0., 1., lit_);
}
float fieldOpen(vec3 at, vec3 normal) {  // how much of the sky is in view
  float hidden = 0., share = .62, cell; field(at, cell);
  for (int i = 1; i <= 5; i++) {
    float d = cell*(.6 + 1.25*float(i*i)*.55);
    hidden += share*max(0., d - field(at + normalize(normal + vec3(0., .35, 0.))*d, cell))/d;
    share *= .78;
  }
  return clamp(1. - hidden*.55, .18, 1.);
}

// Set by lit(): the sunlight that arrives here, for through() and for a scene's own use.
float sunHere = 1.;
// A material may set these before lit(). wrap: light that creeps round the edge, for snow and skin. tiny: what
// its own small relief hides from the sun and from the sky.
float wrap_ = 0.; vec2 tiny = vec2(1.);
const int LAMPS = ${Math.max(1, lamps.length)};
uniform vec4 lampAt[LAMPS]; uniform vec3 lampColor[LAMPS];

vec3 haze(vec3 color, vec3 way, float far) { return mix(sky(normalize(vec3(way.x, max(way.y, .01), way.z)))*.8, color, exp(-far/FAR)); }

vec3 lit(vec3 tint, vec3 normal, vec3 at, float shadow) {
  vec3 way = at - eye; float far = length(way); way /= far;
  vec3 face = dot(normal, way) > 0. ? -normal : normal;
  sunHere = shadow*open(at)*underClouds(at)*tiny.x;
  float toSun = max((dot(normal, sun) + wrap_)/(1. + wrap_), 0.);
  if (sunHere > .004) sunHere *= mapped(at, face);
#ifdef THIN
  float sees = 1.;
#else
  if (sunHere > .004 && far > 60.) sunHere *= mix(1., fieldShadow(at, face, sun, 400.), smoothstep(60., 110., far));
  float sees = far < 1500. ? fieldOpen(at, face) : 1.;
#endif
  vec3 light = SUNLIGHT*toSun*.42*sunHere + SHADE*(1.3 + .7*normal.y)*sees*tiny.y;
  ${fill.map(f => { const l = Math.hypot(...f.way); return `light += vec3(${f.color.map(v => v.toFixed(4)).join(',')})*max(dot(normal, vec3(${f.way.map(v => (v/l).toFixed(4)).join(',')})), 0.)*sees*tiny.y;`; }).join('\n  ')}
  ${lamps.length ? `for (int i = 0; i < LAMPS; i++) {
    vec3 to = lampAt[i].xyz - at; float d2 = dot(to, to), strong = 1./(d2 + lampAt[i].w*lampAt[i].w);
    vec3 glow = lampColor[i]*strong;
    if (max(glow.r, max(glow.g, glow.b)) < .0015) continue;
    float d = sqrt(d2);
    to /= d;
    float turned = max((dot(normal, to) + wrap_*.6)/(1. + wrap_*.6), 0.);
    if (turned > 0.) light += glow*turned*fieldShadow(at, face, to, d - lampAt[i].w*1.5);
  }` : ''}
  return haze(tint*light, way, far);
}
// Sunlight that comes through thin things: leaves, petals, cloth, the edge of a wave. Call it after lit(), and add
// it. thin: 0 for a board, 1 for a petal.
vec3 through(vec3 tint, vec3 normal, vec3 at, float thin) {
  vec3 way = at - eye; float far = length(way); way /= far;
  float behind_ = max(dot(dot(normal, way) > 0. ? normal : -normal, sun), 0.), towards = pow(max(dot(way, sun), 0.), 5.);
  return pow(tint, vec3(1.45))*1.7*SUNLIGHT*thin*(.30*behind_ + .55*towards*(.35 + behind_))*sunHere*exp(-far/FAR);
}
`;

// Uneven surfaces. A material brings float grain(vec3 at), the height of its relief between 0 and DEEP metres.
// Close to the camera the mesh itself is moved by it. Further on, the view walks into the relief instead
// (parallax occlusion), and in both cases the relief shades itself.
export const relieved = (glsl, deep, reach = 70) => `
const float DEEP = ${deep.toFixed(4)};
${glsl}
vec3 grained(inout vec3 at, vec3 normal, bool moved) {
  vec3 way = at - eye; float far = length(way), size = smoothstep(${reach.toFixed(1)}, ${(reach*.4).toFixed(1)}, far); way /= far;
  if (size <= 0.) return normal;
  float down = max(-dot(way, normal), .10), g = grain(at);
  if (!moved) {
    vec3 along = way + normal*down;                            // over the surface, while the view goes down
    float whole = DEEP/down, step_ = whole/12., t = step_*speckle()*.6, before = 0., above = DEEP;
    vec3 start = at;
    for (int i = 0; i < 13; i++) {
      at = start + along*t; g = grain(at);
      float h = DEEP - down*t - g*size - DEEP*(1. - size);
      if (h <= 0.) { at -= along*step_*clamp(-h/max(above - h, 1e-5), 0., 1.); break; }
      above = h; t += step_;
    }
    g = grain(at);
  }
  float e = max(.0015, far*.0011);
  vec3 a = normalize(cross(normal, abs(normal.x) < .8 ? vec3(1., 0., 0.) : vec3(0., 0., 1.))), b = cross(normal, a);
  vec3 bent = normalize(normal*e - size*(a*(grain(at + a*e) - g) + b*(grain(at + b*e) - g)));
  // Walk towards the sun over the relief: does it stand in the way?
  float climb = max(dot(sun, normal), .04), shaded = 0.; vec3 flat_ = sun - normal*climb;
  float long_ = min(DEEP/climb, DEEP*9.);
  for (int i = 1; i <= 7; i++) {
    float t = long_*(float(i) - speckle())/7.;
    shaded = max(shaded, (grain(at + flat_*t) - g - climb*t)/DEEP);
  }
  tiny = mix(vec2(1.), vec2(1. - smoothstep(.02, .22, shaded), mix(.45, 1.05, clamp(g/DEEP, 0., 1.))), size);
  return bent;
}
`;

export function illuminate({ camera, world, sun, lamps = [], reach = 3000, disc = .009, grid = [36, 220, 1500], look = [0, 0, -1] }) {
  const target = new THREE.WebGLRenderTarget(SIZE, SIZE, { format: THREE.RedFormat, type: THREE.UnsignedByteType, depthBuffer: true });
  target.depthTexture = new THREE.DepthTexture(SIZE, SIZE, THREE.FloatType);
  target.depthTexture.compareFunction = THREE.LessEqualCompare;
  target.depthTexture.minFilter = target.depthTexture.magFilter = THREE.LinearFilter;
  target.scissorTest = true;
  const uniforms = {
    maps: { value: target.depthTexture }, mapAt: { value: [...Array(PARTS)].map(() => new THREE.Matrix4()) },
    mapBias: { value: [...Array(PARTS)].map(() => new THREE.Vector2()) },
    field_: { value: null }, fieldAt: { value: [...Array(LEVELS)].map(() => new THREE.Vector4()) },
    lampAt: { value: (lamps.length ? lamps : [{ at: [0, 0, 0] }]).map(l => new THREE.Vector4(...l.at, l.size ?? .3)) },
    lampColor: { value: (lamps.length ? lamps : [{}]).map(l => new THREE.Vector3(...(l.color ?? [0, 0, 0]))) },
  };

  // The parts of the view, and the box of sunlight that falls on each.
  const eyes = [...Array(PARTS)].map(() => new THREE.OrthographicCamera()), ends = [.4, 9, 9*Math.pow(reach/9, .30), 9*Math.pow(reach/9, .62), reach];
  const shift = new THREE.Matrix4().set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1);
  const aim = (part, way) => {
    const to = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion), tan = Math.tan(camera.fov*Math.PI/360), wide = Math.hypot(tan, tan*camera.aspect);
    const near = ends[part]*.8, far = ends[part + 1], k = Math.min(far, (near + far)/2*(1 + wide*wide)), r = Math.max(Math.hypot(far - k, far*wide), Math.hypot(k - near, near*wide));
    const middle = camera.position.clone().addScaledVector(to, k), back = Math.max(r*1.5, 160), eye = eyes[part], cell = 2*r/(SIZE/2);
    Object.assign(eye, { left: -r, right: r, top: r, bottom: -r, near: 0, far: back + r*1.5 });
    eye.position.copy(middle).addScaledVector(way, back);
    eye.up.set(0, 1, 0);
    eye.lookAt(middle);
    eye.updateProjectionMatrix();
    eye.updateMatrixWorld(true);
    uniforms.mapAt.value[part].copy(shift).multiply(eye.projectionMatrix).multiply(eye.matrixWorldInverse);
    uniforms.mapBias.value[part].set(cell*1.6, cell*.9/eye.far);
  };

  // Draw only the depth of things, with the shapes they have in this moment.
  const flatten = (mesh, on) => { if (on) { mesh.userData.own = mesh.material; mesh.material = mesh.userData.twin; } else mesh.material = mesh.userData.own; };
  const depth = (renderer, view, wanted) => {
    const hidden = [];
    for (const mesh of world.children) {
      if (mesh.userData.twin && mesh.visible && wanted(mesh.userData)) flatten(mesh, true);
      else if (mesh.visible) { mesh.visible = false; hidden.push(mesh); }
    }
    renderer.render(world, view);
    for (const mesh of world.children) if (mesh.userData.own) { flatten(mesh, false); mesh.userData.own = null; }
    for (const mesh of hidden) mesh.visible = true;
  };
  const cast = (renderer, sample) => {
    for (let part = 0; part < PARTS; part++) {
      if (part > 1 && sample) continue;  // far shadows need no more than one look at the sun
      const a = sample*2.39996, r = part > 1 ? 0 : disc*Math.sqrt((sample + .5)/8), way = new THREE.Vector3(...sun).normalize();
      const side = new THREE.Vector3(0, 1, 0).cross(way).normalize(), up = way.clone().cross(side);
      aim(part, way.addScaledVector(side, r*Math.cos(a)).addScaledVector(up, r*Math.sin(a)).normalize());
      target.viewport.set((part & 1)*SIZE/2, (part >> 1)*SIZE/2, SIZE/2, SIZE/2);
      target.scissor.copy(target.viewport);
      renderer.setRenderTarget(target);
      renderer.clear();
      depth(renderer, eyes[part], data => data.casts !== false && (data.parts ?? [0, 3])[0] <= part && (data.parts ?? [0, 3])[1] >= part);
    }
  };

  // The distance field, from points on everything that stands still.
  const bake = extra => {
    const [w, h, d] = GRID, cells = w*h*d, data = new Uint8Array(cells*LEVELS), points = [...extra];
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
    const triangles = [];
    for (const mesh of world.children) {
      if (!mesh.userData.stands) continue;
      mesh.updateMatrixWorld(true);
      const at = mesh.geometry.attributes.position, index = mesh.geometry.index;
      for (let i = 0; i < (index ? index.count : at.count); i += 3) triangles.push([a, b, c].map((v, k) => v.fromBufferAttribute(at, index ? index.getX(i + k) : i + k).applyMatrix4(mesh.matrixWorld).toArray()));
    }
    const towards = new THREE.Vector3(...look).setY(0).normalize();
    for (let level = 0; level < LEVELS; level++) {
      const cell = grid[level]/w, middle = camera.position.clone().addScaledVector(towards, grid[level]*.42);
      const corner = [middle.x - grid[level]/2, camera.position.y - h*cell*(level ? .14 : .22), middle.z - grid[level]/2];
      uniforms.fieldAt.value[level].set(...corner, cell);
      const far = new Float32Array(cells).fill(1e6);
      const mark = (x, y, z) => {
        const i = Math.floor((x - corner[0])/cell), j = Math.floor((y - corner[1])/cell), k = Math.floor((z - corner[2])/cell);
        if (i >= 0 && j >= 0 && k >= 0 && i < w && j < h && k < d) far[i + w*(j + h*k)] = 0;
      };
      for (const p of points) mark(p[0], p[1], p[2]);
      for (const [p, q, r] of triangles) {
        const long_ = Math.max(Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]), Math.hypot(r[0] - p[0], r[1] - p[1], r[2] - p[2]), Math.hypot(r[0] - q[0], r[1] - q[1], r[2] - q[2]));
        const n = Math.min(260, Math.max(1, Math.ceil(long_/cell*1.6)));
        for (let i = 0; i <= n; i++) for (let j = 0; j <= n - i; j++) {
          const u = i/n, v = j/n, t = 1 - u - v;
          mark(p[0]*t + q[0]*u + r[0]*v, p[1]*t + q[1]*u + r[1]*v, p[2]*t + q[2]*u + r[2]*v);
        }
      }
      // Exact distances, one axis after the other (Felzenszwalb and Huttenlocher).
      const line = new Float64Array(Math.max(...GRID)), hull = new Int32Array(line.length), edge = new Float64Array(line.length + 1);
      const along = (n, step, start) => {
        let k = -1;
        for (let q = 0; q < n; q++) {
          line[q] = far[start + q*step];
          if (line[q] >= 1e6) continue;
          let s = -Infinity;
          while (k >= 0 && (s = (line[q] + q*q - line[hull[k]] - hull[k]*hull[k])/(2*(q - hull[k]))) <= edge[k]) k--;
          hull[++k] = q; edge[k] = k ? s : -Infinity; edge[k + 1] = Infinity;
        }
        if (k < 0) return;
        for (let q = 0, i = 0; q < n; q++) { while (edge[i + 1] < q) i++; far[start + q*step] = (q - hull[i])**2 + line[hull[i]]; }
      };
      for (let k = 0; k < d; k++) for (let j = 0; j < h; j++) along(w, 1, w*(j + h*k));
      for (let k = 0; k < d; k++) for (let i = 0; i < w; i++) along(h, w, i + w*h*k);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) along(d, w*h, i + w*j);
      for (let i = 0; i < cells; i++) data[level*cells + i] = Math.min(255, Math.sqrt(far[i])/REACH*255);
    }
    const texture = new THREE.Data3DTexture(data, w, h, d*LEVELS);
    texture.format = THREE.RedFormat;
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.unpackAlignment = 1;
    texture.needsUpdate = true;
    uniforms.field_.value = texture;
  };
  return { uniforms, cast, bake, depth };
}
