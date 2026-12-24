// Building blocks for the rendered scenes. Lengths are metres; -z is away from the camera.
//
// A scene describes its light in GLSL ("air"), and everything here is lit by it. The air must define:
//   const vec3 SUNLIGHT   what the sun gives a surface that faces it
//   const vec3 SHADE      what the open sky gives a surface that faces up, in the shade
//   vec3 sky(vec3 way)    the clear sky in a direction
//   float open(vec3 at)   how much of the sun gets to a place, apart from clouds and shadows: mostly 1.
//   const float FAR       after how many metres things have mostly faded into the sky
// and may use: sun (the way to it), time (0 to 1), noise, eye, TURN, and cover() if the scene has clouds.
//
// Options of studio(), with what they do in light.js: clouds {height, size, cover, drift: [x, z] metres in a loop,
// dark, clear: [x, z, radius] that stays in the sun}, lamps [{at, color, size}], fill [{way, color}], reach (metres with sharp shadows), disc (size of the sun).
import { THREE, film, noiseTexture, pass, random, width, height } from './stage.js';
import { cloudy, illuminate, lighting, relieved } from './light.js';
export { relieved };

const HEAD = `
precision highp float; precision highp sampler3D;
uniform sampler3D noise; uniform vec3 sun, eye; uniform float time, seed, level; uniform bool mirrored;
const float TURN = 6.2831853;
mat2 turn(float a) { float s = sin(a), c = cos(a); return mat2(c, -s, s, c); }
// Noise without grain that is too fine to see. blur_: metres to a pixel.
float blur_ = 0.;
vec4 grit(vec3 p, float often) { return textureLod(noise, p*often, max(0., log2(blur_*often*128. + 1e-6))); }
float dice(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)))*43758.5453); }
`;
// Waves of deep water that are back where they began after one loop. How long a wave is follows
// from how often it passes: one that passes n times in 12 seconds is 225/n^2 metres long.
export function waves({ wind = 0, height: tall = .3, from = 3, to = 26, count = 44, spread = 1.1, seconds = 12, seed = 5 }) {
  const next = random(seed), list = [];
  for (let i = 0; i < count; i++) {
    const n = Math.round(from*Math.pow(to/from, (i + next()*.6)/count)), length = 9.81*seconds**2/(2*Math.PI*n*n);
    const way = wind + (next() + next() - 1)*spread, k = 2*Math.PI/length;
    list.push([Math.cos(way)*k, Math.sin(way)*k, n, length]);
  }
  const longest = Math.max(...list.map(w => w[3])), rows = [];
  let sum = 0;
  const size = list.map(w => Math.pow(w[3]/longest, 1.05)*(.6 + .8*next()));
  for (const s of size) sum += s*s/2;
  list.forEach((w, i) => rows.push(`vec4(${[w[0], w[1], w[2]].map(v => v.toFixed(6)).join(',')},${(size[i]*tall/4/Math.sqrt(sum)).toFixed(6)})`));
  return `
const vec4 WAVES[${count}] = vec4[](${rows.join(',\n')});
// Moves a point p of still water with the waves; slope is the way up. blur: metres that are too small to see.
vec3 swell(vec2 p, float blur, out vec3 slope) {
  vec3 at = vec3(p.x, 0., p.y); vec2 tilt = vec2(0.); float pinch = 0.;
  for (int i = 0; i < ${count}; i++) {
    vec4 w = WAVES[i]; float k = length(w.xy), keep = w.w*smoothstep(.35, .12, blur*k/TURN);
    if (keep == 0.) continue;
    float a = dot(w.xy, p) - TURN*w.z*time + float(i)*2.4, s = sin(a), c = cos(a);
    at += keep*vec3(-w.x/k*s, c, -w.y/k*s);
    tilt += keep*w.xy*s; pinch += keep*k*c;
  }
  slope = normalize(vec3(tilt.x, max(1. - pinch, .15), tilt.y));
  return at;
}`;
}

// Uneven ground as a function of x and z, about -1 to 1. ridges: 0 for soft hills, 1 for sharp crests.
export function relief(seed = 1, { octaves = 8, ridges = 0, fade = .5 } = {}) {
  const next = random(seed), order = Uint8Array.from({ length: 512 }, () => 0), slopes = [];
  const shuffled = [...Array(256).keys()].map(v => [next(), v]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
  for (let i = 0; i < 512; i++) order[i] = shuffled[i & 255];
  for (let i = 0; i < 256; i++) { const a = next()*2*Math.PI; slopes.push([Math.cos(a), Math.sin(a)]); }
  const one = (x, y) => {
    const X = Math.floor(x), Y = Math.floor(y), fx = x - X, fy = y - Y, u = fx*fx*fx*(fx*(fx*6 - 15) + 10), v = fy*fy*fy*(fy*(fy*6 - 15) + 10);
    const g = (i, j) => { const s = slopes[order[(X + i & 255) + order[Y + j & 255]]]; return s[0]*(fx - i) + s[1]*(fy - j); };
    return ((g(0, 0)*(1 - u) + g(1, 0)*u)*(1 - v) + (g(0, 1)*(1 - u) + g(1, 1)*u)*v)*1.5;
  };
  return (x, z) => {
    let sum = 0, size = 1, total = 0, carry = 1;
    for (let i = 0; i < octaves; i++) {
      let n = one(x + i*17.3, z - i*9.1);
      if (ridges) { const sharp = (1 - Math.abs(n))**2*2 - 1; n += (sharp*carry - n)*ridges; carry = Math.min(1, Math.max(0, (sharp + 1)*.8)); }
      sum += n*size; total += size; size *= fade;
      [x, z] = [(x*.8 - z*.6)*2.03, (x*.6 + z*.8)*2.03];
    }
    return sum/total*1.4;
  };
}

export async function studio({ air, sun, camera, scale = 3, clouds, lamps = [], fill, softness, ...light }) {
  const world = new THREE.Scene(), next = random(11);
  const shared = { noise: { value: await noiseTexture() }, time: { value: 0 }, seed: { value: 0 },
                   sun: { value: new THREE.Vector3(...sun).normalize() }, eye: { value: camera.position.clone() },
                   level: { value: 0 }, mirrored: { value: false } };
  const { uniforms: shadows, cast, bake, depth } = illuminate({ camera, world, sun, lamps, look: new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion).toArray(), ...light });
  Object.assign(shared, shadows);
  const standing = [];  // points on trees and the like, for the distance field
  const LIT = cloudy(clouds) + air + lighting({ lamps, fill, softness });

  // Any surface. The fragment shader gets lit(tint, normal, at, shadow), through(), haze() and the air.
  // thin: for blades and leaves, which are too many and too small for the distance field.
  // cut: GLSL for `bool cut()`, true where a surface has a hole, with the inputs that it needs. The depth pass
  // leaves the holes out, so the fragment shader itself must not discard: that would be slow and would tear.
  const paint = (vertexShader, fragmentShader, { thin = false, cut, ...more } = {}) => new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: `${HEAD}invariant gl_Position;\n${vertexShader}`,
    fragmentShader: `${thin ? '#define THIN\n' : ''}${HEAD}${LIT}${cut ?? ''}${fragmentShader}`,
    side: THREE.DoubleSide, depthFunc: cut ? THREE.EqualDepth : THREE.LessEqualDepth, userData: { cut }, ...more, uniforms: { ...shared, ...more.uniforms } });
  // casts: false for what throws no shadow. parts: which of the four shadow maps it is in, first and last.
  // stands: true puts its triangles in the distance field, for things that never move.
  const add = (geometry, material, { casts = true, stands = false, parts } = {}) => {
    const mesh = new THREE.Mesh(geometry, material), { cut } = material.userData;
    mesh.frustumCulled = false;
    mesh.userData = { casts: casts && !material.transparent, stands, parts, twin: material.transparent ? null : new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader: material.vertexShader,
      fragmentShader: `${HEAD}${cut ?? ''}\nout vec4 none; void main() { ${cut ? 'if (cut()) discard; ' : ''}none = vec4(0.); }`,
      uniforms: material.uniforms, side: material.side, colorWrite: false }) };
    world.add(mesh);
    return mesh;
  };

  // grain and deep: an uneven surface, see relieved() in light.js. moves: true if the scene moves it later.
  const solid = (geometry, tint, { rough = 0, at = [0, 0, 0], turn = [0, 0, 0], light = [0, 0, 0], grain, deep = .02, moves = false } = {}) => {
    const mesh = add(geometry, paint(
      `out vec3 at, normal_;
       void main() { vec4 p = modelMatrix*vec4(position, 1.); at = p.xyz; normal_ = mat3(modelMatrix)*normal; gl_Position = projectionMatrix*viewMatrix*p; }`,
      `uniform vec3 tint, light; uniform float rough; in vec3 at, normal_; out vec4 color;
       ${grain ? relieved(grain, deep) : ''}
       void main() {
         vec3 p = at, normal = normalize(normal_); float n = texture(noise, at*vec3(.9, .13, .9)).r;
         ${grain ? 'blur_ = length(at - eye)*.0008; normal = grained(p, normal, false);' : ''}
         color = vec4(lit(tint*(1. + rough*(n - .5)*2.), normal, p, 1.) + light, 1.);
       }`,
      { uniforms: { tint: { value: new THREE.Color(...tint) }, rough: { value: rough }, light: { value: new THREE.Color(...light) } } }), { stands: !moves });
    mesh.position.set(...at);
    mesh.rotation.set(...turn);
    return mesh;
  };

  // Boulders: [x, y, z, size] each, angular, with a surface that stays uneven up close.
  // tint: GLSL for `vec3 tint(vec3 at, inout vec3 normal, float far)`, as for land().
  const stones = (list, { tint, grain = 'float grain(vec3 at) { return DEEP*clamp(grit(at, .9).g*.55 + grit(at, 3.7).r*.45 + (grit(at, 13.).b - .5)*.3, 0., 1.); }', deep = .05, flat: low = .75 }) => {
    const material = paint('out vec3 at, up; void main() { vec4 p = modelMatrix*vec4(position, 1.); at = p.xyz; up = mat3(modelMatrix)*normal; gl_Position = projectionMatrix*viewMatrix*p; }',
      `in vec3 at, up; out vec4 color;
       ${relieved(grain, deep)}
       ${tint}
       void main() { vec3 p = at, normal = normalize(up); float far = length(at - eye); blur_ = far*.0008;
         normal = grained(p, normal, false); vec3 c = tint(p, normal, far); color = vec4(lit(c, normalize(normal), p, 1.), 1.); }`);
    for (const [x, y, z, size] of list) {
      const cuts = [...Array(15)].map(() => { const u = next()*2 - 1, a = next()*6.283, s = Math.sqrt(1 - u*u); return [s*Math.cos(a), u, s*Math.sin(a), .62 + .38*next()]; });
      const geometry = new THREE.SphereGeometry(1, 96, 64), at = geometry.attributes.position, bump = relief(1 + (next()*1e6 | 0), { octaves: 5 });
      for (let i = 0; i < at.count; i++) {
        const d = [at.getX(i), at.getY(i), at.getZ(i)];
        let r = 0;  // a soft minimum over the planes it is cut along
        for (const c of cuts) r += Math.exp(-14*c[3]/Math.max(.05, d[0]*c[0] + d[1]*c[1] + d[2]*c[2]));
        r = Math.min(1.2, 14/-Math.log(Math.min(.999, r)))*(1 + .07*bump(d[0]*1.7 + d[1], d[2]*1.7 - d[1]));
        at.setXYZ(i, d[0]*r*size, d[1]*r*size*low, d[2]*r*size);
      }
      geometry.computeVertexNormals();
      const mesh = add(geometry, material, { stands: true });
      mesh.position.set(x, y, z);
      mesh.rotation.y = next()*6.283;
    }
  };

  // Stalks close to the camera, thick near and thin far. skip(x, z) keeps places bare; ground(x, z) is their height.
  // tints: [foot, dark top, light top]. ear: how much wider the top is than the stalk (0 for grass).
  const grass = ({ count = 130000, from = 1.6, to = 110, fan = 1.75, heading = 0, tall = [.62, .98], wide = [.0042, .0075], ear = 1, lean = [.55, -.83], wind = .3,
                   tints, skip = () => false, ground = () => 0 }) => {
    const root = new Float32Array(count*4), base = new Float32Array(count), corner = [], index = [];
    const steps = [0, .3, .6, .74, .86, 1], spread = steps.map((_, i) => ear*[.35, .32, .26, .9, 1., .1][i] + (1 - ear)*[1, .95, .8, .62, .4, .05][i]);
    steps.forEach((y, i) => { for (const side of [-1, 1]) corner.push(side*spread[i], y, 0); });
    for (let i = 0; i < steps.length - 1; i++) index.push(2*i, 2*i + 1, 2*i + 2, 2*i + 1, 2*i + 3, 2*i + 2);
    for (let i = 0, tries = 0; i < count && tries < 9*count; tries++) {
      const d = from*Math.pow(to/from, Math.pow(next(), .82)), a = (next() - .5)*fan + heading;
      const x = camera.position.x + Math.sin(a)*d, z = camera.position.z - Math.cos(a)*d;
      if (skip(x, z, d)) continue;
      base[i] = ground(x, z);
      root.set([x, z, next(), next()], 4*i++);
    }
    const blade = new THREE.InstancedBufferGeometry();
    blade.setAttribute('position', new THREE.Float32BufferAttribute(corner, 3));
    blade.setIndex(index);
    blade.setAttribute('root', new THREE.InstancedBufferAttribute(root, 4));
    blade.setAttribute('base', new THREE.InstancedBufferAttribute(base, 1));
    blade.instanceCount = count;
    const vec = v => new THREE.Vector2(...v), color = v => new THREE.Color(...v);
    return add(blade, paint(`
      in vec4 root; in float base; out vec3 at, normal_; out vec2 where; out float tone; uniform vec2 tall, wide, way; uniform float wind;
      void main() {
        float d = length(root.xy - eye.xz), size = mix(tall.x, tall.y, root.z)*(1. + .15*sin(root.x*.21)*sin(root.y*.17));
        float gust = sin(TURN*3.*time - root.x*.10 + root.y*.16) + .6*sin(TURN*5.*time - root.x*.23 + root.y*.07 + 2.)
                   + .3*sin(TURN*(8. + floor(root.w*4.))*time + root.w*40.);
        float lean = wind*(1. + .5*gust + .4*(root.w - .5))*position.y*position.y;
        float facing = root.w*TURN, thick = mix(wide.x, wide.y, root.z)*max(1., d*.075);
        vec3 p = vec3(root.x, base + position.y*size*(1. - .22*lean), root.y);
        p.xz += vec2(cos(facing), sin(facing))*position.x*thick + way*lean*size;
        at = p; where = position.xy; tone = root.z;
        normal_ = normalize(vec3(-sin(facing), .35, cos(facing)));
        gl_Position = projectionMatrix*viewMatrix*vec4(p, 1.);
      }`, `
      in vec3 at, normal_; in vec2 where; in float tone; out vec4 color; uniform vec3 foot, dark, pale;
      void main() {
        vec3 n = dot(normal_, sun) < 0. ? -normal_ : normal_;
        vec3 tint = mix(foot, mix(dark, pale, tone), smoothstep(.25, .8, where.y))*(.8 + .3*abs(where.x));
        float high = smoothstep(.1, 1., where.y);  // little light gets down between the stalks
        vec3 c = lit(tint, n, at, high*high)*mix(.35, 1., high);
        color = vec4(c + through(tint, n, at, .9*high), 1.);
      }`, { thin: true, uniforms: { tall: { value: vec(tall) }, wide: { value: vec(wide) }, way: { value: vec(lean) }, wind: { value: wind },
                        foot: { value: color(tints[0]) }, dark: { value: color(tints[1]) }, pale: { value: color(tints[2]) } } }), { parts: [0, 1] });
  };

  // Broad-leaved trees: [x, z, height, y = 0] each. Leaves sit on uneven round clumps, dark inside and below.
  const trees = (list, { tints = [[.05, .075, .02], [.13, .15, .045]], leaf = .55, leaves = 9000, clumps = 34, shape = [.46, .84], lean = [.55, -.83], sway = 1 } = {}) => {
    const root = [], out = [];
    for (const [x, z, size, y = 0] of list) {
      const stretch = .8 + .5*next(), skew = (next() - .5)*.3*size;
      solid(new THREE.CylinderGeometry(.018*size, .04*size, size*.6, 7).translate(0, size*.3, 0), [.1, .075, .05], { at: [x, y, z], rough: .5 });
      for (let c = 0; c < clumps; c++) {
        const a = next()*6.283, up = Math.pow(next(), .8), wide = Math.sqrt(1 - Math.pow(up*1.7 - .75, 2)/1.1 || 0) || .2, r = size*(.07 + .13*next()*next());
        const far = size*shape[0]*wide*Math.sqrt(next()), centre = [x + Math.cos(a)*far*stretch + skew*up, y + size*(1 - shape[1] + shape[1]*up*.92), z + Math.sin(a)*far];
        for (let i = 0; i < leaves/clumps; i++) {
          const u = next()*2 - 1, b = next()*6.283, s = Math.sqrt(1 - u*u), k = r*(.55 + .6*Math.sqrt(next()));
          const n = [s*Math.cos(b), u, s*Math.sin(b)];
          root.push(centre[0] + n[0]*k, centre[1] + n[1]*k*.75, centre[2] + n[2]*k);
          if (i%3 === 0) standing.push(root.slice(-3));
          const inner = .35 + .65*Math.min(1, far/(size*shape[0]*.8) + up*.4);  // how much light finds its way there
          out.push(...n, (next()*.98 + .01)/2 + (inner > next() ? .5 : 0));
        }
      }
    }
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute([-.5, -.4, 0, .5, -.4, 0, 0, .6, 0], 3));
    geometry.setAttribute('root', new THREE.InstancedBufferAttribute(new Float32Array(root), 3));
    geometry.setAttribute('out_', new THREE.InstancedBufferAttribute(new Float32Array(out), 4));
    geometry.instanceCount = root.length/3;
    return add(geometry, paint(`
      in vec3 root; in vec4 out_; out vec3 at, normal_; out vec2 tone; uniform float leaf, sway; uniform vec2 way;
      void main() {
        float own = fract(out_.w*2.), a = own*40.;
        vec3 side = vec3(cos(a), sin(a*1.7)*.5, sin(a)), up = normalize(cross(side, out_.xyz + .01));
        vec3 p = root + (side*position.x + up*position.y)*leaf;
        p.xz += way*sway*max(p.y, 0.)*.03*(1. + .6*sin(TURN*4.*time - root.x*.05) + .4*sin(TURN*7.*time + own*6.));
        at = p; normal_ = normalize(out_.xyz + vec3(0., .25, 0.)); tone = vec2(own, step(.5, out_.w));
        gl_Position = projectionMatrix*viewMatrix*vec4(p, 1.);
      }`, `
      in vec3 at, normal_; in vec2 tone; out vec4 color; uniform vec3 dark, pale;
      void main() { vec3 n = normalize(normal_), t = mix(dark, pale, tone.x)*mix(.45, 1.1, tone.y), c = lit(t, n, at, mix(.35, 1., tone.y));
        color = vec4(c + through(t, n, at, .8*tone.y), 1.); }`,
      { thin: true, uniforms: { leaf: { value: leaf }, sway: { value: sway }, way: { value: new THREE.Vector2(...lean) },
                    dark: { value: new THREE.Color(...tints[0]) }, pale: { value: new THREE.Color(...tints[1]) } } }));
  };

  // Firs: [x, y, z, height] each. boughs: more for trees close by. snow: 0 to 1, how much lies on them.
  const firs = (list, { tints = [[.012, .026, .014], [.045, .07, .028]], boughs = 60, snow = 0, sway = 1 } = {}) => {
    for (const [x, y, z, size] of list) for (let i = 0; i < 40; i++) {
      const h = next(), a = next()*6.283, r = .2*size*(1 - h)*Math.sqrt(next());
      standing.push([x + r*Math.cos(a), y + h*size, z + r*Math.sin(a)]);
    }
    const corner = [], up = [], index = [];
    for (let i = 0; i < boughs; i++) {  // each bough: a ragged leaf of two triangles, hanging outwards
      const h = .08 + .9*Math.pow(i/boughs, .85), a = i*2.39996 + next(), long = (1 - h)**.85*.27*(.75 + .5*next()) + .012, wide = long*.62;
      const [c, s] = [Math.cos(a), Math.sin(a)], k = corner.length/3, drop = long*(.30 + .25*next());
      corner.push(0, h + long*.10, 0, c*long*.62 - s*wide, h - drop*.7, s*long*.62 + c*wide, c*long, h - drop, s*long, c*long*.62 + s*wide, h - drop*.7, s*long*.62 - c*wide);
      for (const [x, z] of [[0, 0], [c - s, s + c], [c, s], [c + s, s - c]]) up.push(x*.6, .75, z*.6);
      index.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(corner, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(up, 3));
    geometry.setIndex(index);
    geometry.setAttribute('root', new THREE.InstancedBufferAttribute(new Float32Array(list.flat()), 4));
    geometry.instanceCount = list.length;
    return add(geometry, paint(`
      in vec4 root; out vec3 at, normal_; out vec2 tone; uniform float sway;
      void main() {
        float own = dice(root.xz), a = own*TURN, s = sin(a), c = cos(a);
        vec3 p = position*vec3(.8 + .5*fract(own*7.), 1., .8 + .5*fract(own*7.)); p.xz = mat2(c, -s, s, c)*p.xz;
        p.xz += .012*sway*p.y*p.y*vec2(sin(TURN*(3.*time + own)), sin(TURN*(4.*time + own*3.)));
        at = root.xyz + p*root.w; normal_ = vec3(mat2(c, -s, s, c)*normal.xz, normal.y).xzy; tone = vec2(own, length(position.xz)/(.03 + .27*(1. - position.y)));
        gl_Position = projectionMatrix*viewMatrix*vec4(at, 1.);
      }`, `
      in vec3 at, normal_; in vec2 tone; out vec4 color; uniform vec3 dark, pale; uniform float snow;
      void main() {
        vec4 n = texture(noise, at*.6);
        vec3 c = mix(dark, pale, .7*tone.x + .5*(n.r - .3))*(.35 + .75*clamp(tone.y, 0., 1.));
        c = mix(c, vec3(.78, .81, .86), smoothstep(1. - snow, 1.35 - snow, n.b*.7 + .5*clamp(tone.y, 0., 1.)));
        vec3 up = normalize(normal_), l = lit(c, up, at, .4 + .6*clamp(tone.y, 0., 1.));
        color = vec4(l + through(c, up, at, .35*clamp(tone.y, 0., 1.)), 1.);
      }`, { thin: true, uniforms: { dark: { value: new THREE.Color(...tints[0]) }, pale: { value: new THREE.Color(...tints[1]) }, snow: { value: snow }, sway: { value: sway } } }));
  };

  // Ground, as a fan of ever larger steps away from the camera. height(x, z) in metres.
  // tint: GLSL for `vec3 tint(vec3 at, inout vec3 normal, float far)`; it may bend the normal for finer detail, and
  // set wrap_ (for snow). grain and deep: relief too small for the mesh, see relieved(). Within `close` metres the mesh is
  // fine enough to be moved by it; from there to `reach` the view walks into it.
  const land = ({ height: tall, from = 2, to = 30000, fan = 2.2, heading = 0, rows = 700, columns = 700, tint, shadow = '1.', grain, deep = .05, close = 14, reach = 70 }) => {
    const sheet = (from, to, rows, columns, moved) => {
      const at = new Float32Array(rows*columns*3), normal = new Float32Array(rows*columns*3), index = [];
      for (let j = 0, k = 0; j < rows; j++) for (let i = 0; i < columns; i++, k += 3) {
        const d = from*Math.pow(to/from, j/(rows - 1)), a = (i/(columns - 1) - .5)*fan + heading, e = Math.max(.02, d*.0015);
        const x = camera.position.x + Math.sin(a)*d, z = camera.position.z - Math.cos(a)*d, y = tall(x, z);
        const n = [y - tall(x + e, z), e, y - tall(x, z + e)], size = Math.hypot(...n);
        at.set([x, y, z], k);
        normal.set(n.map(v => v/size), k);
        if (i && j) { const c = j*columns + i; index.push(c, c - 1, c - columns, c - 1, c - columns - 1, c - columns); }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(at, 3));
      geometry.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
      geometry.setIndex(index);
      return add(geometry, paint(`out vec3 at, up;
        ${moved ? `const float DEEP = ${deep.toFixed(4)};\n${grain}` : ''}
        void main() {
          at = position; up = normal;
          ${moved ? `float far = length(at - eye); blur_ = far*.0008; at += normal*(grain(at) - DEEP)*smoothstep(${close.toFixed(1)}, ${(close*.7).toFixed(1)}, far);` : ''}
          gl_Position = projectionMatrix*viewMatrix*vec4(at, 1.);
        }`, `in vec3 at, up; out vec4 color;
        ${grain ? relieved(grain, deep, reach) : ''}
        ${tint}
        void main() {
          vec3 p = at, normal = normalize(up); float far = length(at - eye); blur_ = far*.0008;
          ${grain ? `normal = grained(p, normal, ${moved});` : ''}
          vec3 c = tint(p, normal, far);
          color = vec4(lit(c, normalize(normal), p, ${shadow}), 1.);
        }`), { parts: moved ? [0, 1] : [0, 3] });
    };
    if (!grain) return sheet(from, to, rows, columns, false);
    sheet(from, close, 640, 900, true);
    return sheet(close, to, rows, columns, false);
  };

  // Water at y = 0 (or `at`), moved by waves(). It mirrors the world and the sky.
  // deep: what comes up from below. clear: how much of a lit wave shines through. foam: GLSL for `float foam(vec3 at, vec3 normal)`.
  let pool = null;
  const water = ({ waves: motion, at: level = 0, from = 1, to = 20000, fan = 2.2, heading = 0, rows = 420, columns = 420, deep = [.01, .05, .06], clear = [.02, .10, .09],
                   gloss = 420, foam = 'float foam(vec3 at, vec3 normal) { return 0.; }' }) => {
    const target = new THREE.WebGLRenderTarget(width/2, height/2, { type: THREE.HalfFloatType, depthBuffer: true, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    const flat = new Float32Array(rows*columns*3), index = [];
    for (let j = 0, k = 0; j < rows; j++) for (let i = 0; i < columns; i++, k += 3) {
      const d = from*Math.pow(to/from, j/(rows - 1)), a = (i/(columns - 1) - .5)*fan + heading;
      flat.set([camera.position.x + Math.sin(a)*d, d*Math.log(to/from)/rows, camera.position.z - Math.cos(a)*d], k);
      if (i && j) { const c = j*columns + i; index.push(c, c - 1, c - columns, c - 1, c - columns - 1, c - columns); }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(flat, 3));
    geometry.setIndex(index);
    shared.level.value = level;
    const mesh = add(geometry, paint(`${motion}
      out vec3 at; out vec2 rest;
      void main() { vec3 up; rest = position.xz; at = swell(rest, position.y*1.5, up); at.y += level; gl_Position = projectionMatrix*viewMatrix*vec4(at, 1.); }`, `${motion}
      uniform sampler2D mirror; uniform vec3 deep, clear; uniform float gloss; in vec3 at; in vec2 rest; out vec4 color;
      ${foam}
      void main() {
        vec3 way = at - eye, normal; float far = length(way); way /= far;
        float grain = far*.0011;                          // a pixel, in metres across the view
        swell(rest, grain/max(.06, -way.y)*.35, normal);  // and along it
        float facing = max(dot(-way, normal), .02), shine = .02 + .98*pow(1. - facing, 5.);
        vec2 spot = gl_FragCoord.xy/vec2(textureSize(mirror, 0)*2);
        spot += normal.xz*vec2(.55, .9)*min(1., 30./(far + 20.));
        vec3 seen = textureLod(mirror, clamp(spot, .002, .998), clamp(.2 + log2(1. + far*.002), 0., 2.)).rgb;
        vec3 half_ = normalize(sun - way);
        float glint = pow(max(dot(normal, half_), 0.), gloss)*gloss*.035*smoothstep(-.02, .08, sun.y);
        float through = pow(max(dot(way, sun), 0.), 3.)*max(at.y - level, 0.);
        vec3 body = deep*(SHADE*4. + SUNLIGHT*.12*max(sun.y, .1)) + clear*(SHADE + SUNLIGHT*(.05 + through))*max(at.y - level + .15, 0.);
        vec3 white = lit(vec3(.8), normal, at, 1.);           // also finds out how much sun gets here
        vec3 c = mix(body*mix(.35, 1., sunHere), seen, shine) + SUNLIGHT*sunHere*glint*shine;
        c = mix(c, white, clamp(foam(at, normal), 0., 1.));
        color = vec4(haze(c, way, far), 1.);
      }`, { uniforms: { mirror: { value: target.texture }, gloss: { value: gloss },
                        deep: { value: new THREE.Color(...deep) }, clear: { value: new THREE.Color(...clear) } } }), { casts: false });
    pool = { mesh, target, level };
    return mesh;
  };
  const looking = new THREE.PerspectiveCamera(), flip = new THREE.Matrix4(), surface = new THREE.Vector4(), corner = new THREE.Vector4();
  const mirror = (renderer, far) => {  // the world as the water sees it: everything upside down below the surface
    flip.makeScale(1, -1, 1).setPosition(0, 2*pool.level, 0);
    looking.projectionMatrix.copy(camera.projectionMatrix);
    looking.matrixWorldAutoUpdate = looking.matrixAutoUpdate = false;
    looking.matrixWorldInverse.multiplyMatrices(camera.matrixWorldInverse, flip);
    looking.matrixWorld.copy(looking.matrixWorldInverse).invert();
    shared.eye.value.y = 2*pool.level - camera.position.y;
    shared.mirrored.value = true;
    pool.mesh.visible = false;
    renderer.setRenderTarget(pool.target);
    renderer.clear();
    far(renderer, pool.target, looking);
    // The surface becomes the near plane (Lengyel), so that nothing below it is drawn.
    const eye = looking.matrixWorld.elements, seen = looking.projectionMatrix.elements;
    surface.set(eye[1], eye[5], eye[9], eye[13] - pool.level);
    corner.set((Math.sign(surface.x) + seen[8])/seen[0], (Math.sign(surface.y) + seen[9])/seen[5], -1, (1 + seen[10])/seen[14]);
    surface.multiplyScalar(2/surface.dot(corner));
    seen[2] = surface.x; seen[6] = surface.y; seen[10] = surface.z + 1; seen[14] = surface.w;
    depth(renderer, looking, () => true);
    renderer.render(world, looking);
    pool.mesh.visible = true;
    shared.mirrored.value = false;
    shared.eye.value.copy(camera.position);
  };

  // Everything behind the world: sky, clouds, far smoke. glsl defines `vec3 behind(vec3 way, float dither)`.
  // It is drawn small, moved by a part of a pixel for each sample, so soft things only.
  const flat = new THREE.Camera(), tile = 32;
  const backdrop = glsl => {
    const small = new THREE.WebGLRenderTarget(Math.ceil(width/scale), Math.ceil(height/scale), { type: THREE.HalfFloatType, depthBuffer: false });
    const far = pass(`${HEAD}${LIT}
      uniform mat4 back; in vec2 uv0; out vec4 color;
      ${glsl}
      void main() {
        vec4 p = back*vec4(uv0*2. - 1., 1., 1.);
        color = vec4(behind(normalize(p.xyz/p.w - eye), fract(52.9829189*fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))) + seed)), 1.);
      }`, { ...shared, back: { value: new THREE.Matrix4() } });
    const wide = pass(`uniform sampler2D from; in vec2 uv0; out vec4 color;
      void main() {  // a smooth curve through the small picture's pixels, instead of straight lines
        vec2 size = vec2(textureSize(from, 0)), p = uv0*size - .5, f = fract(p), c = floor(p) + .5;
        vec2 a = f*f*(3. - 2.*f);
        vec2 w0 = (1. - f)*(1. - f)*(1. - f)/6., w1 = (4. - 6.*f*f + 3.*f*f*f)/6., w3 = f*f*f/6., w2 = 1. - w0 - w1 - w3;
        vec2 g0 = w0 + w1, g1 = w2 + w3, h0 = (c - 1. + w1/g0 + .0)/size, h1 = (c + 1. + w3/g1)/size;
        color = (texture(from, vec2(h0.x, h0.y))*g0.x + texture(from, vec2(h1.x, h0.y))*g1.x)*g0.y
              + (texture(from, vec2(h0.x, h1.y))*g0.x + texture(from, vec2(h1.x, h1.y))*g1.x)*g1.y;
      }`, { from: { value: small.texture } });
    small.scissorTest = true;
    return (renderer, target, from = camera) => {
      far.uniforms.back.value.copy(from.projectionMatrix).multiply(from.matrixWorldInverse).invert();
      // In small tiles: the driver takes a job that spends half a second on one spot for a hung chip.
      for (let y = 0; y < small.height; y += tile) for (let x = 0; x < small.width; x += tile) {
        small.scissor.set(x, y, tile, tile);
        renderer.setRenderTarget(small);
        renderer.render(far.scene, flat);
        renderer.getContext().flush();
      }
      renderer.setRenderTarget(target);
      renderer.render(wide.scene, flat);
    };
  };

  // behind: GLSL for the backdrop. each(time): moves whatever a scene moves by itself.
  const shoot = ({ behind = 'vec3 behind(vec3 way, float dither) { return sky(way); }', each, exposure = 1, glow = .1, glowFrom = 1 }) => {
    const far = backdrop(behind);
    each?.(0);
    bake(standing);
    return film({ camera, exposure, glow, glowFrom, draw(renderer, target, _, time, jitter) {
      shared.time.value = time;
      shared.seed.value = jitter[2];
      each?.(time);
      shared.eye.value.copy(camera.position);
      cast(renderer, jitter[3]);
      if (pool) mirror(renderer, far);
      renderer.setRenderTarget(target);
      renderer.clear();
      far(renderer, target);
      depth(renderer, camera, () => true);  // first only how far things are, so that no pixel is lit twice
      renderer.render(world, camera);
    } });
  };
  return { world, shared, next, standing, paint, add, solid, stones, grass, trees, firs, land, water, shoot };
}
