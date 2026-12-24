// Building blocks for the rendered scenes. Lengths are metres; -z is away from the camera.
//
// A scene describes its light in GLSL ("air"), and everything here is lit by it. The air must define:
//   const vec3 SUNLIGHT   what the sun gives a surface that faces it
//   const vec3 SHADE      what the open sky gives a surface that faces up, in the shade
//   vec3 sky(vec3 way)    the clear sky in a direction
//   float open(vec3 at)   how much of the sun gets to a place: 1 unless clouds are in the way
//   const float FAR       after how many metres things have mostly faded into the sky
// and may use: sun (the way to it), time (0 to 1), noise, eye, TURN.
import { THREE, film, noiseTexture, pass, random, width, height } from './stage.js';

const HEAD = `
precision highp float; precision highp sampler3D;
uniform sampler3D noise; uniform vec3 sun, eye; uniform float time, seed;
const float TURN = 6.2831853;
mat2 turn(float a) { float s = sin(a), c = cos(a); return mat2(c, -s, s, c); }
float dice(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)))*43758.5453); }
`;
const LIT = `
vec3 haze(vec3 color, vec3 way, float far) { return mix(sky(normalize(vec3(way.x, max(way.y, .01), way.z)))*.8, color, exp(-far/FAR)); }
vec3 lit(vec3 tint, vec3 normal, vec3 at, float shadow) {
  vec3 way = normalize(at - eye);
  vec3 c = tint*(SUNLIGHT*max(dot(normal, sun), 0.)*.42*shadow*open(at) + SHADE*(1.3 + .7*normal.y));
  return haze(c, way, length(at - eye));
}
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
// Moves the point at rest \`p\` with the water; \`slope\` is the way up. \`blur\`: metres that are too small to see.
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

export async function studio({ air, sun, camera, scale = 3 }) {
  const world = new THREE.Scene(), next = random(11);
  const shared = { noise: { value: await noiseTexture() }, time: { value: 0 }, seed: { value: 0 },
                   sun: { value: new THREE.Vector3(...sun).normalize() }, eye: { value: camera.position } };

  // Any surface. The fragment shader gets lit(tint, normal, at, shadow), haze() and the air.
  const paint = (vertexShader, fragmentShader, more = {}) => new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: HEAD + vertexShader, fragmentShader: HEAD + air + LIT + fragmentShader,
    side: THREE.DoubleSide, ...more, uniforms: { ...shared, ...more.uniforms } });
  const add = (geometry, material) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    world.add(mesh);
    return mesh;
  };

  const solid = (geometry, tint, { rough = 0, at = [0, 0, 0], turn = [0, 0, 0], light = [0, 0, 0] } = {}) => {
    const mesh = add(geometry, paint(
      `out vec3 at, normal_;
       void main() { vec4 p = modelMatrix*vec4(position, 1.); at = p.xyz; normal_ = mat3(modelMatrix)*normal; gl_Position = projectionMatrix*viewMatrix*p; }`,
      `uniform vec3 tint, light; uniform float rough; in vec3 at, normal_; out vec4 color;
       void main() { float n = texture(noise, at*vec3(.9, .13, .9)).r;
         color = vec4(lit(tint*(1. + rough*(n - .5)*2.), normalize(normal_), at, 1.) + light, 1.); }`,
      { uniforms: { tint: { value: new THREE.Color(...tint) }, rough: { value: rough }, light: { value: new THREE.Color(...light) } } }));
    mesh.position.set(...at);
    mesh.rotation.set(...turn);
    return mesh;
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
        color = vec4(lit(tint, n, at, high*high)*mix(.35, 1., high) + tint*SUNLIGHT*open(at)*.05*high*high*exp(-length(at - eye)/FAR), 1.);
      }`, { uniforms: { tall: { value: vec(tall) }, wide: { value: vec(wide) }, way: { value: vec(lean) }, wind: { value: wind },
                        foot: { value: color(tints[0]) }, dark: { value: color(tints[1]) }, pale: { value: color(tints[2]) } } }));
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
      void main() { color = vec4(lit(mix(dark, pale, tone.x)*mix(.45, 1.1, tone.y), normalize(normal_), at, mix(.25, 1., tone.y)), 1.); }`,
      { uniforms: { leaf: { value: leaf }, sway: { value: sway }, way: { value: new THREE.Vector2(...lean) },
                    dark: { value: new THREE.Color(...tints[0]) }, pale: { value: new THREE.Color(...tints[1]) } } }));
  };

  // Everything behind the world: sky, clouds, far smoke. glsl defines `vec3 behind(vec3 way, float dither)`.
  // It is drawn small, moved by a part of a pixel for each sample, so soft things only.
  const flat = new THREE.Camera(), tile = 32;
  const backdrop = glsl => {
    const small = new THREE.WebGLRenderTarget(Math.ceil(width/scale), Math.ceil(height/scale), { type: THREE.HalfFloatType, depthBuffer: false });
    const far = pass(`${HEAD}${air}${LIT}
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
    return (renderer, target) => {
      far.uniforms.back.value.copy(camera.projectionMatrix).multiply(camera.matrixWorldInverse).invert();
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
    return film({ camera, exposure, glow, glowFrom, draw(renderer, target, _, time, jitter) {
      shared.time.value = time;
      shared.seed.value = jitter[2];
      each?.(time);
      renderer.setRenderTarget(target);
      renderer.clear();
      far(renderer, target);
      renderer.render(world, camera);
    } });
  };
  return { world, shared, next, paint, add, solid, grass, trees, shoot };
}
