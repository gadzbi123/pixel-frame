// What every rendered scene shares: a loop of time, tileable noise, and a camera that gathers light.
//
// Each frame is the mean of several pictures, taken a little apart in time and by a fraction
// of a pixel. That gives motion blur, smooth edges and clean clouds at once. Time runs from 0
// to 1 and starts over, so whatever a scene moves has to be back where it began at 1.
import * as THREE from 'three';
export { THREE };

const query = new URLSearchParams(location.search);
const number = (name, fallback) => Number(query.get(name) ?? fallback);
export const width = number('width', 960), height = number('height', 540);
const frames = number('frames', 288), samples = number('samples', 4), only = query.get('only');

export function random(seed) {
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0)/4294967296;
  };
}

// Noise that repeats after 1 in all directions: smooth (r), billowing (g), and a finer pair (b, a).
// Making it takes a while, so the studio keeps it.
export async function noiseTexture(size = 128) {
  const kept = await fetch(`/noise/${size}`), data = kept.ok ? new Uint8Array(await kept.arrayBuffer()) : makeNoise(size);
  if (!kept.ok) await fetch(`/noise/${size}`, { method: 'POST', body: data });
  const texture = new THREE.Data3DTexture(data, size, size, size);
  texture.wrapS = texture.wrapT = texture.wrapR = THREE.RepeatWrapping;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

function makeNoise(size) {
  const next = random(7);
  const smooth = cells => {
    const angle = new Float32Array(cells**3*3);
    for (let i = 0; i < angle.length; i += 3) {
      const z = next()*2 - 1, a = next()*Math.PI*2, r = Math.sqrt(1 - z*z);
      angle.set([r*Math.cos(a), r*Math.sin(a), z], i);
    }
    const fade = t => t*t*t*(t*(t*6 - 15) + 10);
    return (x, y, z) => {
      x *= cells; y *= cells; z *= cells;
      const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z), fx = x - X, fy = y - Y, fz = z - Z;
      const u = fade(fx), v = fade(fy), w = fade(fz);
      let sum = 0;
      for (let c = 0; c < 8; c++) {
        const i = c & 1, j = c >> 1 & 1, k = c >> 2;
        const at = 3*((X + i)%cells + cells*((Y + j)%cells + cells*((Z + k)%cells)));
        sum += (i ? u : 1 - u)*(j ? v : 1 - v)*(k ? w : 1 - w)
          *(angle[at]*(fx - i) + angle[at + 1]*(fy - j) + angle[at + 2]*(fz - k));
      }
      return sum;
    };
  };
  const billow = cells => {
    const point = Float32Array.from({ length: cells**3*3 }, next);
    return (x, y, z) => {
      x *= cells; y *= cells; z *= cells;
      const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z);
      let best = 9;
      for (let c = 0; c < 27; c++) {
        const i = X + c%3 - 1, j = Y + (c/3 | 0)%3 - 1, k = Z + (c/9 | 0) - 1;
        const at = 3*((i + cells)%cells + cells*((j + cells)%cells + cells*((k + cells)%cells)));
        const dx = i + point[at] - x, dy = j + point[at + 1] - y, dz = k + point[at + 2] - z;
        best = Math.min(best, dx*dx + dy*dy + dz*dz);
      }
      return 1 - Math.min(1, Math.sqrt(best));
    };
  };
  const [s4, s8, s16, s32] = [4, 8, 16, 32].map(smooth), [b4, b8, b16] = [4, 8, 16].map(billow);
  const data = new Uint8Array(size**3*4), byte = v => Math.max(0, Math.min(255, v*255));
  for (let k = 0, at = 0; k < size; k++) for (let j = 0; j < size; j++) for (let i = 0; i < size; i++, at += 4) {
    const x = i/size, y = j/size, z = k/size;
    data[at] = byte(.5 + .62*(s4(x, y, z) + .5*s8(x, y, z) + .25*s16(x, y, z)));
    data[at + 1] = byte(.625*b4(x, y, z) + .25*b8(x, y, z) + .125*b16(x, y, z));
    data[at + 2] = byte(.5 + .62*(s8(x, y, z) + .5*s16(x, y, z) + .3*s32(x, y, z)));
    data[at + 3] = byte(.65*b8(x, y, z) + .35*b16(x, y, z));
  }
  return data;
}

export const QUAD = 'out vec2 uv0; void main() { uv0 = position.xy*.5 + .5; gl_Position = vec4(position.xy, 0., 1.); }';

export function pass(fragmentShader, uniforms, options = {}) {
  const material = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: QUAD, fragmentShader, uniforms,
                                              depthTest: false, depthWrite: false, ...options });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  mesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(mesh);
  return { scene, uniforms, material };
}

const FINISH = `
uniform sampler2D sum, glow; uniform float count, exposure; in vec2 uv0; out vec4 color;
vec3 film(vec3 x) {  // the ACES curve, as fitted by Stephen Hill
  x = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777)*x;
  x = (x*(x + .0245786) - .000090537)/(x*(.983729*x + .432951) + .238081);
  return clamp(mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602)*x, 0., 1.);
}
void main() {
  vec3 light = texture(sum, uv0).rgb/count + texture(glow, uv0).rgb;
  vec2 q = uv0 - .5;
  light *= exposure*(1. - .55*dot(q, q));
  vec3 c = film(light);
  color = vec4(mix(1.055*pow(c, vec3(1./2.4)) - .055, c*12.92, lessThan(c, vec3(.0031308))), 1.);
}`;
const BLUR = `
uniform sampler2D from; uniform vec2 along; uniform float gain, floor_; in vec2 uv0; out vec4 color;
void main() {
  vec3 light = vec3(0.); float total = 0.;
  for (int i = -12; i <= 12; i++) {
    float w = exp(-float(i*i)/50.);
    light += w*max(texture(from, uv0 + along*float(i)).rgb*gain - floor_, 0.); total += w;
  }
  color = vec4(light/total, 1.);
}`;

// scene: {draw(renderer, target, camera, time, jitter), camera, exposure, glow}
export async function film(scene) {
  const canvas = document.createElement('canvas');
  document.body.append(canvas);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.debug.onShaderError = (gl, program, vertex, fragment) =>
    report(gl.getShaderInfoLog(vertex) + gl.getShaderInfoLog(fragment) + gl.getProgramInfoLog(program));
  renderer.setSize(width, height, false);
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;  // the last pass does it
  renderer.autoClear = false;
  const target = (w, h, depthBuffer) => new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer });
  const shot = target(width, height, true), sum = target(width, height, false);
  const small = [0, 1].map(() => target(width >> 2, height >> 2, false));
  const flat = new THREE.Camera();
  const add = pass('uniform sampler2D from; in vec2 uv0; out vec4 color; void main() { color = min(texture(from, uv0), 200.); }',
                   { from: { value: shot.texture } }, { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor });
  const blur = pass(BLUR, { from: { value: null }, along: { value: new THREE.Vector2() }, gain: { value: 1 }, floor_: { value: 0 } });
  const finish = pass(FINISH, { sum: { value: sum.texture }, glow: { value: small[1].texture }, count: { value: samples },
                                exposure: { value: scene.exposure ?? 1 } });
  const pixels = new Uint8Array(width*height*4), gl = renderer.getContext();
  await scene.prepare?.(renderer);
  const wanted = only === null ? [...Array(frames).keys()] : only.split(',').map(Number);
  for (const frame of wanted) {
    await fetch('/turn');  // others draw on the same chip
    renderer.setRenderTarget(sum);
    renderer.setClearColor(0, 0);
    renderer.clear();
    for (let i = 0; i < samples; i++) {
      const halton = (n, base) => { let f = 1, r = 0; for (n++; n > 0; n = n/base | 0) { f /= base; r += f*(n%base); } return r; };
      const jitter = [halton(i, 2) - .5, halton(i, 3) - .5, (i + .5)/samples, i];
      scene.camera.setViewOffset(width, height, jitter[0], jitter[1], width, height);
      scene.camera.updateMatrixWorld();
      const time = (frame + .5*(i + .5)/samples)/frames;  // the shutter is open for half of the time
      scene.draw(renderer, shot, scene.camera, time%1, jitter);
      renderer.setRenderTarget(sum);
      renderer.render(add.scene, flat);
      gl.finish();
    }
    const amount = scene.glow ?? .12;
    for (const [from, to, along, gain, floor] of [[sum, small[0], [1.5/small[0].width, 0], amount/samples, amount*(scene.glowFrom ?? 1)],
                                                  [small[0], small[1], [0, 1.5/small[0].height], 1, 0]]) {
      blur.uniforms.from.value = from.texture;
      blur.uniforms.along.value.set(...along);
      blur.uniforms.gain.value = gain;
      blur.uniforms.floor_.value = floor;
      renderer.setRenderTarget(to);
      renderer.render(blur.scene, flat);
    }
    renderer.setRenderTarget(null);
    renderer.render(finish.scene, flat);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const problem = gl.isContextLost() ? 'the graphics chip gave up' : gl.getError() ? 'the graphics chip refused something'
      : pixels.every((v, i) => i%4 === 3 || v === 0) ? 'the picture is black' : '';
    if (problem) return report(`frame ${frame}: ${problem}`);
    await fetch(`/frame/${frame}`, { method: 'POST', body: pixels });
  }
  await fetch('/done', { method: 'POST' });
}

export const report = text => fetch('/error', { method: 'POST', body: String(text) });
addEventListener('error', event => report(event.message + ' ' + event.filename + ':' + event.lineno));
addEventListener('unhandledrejection', event => report(event.reason?.stack ?? event.reason));
