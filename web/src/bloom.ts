import * as THREE from "three";
import { FullScreenQuad, Pass } from "three/examples/jsm/postprocessing/Pass.js";

const FULLSCREEN_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// Soft-knee threshold + smooth HDR luminance cap so dense additive clusters
// emit a smooth circular aura instead of blowing out into white clouds.
const PREFILTER_FRAG = /* glsl */ `
uniform sampler2D tDiffuse;
uniform vec2 uTexelSize;
uniform float uThreshold;
uniform float uKnee;
uniform float uCap;
varying vec2 vUv;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 prefilter(vec3 c) {
  float br = max(c.r, max(c.g, c.b));
  float knee = max(uThreshold * uKnee, 1e-4);
  float soft = clamp(br - uThreshold + knee, 0.0, 2.0 * knee);
  soft = (soft * soft) / (4.0 * knee + 1e-4);
  float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
  vec3 outCol = c * contrib;

  // Softly compress extreme additive pileups while preserving hue
  float l = luma(outCol);
  if (l > 0.0 && uCap > 0.0) {
    outCol *= uCap / (uCap + l);
  }
  return outCol;
}

void main() {
  // 4-tap box prefilter with Karis weighting to eliminate subpixel fireflies
  vec2 d = uTexelSize * 0.5;
  vec3 c0 = prefilter(texture2D(tDiffuse, vUv + vec2(-d.x, -d.y)).rgb);
  vec3 c1 = prefilter(texture2D(tDiffuse, vUv + vec2( d.x, -d.y)).rgb);
  vec3 c2 = prefilter(texture2D(tDiffuse, vUv + vec2(-d.x,  d.y)).rgb);
  vec3 c3 = prefilter(texture2D(tDiffuse, vUv + vec2( d.x,  d.y)).rgb);

  float w0 = 1.0 / (1.0 + luma(c0));
  float w1 = 1.0 / (1.0 + luma(c1));
  float w2 = 1.0 / (1.0 + luma(c2));
  float w3 = 1.0 / (1.0 + luma(c3));

  vec3 sum = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / (w0 + w1 + w2 + w3);
  gl_FragColor = vec4(sum, 1.0);
}
`;

// 13-tap Jimenez (SIGGRAPH 2014) isotropic downsample to avoid square separable ringing
const DOWNSAMPLE_FRAG = /* glsl */ `
uniform sampler2D tDiffuse;
uniform vec2 uTexelSize;
varying vec2 vUv;

void main() {
  vec2 d = uTexelSize;

  vec3 a = texture2D(tDiffuse, vUv + vec2(-2.0 * d.x,  2.0 * d.y)).rgb;
  vec3 b = texture2D(tDiffuse, vUv + vec2( 0.0,        2.0 * d.y)).rgb;
  vec3 c = texture2D(tDiffuse, vUv + vec2( 2.0 * d.x,  2.0 * d.y)).rgb;

  vec3 d0 = texture2D(tDiffuse, vUv + vec2(-2.0 * d.x, 0.0)).rgb;
  vec3 e  = texture2D(tDiffuse, vUv).rgb;
  vec3 f  = texture2D(tDiffuse, vUv + vec2( 2.0 * d.x, 0.0)).rgb;

  vec3 g = texture2D(tDiffuse, vUv + vec2(-2.0 * d.x, -2.0 * d.y)).rgb;
  vec3 h = texture2D(tDiffuse, vUv + vec2( 0.0,       -2.0 * d.y)).rgb;
  vec3 i = texture2D(tDiffuse, vUv + vec2( 2.0 * d.x, -2.0 * d.y)).rgb;

  vec3 j = texture2D(tDiffuse, vUv + vec2(-d.x,  d.y)).rgb;
  vec3 k = texture2D(tDiffuse, vUv + vec2( d.x,  d.y)).rgb;
  vec3 l = texture2D(tDiffuse, vUv + vec2(-d.x, -d.y)).rgb;
  vec3 m = texture2D(tDiffuse, vUv + vec2( d.x, -d.y)).rgb;

  vec3 col = e * 0.125;
  col += (a + c + g + i) * 0.03125;
  col += (b + d0 + f + h) * 0.0625;
  col += (j + k + l + m) * 0.125;

  gl_FragColor = vec4(col, 1.0);
}
`;

// 9-tap 3x3 tent upsample; iterated across mips this approximates a circular Gaussian
const UPSAMPLE_FRAG = /* glsl */ `
uniform sampler2D tDiffuse;
uniform vec2 uTexelSize;
uniform float uRadius;
varying vec2 vUv;

void main() {
  vec2 d = uTexelSize * uRadius;

  vec3 sum = texture2D(tDiffuse, vUv + vec2(-d.x,  d.y)).rgb * 1.0;
  sum     += texture2D(tDiffuse, vUv + vec2( 0.0,  d.y)).rgb * 2.0;
  sum     += texture2D(tDiffuse, vUv + vec2( d.x,  d.y)).rgb * 1.0;

  sum     += texture2D(tDiffuse, vUv + vec2(-d.x,  0.0)).rgb * 2.0;
  sum     += texture2D(tDiffuse, vUv).rgb                    * 4.0;
  sum     += texture2D(tDiffuse, vUv + vec2( d.x,  0.0)).rgb * 2.0;

  sum     += texture2D(tDiffuse, vUv + vec2(-d.x, -d.y)).rgb * 1.0;
  sum     += texture2D(tDiffuse, vUv + vec2( 0.0, -d.y)).rgb * 2.0;
  sum     += texture2D(tDiffuse, vUv + vec2( d.x, -d.y)).rgb * 1.0;

  gl_FragColor = vec4((sum / 16.0) * 0.85, 1.0);
}
`;

const COMPOSITE_FRAG = /* glsl */ `
uniform sampler2D tScene;
uniform sampler2D tBloom;
uniform float uStrength;
varying vec2 vUv;

void main() {
  vec4 base = texture2D(tScene, vUv);
  vec3 bloom = texture2D(tBloom, vUv).rgb;
  gl_FragColor = vec4(base.rgb + bloom * (uStrength * 0.42), base.a);
}
`;

export interface MipBloomOptions {
  strength?: number;
  radius?: number;
  threshold?: number;
  knee?: number;
  cap?: number;
  mipCount?: number;
}

export class MipBloomPass extends Pass {
  strength: number;
  radius: number;
  threshold: number;
  knee: number;
  cap: number;

  private mipCount: number;
  private mips: THREE.WebGLRenderTarget[] = [];
  private prefilterMat: THREE.ShaderMaterial;
  private downsampleMat: THREE.ShaderMaterial;
  private upsampleMat: THREE.ShaderMaterial;
  private compositeMat: THREE.ShaderMaterial;
  private quad: FullScreenQuad;

  constructor(width: number, height: number, opts: MipBloomOptions = {}) {
    super();
    this.strength = opts.strength ?? 0.32;
    this.radius = opts.radius ?? 1.1;
    this.threshold = opts.threshold ?? 0.65;
    this.knee = opts.knee ?? 0.45;
    this.cap = opts.cap ?? 1.5;
    this.mipCount = opts.mipCount ?? 6;
    this.needsSwap = true;

    this.prefilterMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: PREFILTER_FRAG,
      uniforms: {
        tDiffuse: { value: null },
        uTexelSize: { value: new THREE.Vector2() },
        uThreshold: { value: this.threshold },
        uKnee: { value: this.knee },
        uCap: { value: this.cap },
      },
      depthTest: false,
      depthWrite: false,
    });

    this.downsampleMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: DOWNSAMPLE_FRAG,
      uniforms: {
        tDiffuse: { value: null },
        uTexelSize: { value: new THREE.Vector2() },
      },
      depthTest: false,
      depthWrite: false,
    });

    this.upsampleMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: UPSAMPLE_FRAG,
      uniforms: {
        tDiffuse: { value: null },
        uTexelSize: { value: new THREE.Vector2() },
        uRadius: { value: this.radius },
      },
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });

    this.compositeMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: COMPOSITE_FRAG,
      uniforms: {
        tScene: { value: null },
        tBloom: { value: null },
        uStrength: { value: this.strength },
      },
      depthTest: false,
      depthWrite: false,
    });

    this.quad = new FullScreenQuad(this.prefilterMat);
    this.allocMips(width, height);
  }

  private allocMips(width: number, height: number): void {
    for (const rt of this.mips) rt.dispose();
    this.mips = [];

    let w = Math.max(2, Math.floor(width / 2));
    let h = Math.max(2, Math.floor(height / 2));

    for (let i = 0; i < this.mipCount; i++) {
      this.mips.push(
        new THREE.WebGLRenderTarget(w, h, {
          type: THREE.HalfFloatType,
          minFilter: THREE.LinearFilter,
          magFilter: THREE.LinearFilter,
          wrapS: THREE.ClampToEdgeWrapping,
          wrapT: THREE.ClampToEdgeWrapping,
          depthBuffer: false,
          stencilBuffer: false,
        }),
      );
      w = Math.max(2, Math.floor(w / 2));
      h = Math.max(2, Math.floor(h / 2));
    }
  }

  setSize(width: number, height: number): void {
    this.allocMips(width, height);
  }

  render(
    renderer: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget,
  ): void {
    const oldAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    // 1. Prefilter scene into mip[0] (half-res)
    this.prefilterMat.uniforms.tDiffuse.value = readBuffer.texture;
    this.prefilterMat.uniforms.uTexelSize.value.set(1 / readBuffer.width, 1 / readBuffer.height);
    this.prefilterMat.uniforms.uThreshold.value = this.threshold;
    this.prefilterMat.uniforms.uKnee.value = this.knee;
    this.prefilterMat.uniforms.uCap.value = this.cap;
    this.quad.material = this.prefilterMat;
    renderer.setRenderTarget(this.mips[0]);
    renderer.clear();
    this.quad.render(renderer);

    // 2. Downsample chain: mip[i-1] -> mip[i]
    this.quad.material = this.downsampleMat;
    for (let i = 1; i < this.mips.length; i++) {
      const src = this.mips[i - 1];
      const dst = this.mips[i];
      this.downsampleMat.uniforms.tDiffuse.value = src.texture;
      this.downsampleMat.uniforms.uTexelSize.value.set(1 / src.width, 1 / src.height);
      renderer.setRenderTarget(dst);
      renderer.clear();
      this.quad.render(renderer);
    }

    // 3. Additive tent upsample chain: mip[i] -> mip[i-1] (without clearing dst!)
    this.upsampleMat.uniforms.uRadius.value = this.radius;
    this.quad.material = this.upsampleMat;
    for (let i = this.mips.length - 1; i > 0; i--) {
      const src = this.mips[i];
      const dst = this.mips[i - 1];
      this.upsampleMat.uniforms.tDiffuse.value = src.texture;
      this.upsampleMat.uniforms.uTexelSize.value.set(1 / src.width, 1 / src.height);
      renderer.setRenderTarget(dst);
      this.quad.render(renderer);
    }

    // 4. Composite full-res sharp scene + circular bloom mip[0]
    this.compositeMat.uniforms.tScene.value = readBuffer.texture;
    this.compositeMat.uniforms.tBloom.value = this.mips[0].texture;
    this.compositeMat.uniforms.uStrength.value = this.strength;
    this.quad.material = this.compositeMat;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    renderer.clear();
    this.quad.render(renderer);

    renderer.autoClear = oldAutoClear;
  }

  dispose(): void {
    for (const rt of this.mips) rt.dispose();
    this.prefilterMat.dispose();
    this.downsampleMat.dispose();
    this.upsampleMat.dispose();
    this.compositeMat.dispose();
    this.quad.dispose();
  }
}
