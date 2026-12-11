export const STAR_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aSize;
attribute float aAlpha;
attribute float aSeed;
attribute float aIndex;

uniform float uTime;
uniform float uPixelRatio;
uniform float uHoveredIndex;
uniform float uSelectedIndex;
uniform float uSizeScale;
uniform float uMaxPointSize;

varying vec3 vColor;
varying float vAlpha;
varying float vTwinkle;
varying float vHighlight;
varying float vPointSize;
varying float vHero;

void main() {
  float isHovered = 1.0 - step(0.5, abs(aIndex - uHoveredIndex));
  float isSelected = 1.0 - step(0.5, abs(aIndex - uSelectedIndex));
  float highlight = max(isHovered, isSelected);
  float selectBoost = isSelected > 0.5 ? 1.85 : (isHovered > 0.5 ? 1.45 : 1.0);

  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  float dist = max(-mvPosition.z, 1.0);

  // Softened zoom attenuation so stars stay crisp pinpoints up close
  float atten = pow(165.0 / dist, 0.78);
  float rawSize = aSize * uSizeScale * selectBoost * uPixelRatio * atten;
  float maxPx = uMaxPointSize * uPixelRatio * (highlight > 0.5 ? 1.4 : 1.0);
  float pointSize = clamp(rawSize, 1.6 * uPixelRatio, maxPx);

  gl_PointSize = pointSize;
  gl_Position = projectionMatrix * mvPosition;

  vColor = aColor;
  vAlpha = highlight > 0.5 ? 1.0 : aAlpha;
  vTwinkle = 0.88 + 0.12 * sin(uTime * 1.4 + aSeed * 6.2831);
  vHighlight = highlight;
  vPointSize = pointSize / max(uPixelRatio, 1.0);
  vHero = max(highlight, smoothstep(6.8, 8.9, aSize));
}
`;

export const STAR_FRAGMENT_SHADER = /* glsl */ `
uniform float uCoreSharpness;
uniform float uCoreBrightness;
uniform float uHaloStrength;
uniform float uHaloFalloff;
uniform float uCoreWhite;
uniform float uSpikeStrength;

varying vec3 vColor;
varying float vAlpha;
varying float vTwinkle;
varying float vHighlight;
varying float vPointSize;
varying float vHero;

void main() {
  vec2 uv = (gl_PointCoord - 0.5) * 2.0;
  float r = length(uv);
  if (r > 1.0) discard;

  // Preserve visibility on tiny 2px distant stars while keeping close stars razor-sharp
  float sharpness = mix(10.0, uCoreSharpness, smoothstep(2.0, 6.5, vPointSize));
  float core = exp(-r * r * sharpness);

  // Tight colored corona fading smoothly to exact zero before the sprite boundary
  float corona = exp(-r * uHaloFalloff) * uHaloStrength * smoothstep(1.0, 0.25, r);

  // Subtle 4-point optical diffraction spikes on bright hero & selected stars up close
  float spikeMask = vHero * smoothstep(8.5, 15.5, vPointSize) * uSpikeStrength;
  float spikeH = exp(-abs(uv.y) * 42.0) * exp(-abs(uv.x) * 4.2);
  float spikeV = exp(-abs(uv.x) * 42.0) * exp(-abs(uv.y) * 4.2);
  float spikes = (spikeH + spikeV) * 0.42 * spikeMask * smoothstep(1.0, 0.32, r);

  vec3 col = mix(vColor, vec3(1.0), pow(core, 1.6) * uCoreWhite);
  float energy = (core * uCoreBrightness + corona + spikes) * vTwinkle * (1.0 + vHighlight * 0.65);

  gl_FragColor = vec4(col * energy, vAlpha);
}
`;

export const ORIGIN_VERTEX_SHADER = /* glsl */ `
uniform float uScale;
varying vec2 vUv;

void main() {
  vUv = uv;
  vec4 mvCenter = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  mvCenter.xy += position.xy * uScale;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const ORIGIN_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform float uHovered;
varying vec2 vUv;

void main() {
  vec2 uv = (vUv - 0.5) * 2.0;
  float r = length(uv);
  if (r > 1.0) discard;

  // Gentle double-beat heartbeat pulse
  float phase = fract(uTime * 0.38);
  float beat1 = exp(-pow((phase - 0.14) * 14.0, 2.0)) * 0.24;
  float beat2 = exp(-pow((phase - 0.30) * 18.0, 2.0)) * 0.14;
  float pulse = 1.0 + beat1 + beat2 + 0.05 * sin(uTime * 1.2) + uHovered * 0.28;

  float core = exp(-r * r * 36.0) * 1.45;
  float innerGlow = exp(-r * 6.0) * 0.52;
  float halo = exp(-r * 3.2) * 0.28;

  // Delicate 4-point diffraction spikes
  float spikeH = exp(-abs(uv.y) * 38.0) * exp(-abs(uv.x) * 3.8);
  float spikeV = exp(-abs(uv.x) * 38.0) * exp(-abs(uv.y) * 3.8);
  float spikes = (spikeH + spikeV) * (0.4 + uHovered * 0.22);

  vec3 coreColor = vec3(1.0, 0.839, 0.647);   // #ffd6a5 warm rose-gold
  vec3 haloColor = vec3(1.0, 0.620, 0.733);   // #ff9ebb soft rose
  vec3 col = mix(haloColor, coreColor, clamp(core + innerGlow * 0.8, 0.0, 1.0));
  col = mix(col, vec3(1.0), clamp(core * 0.75, 0.0, 1.0));

  float edgeFade = smoothstep(1.0, 0.68, r);
  float energy = (core + innerGlow + halo + spikes) * pulse * edgeFade;
  float alpha = clamp(energy, 0.0, 1.0);

  gl_FragColor = vec4(col * energy, alpha);
}
`;

// Infinite 3D procedural cosmic skybox (rotates with camera, zero seams)
export const SKY_VERTEX_SHADER = /* glsl */ `
varying vec3 vDir;

void main() {
  vDir = normalize(position);
  mat4 rotView = mat4(mat3(modelViewMatrix));
  vec4 clip = projectionMatrix * rotView * vec4(position, 1.0);
  gl_Position = clip.xyww;
}
`;

export const SKY_FRAGMENT_SHADER = /* glsl */ `
uniform float uSkyBrightness;
varying vec3 vDir;

float hash3(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.1, 0.2, 0.3));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);

  float n000 = hash3(i + vec3(0.0, 0.0, 0.0));
  float n100 = hash3(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash3(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash3(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash3(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash3(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash3(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash3(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fbm3(vec3 p) {
  float sum = 0.0;
  float amp = 0.52;
  for (int i = 0; i < 4; i++) {
    sum += amp * noise3(p);
    p = p * 2.04 + vec3(13.1, 7.7, 19.3);
    amp *= 0.5;
  }
  return sum;
}

void main() {
  vec3 d = normalize(vDir);

  // Tilt galactic band ~32 deg so the Milky Way sweeps diagonally across the sky
  float ct = 0.848;
  float st = 0.530;
  vec3 g = vec3(d.x, d.y * ct - d.z * st, d.y * st + d.z * ct);

  // Deep obsidian-midnight sky base
  vec3 baseCol = mix(vec3(0.0025, 0.0038, 0.0095), vec3(0.0055, 0.008, 0.019), 0.5 - 0.5 * d.y);

  // Soft galactic band envelope + domain-warped cosmic filaments
  float band = exp(-pow(g.y * 2.9, 2.0));
  float broad = exp(-pow(g.y * 1.45, 2.0));

  vec3 warp = vec3(
    fbm3(g * 2.1 + vec3(1.2, 4.5, 2.8)),
    fbm3(g * 2.1 + vec3(8.3, 1.7, 5.4)),
    fbm3(g * 2.1 + vec3(3.6, 7.1, 9.2))
  );
  float cloud = fbm3(g * 2.8 + warp * 1.15);
  float wisps = smoothstep(0.32, 0.78, cloud);

  // Dark cosmic dust rift running irregularly through the Milky Way spine
  float riftNoise = fbm3(g * 4.8 + warp * 0.9 + vec3(4.1, 2.3, 6.7));
  float dustLane = smoothstep(0.46, 0.76, riftNoise) * exp(-pow(g.y * 6.5, 2.0));

  // Subtle deep-space palette: cosmic navy, dusty violet, faint warm rose-amber core
  float warmMask = smoothstep(0.38, 0.74, fbm3(g * 1.7 + vec3(11.4, 3.2, 5.9)));
  vec3 navyBand = vec3(0.016, 0.026, 0.062);
  vec3 violetNeb = vec3(0.036, 0.020, 0.052);
  vec3 warmNeb = vec3(0.044, 0.027, 0.030);

  vec3 bandCol = mix(navyBand, mix(violetNeb, warmNeb, warmMask), wisps * 0.78);
  vec3 milkyWay = bandCol * (band * (0.45 + 0.95 * wisps) + broad * 0.16 * wisps);
  milkyWay *= (1.0 - dustLane * 0.72);

  // Faint deep-field background nebula pockets away from the band
  float farPockets = smoothstep(0.56, 0.88, fbm3(d * 3.2 + vec3(2.4, 9.1, 1.3)));
  vec3 farGlow = mix(vec3(0.008, 0.014, 0.032), vec3(0.022, 0.013, 0.028), warmMask) * farPockets * 0.55;

  vec3 col = baseCol + (milkyWay + farGlow) * uSkyBrightness;
  gl_FragColor = vec4(col, 1.0);
}
`;

// Deep-field distant stars + subtle drifting mid-galaxy dust motes
export const BG_STAR_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aSize;
attribute float aAlpha;
attribute float aSeed;
attribute float aDrift;

uniform float uTime;
uniform float uPixelRatio;
uniform float uBgOpacity;

varying vec3 vColor;
varying float vAlpha;

void main() {
  vec3 pos = position;
  if (aDrift > 0.5) {
    float t = uTime * 0.12 + aSeed * 6.28318;
    pos.x += sin(t) * 1.6;
    pos.y += cos(t * 0.8 + aSeed * 11.0) * 1.1;
    pos.z += sin(t * 0.65 + aSeed * 5.0) * 1.6;
  }

  vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
  float dist = max(-mvPosition.z, 1.0);
  float px = aDrift > 0.5
    ? clamp(aSize * uPixelRatio * (120.0 / dist), 1.0, 3.2 * uPixelRatio)
    : aSize * uPixelRatio;

  gl_PointSize = px;
  gl_Position = projectionMatrix * mvPosition;

  float twinkle = 0.8 + 0.2 * sin(uTime * (0.7 + aSeed * 1.1) + aSeed * 6.28318);
  vColor = aColor;
  vAlpha = aAlpha * twinkle * uBgOpacity;
}
`;

export const BG_STAR_FRAGMENT_SHADER = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;

void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  float core = exp(-r * r * 7.5) * smoothstep(1.0, 0.25, r);
  gl_FragColor = vec4(vColor * core, vAlpha);
}
`;

// Domain-warped volumetric-style constellation gas cloud billboards (single instanced draw call)
export const NEBULA_VERTEX_SHADER = /* glsl */ `
attribute vec3 aCloudPos;
attribute vec3 aCloudColor;
attribute vec3 aCloudAccent;
attribute float aCloudSize;
attribute float aCloudAlpha;
attribute float aCloudSeed;

uniform float uTime;
uniform float uNebulaScale;

varying vec2 vUv;
varying vec3 vColor;
varying vec3 vAccent;
varying float vAlpha;
varying float vSeed;
varying float vNearFade;

void main() {
  vUv = uv;
  vColor = aCloudColor;
  vAccent = aCloudAccent;
  vAlpha = aCloudAlpha;
  vSeed = aCloudSeed;

  vec4 mvCenter = modelViewMatrix * vec4(aCloudPos, 1.0);
  float camDist = max(-mvCenter.z, 0.01);

  // Fade gently as camera flies right through a gas cloud so stars stay crystal clear
  vNearFade = smoothstep(5.5, 28.0, camDist);

  float spin = (fract(aCloudSeed * 17.31) - 0.5) * 0.025;
  float ang = aCloudSeed * 6.28318 + uTime * spin;
  float c = cos(ang);
  float s = sin(ang);
  vec2 rot = vec2(position.x * c - position.y * s, position.x * s + position.y * c);

  mvCenter.xy += rot * aCloudSize * uNebulaScale;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const NEBULA_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform float uNebulaOpacity;

varying vec2 vUv;
varying vec3 vColor;
varying vec3 vAccent;
varying float vAlpha;
varying float vSeed;
varying float vNearFade;

float hash2(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash2(i);
  float b = hash2(i + vec2(1.0, 0.0));
  float c = hash2(i + vec2(0.0, 1.0));
  float d = hash2(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(vec2 p) {
  float sum = 0.0;
  float amp = 0.54;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    sum += amp * noise2(p);
    p = rot * p * 2.05 + vec2(11.7, 6.3);
    amp *= 0.5;
  }
  return sum;
}

void main() {
  vec2 p = (vUv - 0.5) * 2.0;
  float r = length(p);
  if (r > 1.0) discard;

  vec2 seedOffset = vec2(vSeed * 43.7, fract(vSeed * 13.37) * 61.3);
  vec2 flow = vec2(uTime * 0.011, -uTime * 0.008);
  vec2 np = p * 2.05 + seedOffset;

  // Domain-warped FBM produces organic ionized wisps & filaments instead of round blobs
  vec2 q = vec2(
    fbm2(np + flow),
    fbm2(np + vec2(5.2, 1.3) - flow * 0.7)
  );
  float f = fbm2(np + 1.55 * q);

  float radial = pow(smoothstep(1.0, 0.0, r), 2.1);
  float wisps = smoothstep(0.22, 0.86, f);
  float ridge = smoothstep(0.42, 0.85, f) * (1.0 - smoothstep(0.75, 0.98, f));
  float density = radial * (wisps * 0.72 + ridge * 0.55);

  vec3 col = mix(vAccent, vColor, smoothstep(0.28, 0.78, f));
  float alpha = clamp(density * vAlpha * vNearFade * uNebulaOpacity, 0.0, 1.0);

  gl_FragColor = vec4(col, alpha);
}
`;
