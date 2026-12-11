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
}
`;

export const STAR_FRAGMENT_SHADER = /* glsl */ `
uniform float uCoreSharpness;
uniform float uCoreBrightness;
uniform float uHaloStrength;
uniform float uHaloFalloff;
uniform float uCoreWhite;

varying vec3 vColor;
varying float vAlpha;
varying float vTwinkle;
varying float vHighlight;
varying float vPointSize;

void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;

  // Preserve visibility on tiny 2px distant stars while keeping close stars razor-sharp
  float sharpness = mix(10.0, uCoreSharpness, smoothstep(2.0, 6.5, vPointSize));
  float core = exp(-r * r * sharpness);

  // Tight colored corona fading smoothly to exact zero before the sprite boundary
  float corona = exp(-r * uHaloFalloff) * uHaloStrength * smoothstep(1.0, 0.25, r);

  vec3 col = mix(vColor, vec3(1.0), pow(core, 1.6) * uCoreWhite);
  float energy = (core * uCoreBrightness + corona) * vTwinkle * (1.0 + vHighlight * 0.65);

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
