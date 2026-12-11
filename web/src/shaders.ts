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

varying vec3 vColor;
varying float vAlpha;
varying float vTwinkle;
varying float vHighlight;

void main() {
  float isHovered = 1.0 - step(0.5, abs(aIndex - uHoveredIndex));
  float isSelected = 1.0 - step(0.5, abs(aIndex - uSelectedIndex));
  float highlight = max(isHovered, isSelected);
  float sizeScale = isSelected > 0.5 ? 2.15 : (isHovered > 0.5 ? 1.65 : 1.0);

  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  float dist = max(-mvPosition.z, 1.0);
  gl_PointSize = clamp(aSize * sizeScale * uPixelRatio * (180.0 / dist), 1.5, 42.0);
  gl_Position = projectionMatrix * mvPosition;

  vColor = aColor;
  vAlpha = highlight > 0.5 ? 1.0 : aAlpha;
  vTwinkle = 0.86 + 0.14 * sin(uTime * 1.4 + aSeed * 6.2831);
  vHighlight = highlight;
}
`;

export const STAR_FRAGMENT_SHADER = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vTwinkle;
varying float vHighlight;

void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;

  float core = exp(-r * r * 14.0);
  float halo = exp(-r * 3.4) * 0.55;
  vec3 col = mix(vColor, vec3(1.0), core * 0.85);
  float intensity = (core + halo) * vTwinkle * (1.0 + vHighlight * 0.55);
  float alpha = clamp((core + halo) * vAlpha, 0.0, 1.0);

  gl_FragColor = vec4(col * intensity, alpha);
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

  float core = exp(-r * r * 26.0) * 1.35;
  float innerGlow = exp(-r * 5.2) * 0.62;
  float halo = exp(-r * 2.8) * 0.36;

  // Delicate 4-point diffraction spikes
  float spikeH = exp(-abs(uv.y) * 34.0) * exp(-abs(uv.x) * 3.6);
  float spikeV = exp(-abs(uv.x) * 34.0) * exp(-abs(uv.y) * 3.6);
  float spikes = (spikeH + spikeV) * (0.38 + uHovered * 0.22);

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
