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
uniform vec4 uDenseClouds[24];
uniform float uDenseOcclusion;
uniform float uDenseScale;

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

  vec3 starCol = aColor;
  float starAlpha = highlight > 0.5 ? 1.0 : aAlpha;

  // True 3D foreground/background star occlusion + subtle interstellar reddening behind dense dust banks
  if (uDenseOcclusion > 0.01 && highlight < 0.5) {
    vec3 rayVec = position - cameraPosition;
    float starDist = length(rayVec);
    vec3 rayDir = rayVec / max(starDist, 0.001);
    float transmit = 1.0;

    for (int i = 0; i < 24; i++) {
      vec4 c = uDenseClouds[i];
      float cAlpha = fract(c.w);
      if (cAlpha < 0.005) continue;
      float baseRad = floor(c.w) * 0.1;

      vec3 oc = c.xyz - cameraPosition;
      float t = dot(oc, rayDir);
      if (t <= 10.0) continue;

      float nearFade = smoothstep(10.0, 34.0, t);
      float rad = baseRad * uDenseScale * mix(0.76, 1.0, nearFade);
      if (starDist <= t - rad * 0.45) continue;

      vec3 perp = oc - rayDir * t;
      float d2 = dot(perp, perp);
      float r2 = rad * rad;
      if (d2 < r2) {
        float rn = sqrt(d2 / r2);
        float behind = smoothstep(t - rad * 0.45, t + rad * 0.55, starDist);
        float profile = pow(smoothstep(1.0, 0.08, rn), 1.45);
        float block = clamp(profile * behind * nearFade * cAlpha * uDenseOcclusion * 0.94, 0.0, 0.94);
        transmit *= (1.0 - block);
      }
    }

    float ext = 1.0 - transmit;
    starAlpha *= (1.0 - ext * 0.92);
    // Real cosmic dust extinction: stars peering through dense wispy edges shift slightly warmer amber
    vec3 reddened = starCol * vec3(1.12, 0.72, 0.50);
    starCol = mix(starCol, reddened, smoothstep(0.14, 0.78, ext) * 0.62);
  }

  vColor = starCol;
  vAlpha = starAlpha;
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

export const SKY_BAKE_VERTEX_SHADER = /* glsl */ `
varying vec3 vDir;

void main() {
  vDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// One-shot procedural deep-space bake (Milky Way + dust rifts + 6 distant spiral galaxies -> CubeMap)
export const SKY_BAKE_FRAGMENT_SHADER = /* glsl */ `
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

  // Subtle distant deep-field spiral galaxies baked into the skybox (zero extra draw calls)
  vec3 galaxies = vec3(0.0);
  {
    vec3 gc[6];
    gc[0] = normalize(vec3( 0.58,  0.46, -0.67));
    gc[1] = normalize(vec3(-0.71,  0.34,  0.61));
    gc[2] = normalize(vec3(-0.42, -0.58, -0.70));
    gc[3] = normalize(vec3( 0.77, -0.44,  0.46));
    gc[4] = normalize(vec3( 0.14,  0.79,  0.60));
    gc[5] = normalize(vec3(-0.22, -0.81,  0.54));

    float gRad[6];
    gRad[0] = 0.042; gRad[1] = 0.032; gRad[2] = 0.038;
    gRad[3] = 0.028; gRad[4] = 0.034; gRad[5] = 0.025;

    float gTilt[6];
    gTilt[0] = 2.6; gTilt[1] = 1.9; gTilt[2] = 3.1;
    gTilt[3] = 2.2; gTilt[4] = 1.6; gTilt[5] = 2.8;

    float gTwist[6];
    gTwist[0] = 5.2; gTwist[1] = -4.6; gTwist[2] = 6.0;
    gTwist[3] = -5.5; gTwist[4] = 4.4; gTwist[5] = -5.0;

    for (int i = 0; i < 6; i++) {
      float dp = dot(d, gc[i]);
      if (dp > 0.985) {
        vec3 refUp = abs(gc[i].y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 uAxis = normalize(cross(refUp, gc[i]));
        vec3 vAxis = cross(gc[i], uAxis);
        vec2 loc = vec2(dot(d, uAxis), dot(d, vAxis)) / gRad[i];
        // Rotate & tilt into an inclined disc
        float ca = cos(float(i) * 1.13 + 0.4);
        float sa = sin(float(i) * 1.13 + 0.4);
        vec2 rot = vec2(loc.x * ca - loc.y * sa, (loc.x * sa + loc.y * ca) * gTilt[i]);
        float r = length(rot);
        if (r < 1.25) {
          float ang = atan(rot.y, rot.x);
          float arms = pow(0.5 + 0.5 * cos(ang * 2.0 + r * gTwist[i]), 2.6);
          float disc = exp(-r * 3.1) * (0.35 + 0.85 * arms) * smoothstep(1.25, 0.25, r);
          float core = exp(-r * r * 26.0) * 1.25;
          vec3 coreCol = vec3(0.24, 0.20, 0.16);
          vec3 armCol = mod(float(i), 2.0) < 0.5
            ? vec3(0.11, 0.15, 0.24)
            : vec3(0.20, 0.13, 0.18);
          galaxies += coreCol * core + armCol * disc;
        }
      }
    }
  }

  // Encode detail via sqrt() so RGBA8 keeps sub-1-LSB precision across dark Milky Way clouds
  vec3 detail = clamp(milkyWay + farGlow + galaxies, 0.0, 1.0);
  gl_FragColor = vec4(sqrt(detail), 1.0);
}
`;

// Runtime skybox: analytical float32 zenith gradient + single cubemap lookup (replaces 28 3D FBM octaves/px)
export const SKY_FRAGMENT_SHADER = /* glsl */ `
uniform samplerCube uSkyMap;
uniform float uSkyBrightness;
varying vec3 vDir;

void main() {
  vec3 d = normalize(vDir);
  vec3 baseCol = mix(vec3(0.0025, 0.0038, 0.0095), vec3(0.0055, 0.008, 0.019), 0.5 - 0.5 * d.y);
  vec3 enc = textureCube(uSkyMap, d).rgb;
  vec3 detail = enc * enc;
  gl_FragColor = vec4(baseCol + detail * uSkyBrightness, 1.0);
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

// One-shot GPU bake of a 2x2 domain-warped FBM cloud atlas (RG = ionized nebula, BA = dark dust)
export const CLOUD_ATLAS_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;

void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const CLOUD_ATLAS_BAKE_FRAGMENT_SHADER = /* glsl */ `
varying vec2 vUv;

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

float fbmNeb(vec2 p) {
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

float fbmDark(vec2 p) {
  float sum = 0.0;
  float amp = 0.54;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    sum += amp * noise2(p);
    p = rot * p * 2.08 + vec2(7.3, 14.1);
    amp *= 0.5;
  }
  return sum;
}

float evalNeb(vec2 np, vec2 flow) {
  vec2 q = vec2(
    fbmNeb(np + flow),
    fbmNeb(np + vec2(5.2, 1.3) - flow * 0.7)
  );
  return fbmNeb(np + 1.55 * q);
}

float evalDark(vec2 np, vec2 flow) {
  vec2 q = vec2(
    fbmDark(np + flow),
    fbmDark(np + vec2(4.7, 2.9) - flow * 0.6)
  );
  return fbmDark(np + 1.75 * q);
}

void main() {
  vec2 tile = floor(vUv * 2.0);
  float tileIdx = tile.y * 2.0 + tile.x;
  vec2 localUv = fract(vUv * 2.0);
  vec2 p = (localUv - 0.5) * 2.0;

  vec2 offN = vec2(tileIdx * 19.7 + 7.3, tileIdx * 31.1 + 13.7);
  vec2 offD = vec2(tileIdx * 23.9 + 41.2, tileIdx * 17.3 + 29.4);

  vec2 npN = p * 2.05 + offN;
  vec2 npD = p * 2.25 + offD;

  // Two gently phase-shifted warps per tile let runtime clouds breathe via a single texture fetch
  float nebA = evalNeb(npN, vec2(0.0));
  float nebB = evalNeb(npN, vec2(0.36, -0.26));
  float darkA = evalDark(npD, vec2(0.0));
  float darkB = evalDark(npD, vec2(0.30, -0.22));

  gl_FragColor = clamp(vec4(nebA, nebB, darkA, darkB), 0.0, 1.0);
}
`;

// Domain-warped constellation & bridge gas cloud billboards (vertex-culled + baked atlas lookup)
export const NEBULA_VERTEX_SHADER = /* glsl */ `
attribute vec3 aCloudPos;
attribute vec3 aCloudColor;
attribute vec3 aCloudAccent;
attribute float aCloudSize;
attribute float aCloudAlpha;
attribute float aCloudSeed;

uniform float uTime;
uniform float uNebulaOpacity;
uniform float uNebulaScale;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec3 vColor;
varying vec3 vAccent;
varying float vEffAlpha;
varying float vMorph;

void main() {
  vec4 mvCenter = modelViewMatrix * vec4(aCloudPos, 1.0);
  float viewZ = -mvCenter.z;
  float nearFade = smoothstep(7.5, 28.0, viewZ);
  float effAlpha = aCloudAlpha * nearFade * uNebulaOpacity;

  // Vertex-stage cull: behind camera, inside near fade, dimmed out, or slider at 0 -> 0 fragments
  if (viewZ <= 7.5 || effAlpha < 0.002) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float tileIdx = min(floor(aCloudSeed * 4.0), 3.0);
  vec2 tileOrigin = vec2(mod(tileIdx, 2.0), floor(tileIdx * 0.5)) * 0.5;
  float flipX = step(0.5, fract(aCloudSeed * 13.71));
  float flipY = step(0.5, fract(aCloudSeed * 29.37));
  vec2 fUv = vec2(mix(uv.x, 1.0 - uv.x, flipX), mix(uv.y, 1.0 - uv.y, flipY));

  vLocalPos = (uv - 0.5) * 2.0;
  vAtlasUv = tileOrigin + (0.003 + fUv * 0.494);
  vColor = aCloudColor;
  vAccent = aCloudAccent;
  vEffAlpha = effAlpha;
  vMorph = 0.5 + 0.5 * sin(uTime * 0.16 + aCloudSeed * 6.28318);

  float spin = (fract(aCloudSeed * 17.31) - 0.5) * 0.025;
  float ang = aCloudSeed * 6.28318 + uTime * spin;
  float c = cos(ang);
  float s = sin(ang);
  vec2 rot = vec2(position.x * c - position.y * s, position.x * s + position.y * c);

  // Subtly part near-plane footprint as cloud fades out to reduce close-up overdraw
  float nearTaper = mix(0.72, 1.0, nearFade);
  mvCenter.xy += rot * aCloudSize * uNebulaScale * nearTaper;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const NEBULA_FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D uCloudAtlas;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec3 vColor;
varying vec3 vAccent;
varying float vEffAlpha;
varying float vMorph;

void main() {
  float r2 = dot(vLocalPos, vLocalPos);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);

  vec2 s = texture2D(uCloudAtlas, vAtlasUv).rg;
  float f = mix(s.x, s.y, vMorph);

  float radial = pow(smoothstep(1.0, 0.0, r), 2.1);
  float wisps = smoothstep(0.22, 0.86, f);
  float ridge = smoothstep(0.42, 0.85, f) * (1.0 - smoothstep(0.75, 0.98, f));
  float density = radial * (wisps * 0.72 + ridge * 0.55);

  vec3 col = mix(vAccent, vColor, smoothstep(0.28, 0.78, f));
  float alpha = clamp(density * vEffAlpha, 0.0, 1.0);

  gl_FragColor = vec4(col, alpha);
}
`;

// Curved macro semantic bridges connecting related constellations in 1024-D embedding space
export const BRIDGE_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aT;
attribute float aAlpha;

varying vec3 vColor;
varying float vT;
varying float vAlpha;

void main() {
  vColor = aColor;
  vT = aT;
  vAlpha = aAlpha;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const BRIDGE_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform float uOpacity;

varying vec3 vColor;
varying float vT;
varying float vAlpha;

void main() {
  // Soft taper at both endpoints so arcs emerge gently from constellation clouds
  float ends = smoothstep(0.0, 0.16, vT) * smoothstep(1.0, 0.84, vT);
  float shimmer = 0.88 + 0.12 * sin(vT * 12.566 - uTime * 0.65);
  float alpha = ends * vAlpha * uOpacity * shimmer;
  if (alpha < 0.002) discard;
  gl_FragColor = vec4(vColor, alpha);
}
`;

// Interactive radial filaments fanning out from a selected star + exploration breadcrumb trail
export const FILAMENT_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor;
attribute float aT;
attribute float aAlpha;
attribute float aKind;

varying vec3 vColor;
varying float vT;
varying float vAlpha;
varying float vKind;

void main() {
  vColor = aColor;
  vT = aT;
  vAlpha = aAlpha;
  vKind = aKind;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const FILAMENT_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform float uFade;

varying vec3 vColor;
varying float vT;
varying float vAlpha;
varying float vKind;

void main() {
  float alpha;
  if (vKind < 0.5) {
    // Radial neighbor filament: bright near selected star with gentle outward light pulse
    float ends = smoothstep(0.0, 0.04, vT) * smoothstep(1.0, 0.88, vT);
    float falloff = mix(1.0, 0.52, vT);
    float pulse = 0.78 + 0.22 * sin(uTime * 2.4 - vT * 7.5);
    alpha = ends * falloff * pulse * vAlpha * uFade;
  } else {
    // Breadcrumb trail linking previously hopped stars
    float ends = smoothstep(0.0, 0.08, vT) * smoothstep(1.0, 0.92, vT);
    alpha = ends * vAlpha * uFade;
  }
  if (alpha < 0.002) discard;
  gl_FragColor = vec4(vColor, alpha);
}
`;

// Drifting interstellar dust motes streaming gently along the 26 semantic bridge splines
export const BRIDGE_DUST_VERTEX_SHADER = /* glsl */ `
attribute vec3 aP0;
attribute vec3 aCtrl;
attribute vec3 aP1;
attribute vec3 aOffset;
attribute vec3 aColorA;
attribute vec3 aColorB;
attribute float aT;
attribute float aSpeed;
attribute float aSize;
attribute float aAlpha;

uniform float uTime;
uniform float uPixelRatio;
uniform float uDustOpacity;

varying vec3 vColor;
varying float vAlpha;

void main() {
  float t = fract(aT + uTime * aSpeed);
  float u = 1.0 - t;
  vec3 spine = u * u * aP0 + 2.0 * u * t * aCtrl + t * t * aP1;

  // Gentle breathing swirl around the bridge spine
  float swirl = uTime * 0.25 + aT * 18.85;
  vec3 off = aOffset;
  off.x += sin(swirl) * 0.32;
  off.y += cos(swirl * 0.85) * 0.24;
  vec3 pos = spine + off;

  vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
  float dist = max(-mvPosition.z, 1.0);

  // Stay deliberately tinier and softer than clickable Noa stars
  float px = clamp(aSize * uPixelRatio * (115.0 / dist), 1.0, 3.0 * uPixelRatio);
  gl_PointSize = px;
  gl_Position = projectionMatrix * mvPosition;

  float ends = smoothstep(0.0, 0.14, t) * smoothstep(1.0, 0.86, t);
  float nearFade = smoothstep(3.5, 14.0, dist);
  float twinkle = 0.78 + 0.22 * sin(uTime * 1.1 + aT * 43.0);

  vColor = mix(aColorA, aColorB, t) * 0.68;
  vAlpha = aAlpha * ends * nearFade * twinkle * uDustOpacity;
}
`;

export const BRIDGE_DUST_FRAGMENT_SHADER = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;

void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  float soft = exp(-r * r * 5.2) * smoothstep(1.0, 0.2, r);
  float a = soft * vAlpha;
  if (a < 0.003) discard;
  gl_FragColor = vec4(vColor, a);
}
`;

// Rim-lit dark silicate asteroid & debris shards tumbling along semantic bridges & outer belt
export const ASTEROID_VERTEX_SHADER = /* glsl */ `
attribute vec3 aAstPos;
attribute vec3 aAstScale;
attribute vec4 aAstRot;
attribute vec3 aAstTint;
attribute float aAstAlpha;

uniform float uTime;
uniform float uAsteroidOpacity;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vTint;
varying float vEffAlpha;

vec3 rotateAxisAngle(vec3 v, vec3 axis, float ang) {
  float c = cos(ang);
  float s = sin(ang);
  return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void main() {
  float camDist = length(cameraPosition - aAstPos);
  float distFade = smoothstep(260.0, 105.0, camDist) * smoothstep(5.5, 16.0, camDist);
  float effAlpha = aAstAlpha * distFade * uAsteroidOpacity;
  if (effAlpha < 0.01) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 axis = normalize(aAstRot.xyz);
  float ang = aAstRot.w * 6.28318 + uTime * (0.09 + fract(aAstRot.w * 7.13) * 0.22);

  vec3 scaled = position * aAstScale;
  vec3 rotated = rotateAxisAngle(scaled, axis, ang);
  vec3 rotNorm = normalize(rotateAxisAngle(normal / max(aAstScale, vec3(0.05)), axis, ang));

  // Slow weightless drift
  float bob = uTime * 0.18 + aAstRot.w * 25.13;
  vec3 drift = vec3(sin(bob) * 0.28, cos(bob * 0.73) * 0.2, sin(bob * 0.55 + 1.4) * 0.28);
  vec3 worldPos = aAstPos + drift + rotated;

  vWorldPos = worldPos;
  vWorldNormal = rotNorm;
  vTint = aAstTint;
  vEffAlpha = effAlpha;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(worldPos, 1.0);
}
`;

export const ASTEROID_FRAGMENT_SHADER = /* glsl */ `
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vTint;
varying float vEffAlpha;

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);

  // Restrained warm key light from the (0, 0, 0) Origin Star — keep rock body dark volcanic slate
  vec3 keyDir = normalize(-vWorldPos + vec3(0.001));
  float ndl = max(dot(N, keyDir), 0.0);
  float hemi = 0.5 + 0.5 * N.y;

  // Sharp backlit Fresnel rim catching the bridge's constellation starlight
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.1);

  vec3 rockBase = vec3(0.008, 0.010, 0.016);
  vec3 keyLight = vec3(0.14, 0.105, 0.085) * ndl;
  vec3 ambientFill = vTint * (0.022 + 0.024 * hemi);
  vec3 rimGlow = mix(vTint, vec3(0.95, 0.88, 0.80), 0.2) * rim * 0.44;

  vec3 col = rockBase + keyLight + ambientFill + rimGlow;
  gl_FragColor = vec4(col, clamp(vEffAlpha, 0.0, 1.0));
}
`;

// Dark molecular absorption dust clouds (vertex-culled + baked atlas lookup)
export const DARK_CLOUD_VERTEX_SHADER = /* glsl */ `
attribute vec3 aCloudPos;
attribute vec3 aCloudRim;
attribute float aCloudSize;
attribute float aCloudAlpha;
attribute float aCloudSeed;

uniform float uTime;
uniform float uDarkOpacity;
uniform float uNebulaScale;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec3 vRim;
varying float vEffAlpha;
varying float vMorph;

void main() {
  vec4 mvCenter = modelViewMatrix * vec4(aCloudPos, 1.0);
  float viewZ = -mvCenter.z;
  float nearFade = smoothstep(10.0, 32.0, viewZ);
  float effAlpha = aCloudAlpha * nearFade * uDarkOpacity;

  // Vertex-stage cull: behind camera, inside dark rift, or slider at 0 -> 0 fragments
  if (viewZ <= 10.0 || effAlpha < 0.004) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float tileIdx = min(floor(aCloudSeed * 4.0), 3.0);
  vec2 tileOrigin = vec2(mod(tileIdx, 2.0), floor(tileIdx * 0.5)) * 0.5;
  float flipX = step(0.5, fract(aCloudSeed * 17.13));
  float flipY = step(0.5, fract(aCloudSeed * 31.79));
  vec2 fUv = vec2(mix(uv.x, 1.0 - uv.x, flipX), mix(uv.y, 1.0 - uv.y, flipY));

  vLocalPos = (uv - 0.5) * 2.0;
  vAtlasUv = tileOrigin + (0.003 + fUv * 0.494);
  vRim = aCloudRim;
  vEffAlpha = effAlpha;
  vMorph = 0.5 + 0.5 * sin(uTime * 0.11 + aCloudSeed * 6.28318);

  float spin = (fract(aCloudSeed * 19.73) - 0.5) * 0.016;
  float ang = aCloudSeed * 6.28318 + uTime * spin;
  float c = cos(ang);
  float s = sin(ang);
  vec2 rot = vec2(position.x * c - position.y * s, position.x * s + position.y * c);

  float nearTaper = mix(0.72, 1.0, nearFade);
  mvCenter.xy += rot * aCloudSize * uNebulaScale * nearTaper;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const DARK_CLOUD_FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D uCloudAtlas;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec3 vRim;
varying float vEffAlpha;
varying float vMorph;

void main() {
  float r2 = dot(vLocalPos, vLocalPos);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);

  vec2 s = texture2D(uCloudAtlas, vAtlasUv).ba;
  float f = mix(s.x, s.y, vMorph);

  float radial = pow(smoothstep(1.0, 0.05, r), 1.85);
  float wisps = smoothstep(0.28, 0.80, f);
  float density = radial * wisps;

  // Subtle backlit rusty-amber / constellation-tinted scatter along thin cloud edges
  float rimBand = smoothstep(0.08, 0.30, density) * (1.0 - smoothstep(0.32, 0.65, density));
  vec3 darkCore = vec3(0.0012, 0.0018, 0.0052);
  vec3 edgeScatter = mix(vec3(0.036, 0.020, 0.026), vRim * 0.072, 0.65);
  vec3 col = mix(darkCore, edgeScatter, rimBand * 0.82);

  float alpha = clamp(density * vEffAlpha, 0.0, 0.90);
  if (alpha < 0.004) discard;
  gl_FragColor = vec4(col, alpha);
}
`;

// Sculpted dense semi-opaque colored cosmic dust banks (Carina / Pillars style) with directional self-shadowing
export const DENSE_CLOUD_VERTEX_SHADER = /* glsl */ `
attribute vec3 aCloudPos;
attribute vec3 aLightPos;
attribute vec3 aShadowCol;
attribute vec3 aLitCol;
attribute vec3 aRimCol;
attribute float aCloudSize;
attribute float aCloudAlpha;
attribute float aCloudSeed;

uniform float uTime;
uniform float uDenseOpacity;
uniform float uNebulaScale;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec4 vTileBounds;
varying vec2 vLightLocal;
varying vec2 vLightUvStep;
varying float vBacklight;
varying vec3 vShadowCol;
varying vec3 vLitCol;
varying vec3 vRimCol;
varying float vEffAlpha;
varying float vMorph;

void main() {
  vec4 mvCenter = modelViewMatrix * vec4(aCloudPos, 1.0);
  float viewZ = -mvCenter.z;
  float nearFade = smoothstep(10.0, 34.0, viewZ);
  float effAlpha = aCloudAlpha * nearFade * uDenseOpacity;

  // Vertex-stage cull when behind camera, flown inside, dimmed out, or slider at 0
  if (viewZ <= 10.0 || effAlpha < 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float tileIdx = min(floor(aCloudSeed * 4.0), 3.0);
  vec2 tileOrigin = vec2(mod(tileIdx, 2.0), floor(tileIdx * 0.5)) * 0.5;
  float flipX = step(0.5, fract(aCloudSeed * 23.17));
  float flipY = step(0.5, fract(aCloudSeed * 41.83));
  vec2 fUv = vec2(mix(uv.x, 1.0 - uv.x, flipX), mix(uv.y, 1.0 - uv.y, flipY));

  vTileBounds = vec4(tileOrigin + 0.004, tileOrigin + 0.496);
  vAtlasUv = tileOrigin + (0.004 + fUv * 0.492);
  vLocalPos = (uv - 0.5) * 2.0;

  float spin = (fract(aCloudSeed * 15.73) - 0.5) * 0.012;
  float ang = aCloudSeed * 6.28318 + uTime * spin;
  float c = cos(ang);
  float s = sin(ang);
  // Subtle organic elongation so dust banks read as sculpted cosmic tendrils rather than round puffs
  float stretch = 1.18 + fract(aCloudSeed * 37.9) * 0.42;
  vec2 shaped = vec2(position.x * stretch, position.y / sqrt(stretch));
  vec2 rot = vec2(shaped.x * c - shaped.y * s, shaped.x * s + shaped.y * c);

  // Project 3D light direction into billboard's local rotated UV frame for volumetric self-shadowing
  vec3 lightWorld = normalize(aLightPos - aCloudPos + vec3(0.0001));
  vec3 lightView = normalize(mat3(viewMatrix) * lightWorld);
  vec2 lightLocal = vec2(
    lightView.x * c + lightView.y * s,
    -lightView.x * s + lightView.y * c
  );
  float lLen = length(lightLocal);
  vec2 lightDir2D = lLen > 0.02 ? lightLocal / lLen : vec2(0.0, 1.0);

  vLightLocal = lightDir2D;
  vec2 lightUvDir = vec2(
    flipX > 0.5 ? -lightDir2D.x : lightDir2D.x,
    flipY > 0.5 ? -lightDir2D.y : lightDir2D.y
  );
  vLightUvStep = lightUvDir * 0.028;
  vBacklight = clamp(-lightView.z * 0.5 + 0.5, 0.0, 1.0);

  vShadowCol = aShadowCol;
  vLitCol = aLitCol;
  vRimCol = aRimCol;
  vEffAlpha = effAlpha;
  vMorph = 0.5 + 0.5 * sin(uTime * 0.09 + aCloudSeed * 6.28318);

  float nearTaper = mix(0.76, 1.0, nearFade);
  mvCenter.xy += rot * aCloudSize * uNebulaScale * nearTaper;
  gl_Position = projectionMatrix * mvCenter;
}
`;

export const DENSE_CLOUD_FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D uCloudAtlas;

varying vec2 vLocalPos;
varying vec2 vAtlasUv;
varying vec4 vTileBounds;
varying vec2 vLightLocal;
varying vec2 vLightUvStep;
varying float vBacklight;
varying vec3 vShadowCol;
varying vec3 vLitCol;
varying vec3 vRimCol;
varying float vEffAlpha;
varying float vMorph;

void main() {
  float r2 = dot(vLocalPos, vLocalPos);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);

  // Tap 1: dense cloud shape; Tap 2: offset toward light source for volumetric 3D ridge self-shadowing
  vec2 s0 = texture2D(uCloudAtlas, vAtlasUv).ba;
  float f = mix(s0.x, s0.y, vMorph);

  vec2 uvLight = clamp(vAtlasUv + vLightUvStep, vTileBounds.xy, vTileBounds.zw);
  vec2 s1 = texture2D(uCloudAtlas, uvLight).ba;
  float fLight = mix(s1.x, s1.y, vMorph);

  // Warp the radial envelope with FBM so cloud silhouettes shred organically (zero circular outlines)
  float rWarped = clamp(r + (0.52 - f) * 0.58, 0.0, 1.0);
  float radial = pow(smoothstep(1.0, 0.02, rWarped), 1.75) * smoothstep(1.0, 0.72, r);
  float body = smoothstep(0.20, 0.80, f);
  float density = radial * body;
  if (density < 0.025) discard;

  float thickness = smoothstep(0.10, 0.68, density);

  // Directional self-shadowing: thick cores stay velvety dark; light-facing FBM ridges pick up moody hue
  float ridgeSlope = clamp((f - fLight) * 4.5, -0.4, 1.0);
  float ridgeLight = clamp(0.32 + ridgeSlope * 0.75, 0.0, 1.0);
  float macroLight = clamp(0.38 + dot(vLocalPos, vLightLocal) * 0.52, 0.0, 1.0);
  float lit = mix(ridgeLight, macroLight, 0.40) * (0.30 + 0.70 * (1.0 - thickness * 0.68));

  // Directional ionized ridge glint strictly on light-facing internal folds (no donut border ring)
  float facing = pow(clamp(dot(vLocalPos / max(r, 0.001), vLightLocal) * 0.5 + 0.5, 0.0, 1.0), 2.0);
  float ridgeCrest = smoothstep(0.02, 0.24, f - fLight) * smoothstep(0.06, 0.35, density) * (1.0 - thickness * 0.65);
  float rim = ridgeCrest * facing * (0.55 + 0.45 * vBacklight);

  vec3 col = mix(vShadowCol, vLitCol, lit) + vRimCol * rim * 0.42;

  // Dense core smoothly obstructs 75-92% of background glow while outer plumes stay feathery and translucent
  float alpha = clamp(smoothstep(0.025, 0.74, density) * vEffAlpha, 0.0, 0.92);
  if (alpha < 0.005) discard;
  gl_FragColor = vec4(col, alpha);
}
`;
