/**
 * Fast-SDF-AO + Real-Time Diffuse Multi-Bounce GI for Three.js WebGL2
 * Directly powered by `wrong-nebula/Fast-SDF-AO` (https://wrong-nebula.github.io/Fast-SDF-AO/):
 *   - Loads baked IEEE-754 float16 3D Signed Distance Field (`village_gen4.f16`) into a THREE.Data3DTexture
 *   - 4-tap Fast-SDF-AO (`sdfAOFourTap`) + Jimenez 2016 Multi-Bounce Colored AO (`multiBounceAO`)
 *   - 5-cone Hemisphere SDF Diffuse Global Illumination + Bent Normals (sky & warm sunlit clay bounce
 *     pouring naturally through open doorways & deep windows into walk-in interiors!)
 *   - Lagarde/Jimenez GTSO Specular Occlusion (`specularOcclusion`)
 *   - Zero extra render passes, 60fps real-time uniform toggling & dynamic sun angle!
 */
import * as THREE from 'three';

export interface SdfGiMeta {
  file: string;
  format: 'f16' | 'f32';
  dims: [number, number, number];
  min: [number, number, number];
  span: [number, number, number];
  clip: number;
  voxelSizeM: [number, number, number];
}

export interface FastSdfGiController {
  texture: THREE.Data3DTexture;
  meta: SdfGiMeta;
  uniforms: {
    uSdfField: { value: THREE.Data3DTexture };
    uSdfMin: { value: THREE.Vector3 };
    uSdfInvSpan: { value: THREE.Vector3 };
    uSdfRadius: { value: number };
    uSdfEnabled: { value: number };
    uSdfGiStrength: { value: number };
    uSdfSunDir: { value: THREE.Vector3 };
    uSdfSkyColor: { value: THREE.Color };
    uSdfBounceColor: { value: THREE.Color };
  };
  patchMaterial: (mat: THREE.MeshStandardMaterial) => void;
  setEnabled: (on: boolean) => void;
  setSunDir: (dir: THREE.Vector3) => void;
  setDarkStudio: (dark: boolean) => void;
}

export async function loadFastSdfGi(metaUrl: string): Promise<FastSdfGiController> {
  const meta: SdfGiMeta = await fetch(metaUrl).then((r) => {
    if (!r.ok) throw new Error(`Failed to fetch SDF meta ${metaUrl} (${r.status})`);
    return r.json();
  });

  const rawBuf = await fetch(meta.file).then((r) => {
    if (!r.ok) throw new Error(`Failed to fetch SDF volume ${meta.file} (${r.status})`);
    return r.arrayBuffer();
  });

  const [nx, ny, nz] = meta.dims;
  const data = meta.format === 'f16' ? new Uint16Array(rawBuf) : new Float32Array(rawBuf);
  if (data.length !== nx * ny * nz) {
    throw new Error(`SDF voxel mismatch: got ${data.length}, expected ${nx * ny * nz}`);
  }

  const texture = new THREE.Data3DTexture(data, nx, ny, nz);
  texture.format = THREE.RedFormat;
  texture.type = meta.format === 'f16' ? THREE.HalfFloatType : THREE.FloatType;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;

  const uniforms = {
    uSdfField: { value: texture },
    uSdfMin: { value: new THREE.Vector3(...meta.min) },
    uSdfInvSpan: { value: new THREE.Vector3(1 / meta.span[0], 1 / meta.span[1], 1 / meta.span[2]) },
    uSdfRadius: { value: 1.75 },
    uSdfEnabled: { value: 1.0 },
    uSdfGiStrength: { value: 0.85 },
    uSdfSunDir: { value: new THREE.Vector3(22, 34, 18).normalize() },
    uSdfSkyColor: { value: new THREE.Color('#c8daf0') },
    uSdfBounceColor: { value: new THREE.Color('#ebd8bc') },
  };

  function patchMaterial(mat: THREE.MeshStandardMaterial) {
    const prevKey = mat.customProgramCacheKey?.bind(mat);
    mat.customProgramCacheKey = () => `${prevKey ? prevKey() : mat.uuid}-fast-sdf-gi-v1`;
    const prevCompile = mat.onBeforeCompile;
    mat.onBeforeCompile = (shader, renderer) => {
      if (prevCompile) prevCompile.call(mat, shader, renderer);
      Object.assign(shader.uniforms, uniforms);

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
varying vec3 vSdfWorldPos;
varying vec3 vSdfWorldNormal;`,
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
vec4 _sdfWp = vec4(transformed, 1.0);
vec3 _sdfWn = objectNormal;
#ifdef USE_INSTANCING
  _sdfWp = instanceMatrix * _sdfWp;
  _sdfWn = mat3(instanceMatrix) * _sdfWn;
#endif
_sdfWp = modelMatrix * _sdfWp;
vSdfWorldPos = _sdfWp.xyz;
vSdfWorldNormal = normalize(mat3(modelMatrix) * _sdfWn);`,
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
precision highp sampler3D;
uniform sampler3D uSdfField;
uniform vec3 uSdfMin;
uniform vec3 uSdfInvSpan;
uniform float uSdfRadius;
uniform float uSdfEnabled;
uniform float uSdfGiStrength;
uniform vec3 uSdfSunDir;
uniform vec3 uSdfSkyColor;
uniform vec3 uSdfBounceColor;
varying vec3 vSdfWorldPos;
varying vec3 vSdfWorldNormal;

float sdfSampleStatic(vec3 pos) {
  vec3 uv = (pos - uSdfMin) * uSdfInvSpan;
  if (any(lessThan(uv, vec3(0.0))) || any(greaterThan(uv, vec3(1.0)))) return 2.5;
  return texture(uSdfField, uv).r;
}

// Fast-SDF-AO 4-tap contact occlusion along normal (offset > 1 voxel to eliminate wall self-occlusion)
float sdfAOFourTap(vec3 pos, vec3 normal) {
  vec4 r = vec4(0.18, 0.44, 0.72, 1.0) * uSdfRadius;
  vec4 d = vec4(
    max(0.0, sdfSampleStatic(pos + normal * r.x)),
    max(0.0, sdfSampleStatic(pos + normal * r.y)),
    max(0.0, sdfSampleStatic(pos + normal * r.z)),
    max(0.0, sdfSampleStatic(pos + normal * r.w))
  );
  vec4 w = vec4(1.0, 0.82, 0.64, 0.46);
  vec4 occ = clamp((r - d - 0.08) / r, 0.0, 1.0);
  return clamp(1.0 - 0.86 * dot(w, occ) / 2.92, 0.0, 1.0);
}

// Jimenez 2016 Multi-Bounce Colored AO
vec3 multiBounceAO(float ao, vec3 albedo) {
  vec3 a = 2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c = 2.7552 * albedo + 0.6903;
  return max(vec3(ao), ((ao * a + b) * ao + c) * ao);
}

// Jimenez/Lagarde GTSO Specular Occlusion
float specularOcclusion(float NoV, float ao, float roughness) {
  return clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// 5-Cone SDF Hemisphere Diffuse GI + Bent Normal (sky & warm sunlit clay bounce)
void sdfConeGI(vec3 pos, vec3 N, vec3 sunDir, out vec3 bentN, out float skyVis, out float sunBounce) {
  vec3 upRef = abs(N.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(upRef, N));
  vec3 B = cross(N, T);

  vec3 dirs[5];
  dirs[0] = N;
  dirs[1] = normalize(N * 0.62 + T * 0.78);
  dirs[2] = normalize(N * 0.62 - T * 0.78);
  dirs[3] = normalize(N * 0.62 + B * 0.78);
  dirs[4] = normalize(N * 0.62 - B * 0.78);

  vec3 accumDir = vec3(0.0);
  float accumSky = 0.0;
  float accumBounce = 0.0;
  float wTot = 0.0;

  for (int i = 0; i < 5; i++) {
    vec3 dir = dirs[i];
    float cw = (i == 0) ? 1.4 : 1.0;
    float vis = 1.0;
    // 4-step SDF cone march (0.45m -> 3.6m reach catches eaves, rooms, doorways & opposite walls!)
    float t1 = 0.55, t2 = 1.25, t3 = 2.25, t4 = 3.55;
    float d1 = max(0.0, sdfSampleStatic(pos + dir * t1));
    float d2 = max(0.0, sdfSampleStatic(pos + dir * t2));
    float d3 = max(0.0, sdfSampleStatic(pos + dir * t3));
    float d4 = max(0.0, sdfSampleStatic(pos + dir * t4));
    vis *= clamp(d1 / (t1 * 0.52), 0.0, 1.0);
    vis *= clamp(d2 / (t2 * 0.48), 0.0, 1.0);
    vis *= clamp(d3 / (t3 * 0.44), 0.0, 1.0);
    vis *= clamp(d4 / (t4 * 0.40), 0.0, 1.0);
    vis = pow(clamp(vis, 0.0, 1.0), 0.78);

    accumDir += dir * (vis * cw);
    float skyBias = smoothstep(-0.25, 0.75, dir.y);
    accumSky += vis * skyBias * cw;
    // Occluded hits facing away from sun receive warm indirect bounce from nearby sunlit walls/plaza
    float nearWall = 1.0 - vis;
    float bounceDir = 0.45 + 0.55 * clamp(dot(-dir, sunDir), 0.0, 1.0);
    accumBounce += nearWall * bounceDir * cw;
    wTot += cw;
  }

  bentN = length(accumDir) > 1e-4 ? normalize(accumDir) : N;
  skyVis = clamp(accumSky / wTot, 0.0, 1.0);
  sunBounce = clamp(accumBounce / wTot, 0.0, 1.0);
}`,
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
if (uSdfEnabled > 0.5) {
  vec3 sdfN = normalize(vSdfWorldNormal);
  if (!gl_FrontFacing) sdfN = -sdfN;
  float sdfAo = sdfAOFourTap(vSdfWorldPos, sdfN);
  vec3 mbAo = multiBounceAO(sdfAo, diffuseColor.rgb);

  vec3 bentN;
  float skyVis, sunBounce;
  sdfConeGI(vSdfWorldPos + sdfN * 0.22, sdfN, uSdfSunDir, bentN, skyVis, sunBounce);

  // Modulate ambient/indirect diffuse with multi-bounce SDF AO + directional bent-normal sky & warm sun bounce GI!
  float bentSky = 0.5 + 0.5 * bentN.y;
  vec3 skyGi = uSdfSkyColor * (0.28 + 0.72 * skyVis) * (0.45 + 0.55 * bentSky);
  vec3 bounceGi = uSdfBounceColor * sunBounce * (0.24 + 0.36 * max(0.0, uSdfSunDir.y));
  vec3 giIrrad = (skyGi * 0.42 + bounceGi * 0.58) * uSdfGiStrength;

  reflectedLight.indirectDiffuse *= mix(vec3(1.0), mbAo * 0.92, 0.85);
  reflectedLight.indirectDiffuse += diffuseColor.rgb * giIrrad * mbAo;

  float NoV = clamp(dot(geometryNormal, geometryViewDir), 0.0, 1.0);
  float specOcc = specularOcclusion(NoV, sdfAo, roughnessFactor);
  reflectedLight.indirectSpecular *= mix(1.0, specOcc, 0.85);
}`,
        );
    };
    mat.needsUpdate = true;
  }

  return {
    texture,
    meta,
    uniforms,
    patchMaterial,
    setEnabled(on: boolean) {
      uniforms.uSdfEnabled.value = on ? 1.0 : 0.0;
    },
    setSunDir(dir: THREE.Vector3) {
      uniforms.uSdfSunDir.value.copy(dir).normalize();
    },
    setDarkStudio(dark: boolean) {
      uniforms.uSdfSkyColor.value.set(dark ? '#5a7396' : '#c8daf0');
      uniforms.uSdfBounceColor.value.set(dark ? '#b99b76' : '#ebd8bc');
    },
  };
}
