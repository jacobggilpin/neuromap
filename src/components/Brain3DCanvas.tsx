import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { MONTAGE_2D_COORDS, sampleCoolwarmRgb01 } from '../core/config';
import { EEGRecording } from '../core/eegEngine';
import { PredictionResult } from '../core/bciDecoder';
import { ChannelStatus } from '../core/signalQuality';

export type Cortical3DMode = 'voltage' | 'sloreta' | 'pattern';

interface Brain3DCanvasProps {
  recording: EEGRecording;
  voltagesUv: Float32Array;
  prediction: PredictionResult | null;
  selectedChannels: string[];
  vmaxUv: number;
  sqiStatusMap: Record<string, ChannelStatus>;
  corticalMode: Cortical3DMode;
  showHeatmap: boolean;
  showElectrodes: boolean;
  resetSignal: number;
  isDark: boolean;
  isActive: boolean;
  onToggleChannel: (chName: string) => void;
}

interface Electrode3DInfo {
  name: string;
  chIndex: number;
  pos: THREE.Vector3;
}

/**
 * Project normalized 2D montage coordinates (x in [-1,1], y in [-1,1]) onto a realistic
 * 3D cranial scalp dome enclosing the bilateral cerebral hemispheres.
 */
function montage2DTo3D(nx: number, ny: number): THREE.Vector3 {
  const r2 = Math.min(0.98, nx * nx + ny * ny);
  const zUp = Math.sqrt(Math.max(0.02, 1.0 - r2 * 0.88));
  // Three.js coords: X = right(+), Y = superior/up(+), Z = posterior(+) so nose is -Z
  return new THREE.Vector3(nx * 0.92, zUp * 0.88 + 0.08, -ny * 1.08);
}

/**
 * Build a sculpted cerebral hemisphere mesh with realistic gyral/sulcal folding,
 * longitudinal interhemispheric flattening, frontal/occipital elongation, and central sulcus.
 */
function createHemisphereGeometry(side: -1 | 1): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.68, 38, 28);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    // Normalize direction
    const dir = v.clone().normalize();

    // Base ellipsoidal proportions: elongated anterior-posterior (Z), slightly narrower laterally (X)
    let x = dir.x * 0.44;
    let y = dir.y * 0.56;
    let z = dir.z * 0.84;

    // Flatten medial wall facing the longitudinal fissure
    const isMedial = side * dir.x < 0;
    if (isMedial) {
      x *= 0.24;
    }

    // Offset hemisphere laterally away from midline fissure
    x += side * 0.27;

    // Temporal lobe inferior-lateral bulge & anterior-inferior tapering
    if (y < 0.05 && Math.abs(z) < 0.45 && side * dir.x > 0.25) {
      x += side * 0.075 * (1 - Math.abs(z) / 0.45);
      y -= 0.04;
    }

    // Flatten orbital/inferior base gently
    if (y < -0.25) {
      y = -0.25 + (y + 0.25) * 0.45;
    }

    // Deterministic anatomical gyral & sulcal folds
    const gyri =
      0.022 * Math.sin(z * 16.5 + y * 11.0 + side * 0.7) * Math.cos(x * 15.0 - z * 7.5) +
      0.015 * Math.sin(y * 21.0 - z * 13.0) * Math.cos(x * 18.0 + y * 9.0) +
      0.011 * Math.cos(z * 26.0 + x * 19.0);

    // Subtle central sulcus groove near z ~ 0.05 on superior lateral cortex
    const centralSulcusDist = Math.abs(z - 0.04 - Math.abs(x) * 0.22);
    const centralGroove = y > 0.05 ? -0.022 * Math.exp(-Math.pow(centralSulcusDist / 0.07, 2)) : 0;

    // Sylvian fissure indentation on lateral aspect
    const sylvianDist = Math.abs(y + 0.05 - z * 0.25);
    const sylvianGroove =
      !isMedial && z < 0.25 && z > -0.45 ? -0.025 * Math.exp(-Math.pow(sylvianDist / 0.075, 2)) : 0;

    const radialBoost = 1.0 + gyri + centralGroove + sylvianGroove;
    x *= radialBoost;
    y = y * radialBoost + 0.22;
    z *= radialBoost;

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();

  // Initialize neutral vertex colors
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    colors[i * 3] = 0.62;
    colors[i * 3 + 1] = 0.65;
    colors[i * 3 + 2] = 0.7;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

/**
 * Precompute per-vertex normalized 3D IDW weights from valid scalp electrodes
 * so per-frame vertex coloring runs in microseconds with zero allocations.
 */
function buildVertexWeights(
  geo: THREE.BufferGeometry,
  electrodes: Electrode3DInfo[],
  sharpness = 2.1
): Float32Array {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const nVerts = pos.count;
  const nElec = electrodes.length;
  const weights = new Float32Array(nVerts * Math.max(1, nElec));
  const v = new THREE.Vector3();

  for (let i = 0; i < nVerts; i++) {
    v.fromBufferAttribute(pos, i);
    let wSum = 0;
    const rowOff = i * nElec;
    for (let e = 0; e < nElec; e++) {
      const d2 = v.distanceToSquared(electrodes[e].pos);
      const w = 1.0 / Math.pow(d2 + 0.065, sharpness);
      weights[rowOff + e] = w;
      wSum += w;
    }
    const inv = 1.0 / Math.max(1e-9, wSum);
    for (let e = 0; e < nElec; e++) {
      weights[rowOff + e] *= inv;
    }
  }
  return weights;
}

export const Brain3DCanvas: React.FC<Brain3DCanvasProps> = ({
  recording,
  voltagesUv,
  prediction,
  selectedChannels,
  vmaxUv,
  sqiStatusMap,
  corticalMode,
  showHeatmap,
  showElectrodes,
  resetSignal,
  isDark,
  isActive,
  onToggleChannel,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  // Store latest mutable props in refs so the WebGL scene never tears down on frame ticks
  const propsRef = useRef({
    voltagesUv,
    prediction,
    selectedChannels,
    vmaxUv,
    sqiStatusMap,
    corticalMode,
    showHeatmap,
    showElectrodes,
    isDark,
    isActive,
    onToggleChannel,
    channelColors: recording.channelColors,
  });

  propsRef.current = {
    voltagesUv,
    prediction,
    selectedChannels,
    vmaxUv,
    sqiStatusMap,
    corticalMode,
    showHeatmap,
    showElectrodes,
    isDark,
    isActive,
    onToggleChannel,
    channelColors: recording.channelColors,
  };

  const resetFnRef = useRef<(() => void) | null>(null);
  const needsUpdateRef = useRef(true);

  useEffect(() => {
    needsUpdateRef.current = true;
  }, [
    voltagesUv,
    prediction,
    selectedChannels,
    vmaxUv,
    sqiStatusMap,
    corticalMode,
    showHeatmap,
    showElectrodes,
    isDark,
  ]);

  useEffect(() => {
    if (resetSignal > 0 && resetFnRef.current) {
      resetFnRef.current();
    }
  }, [resetSignal]);

  // Build & manage Three.js scene lifecycle keyed on channel montage identity
  const montageKey = recording.channelNames.join(',');

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Detect software WebGL renderer (SwiftShader/llvmpipe) to optimize quality & frame pacing
    let isSoftwareGl = false;
    try {
      const probeCanvas = document.createElement('canvas');
      const probeGl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
      if (probeGl) {
        const dbg = probeGl.getExtension('WEBGL_debug_renderer_info');
        const rendererStr = dbg ? String(probeGl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : '';
        isSoftwareGl = /swiftshader|llvmpipe|software|mesa|virtualbox/i.test(rendererStr);
      }
    } catch {
      isSoftwareGl = false;
    }

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(propsRef.current.isDark ? '#131314' : '#F4F6F9');

    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 30);
    camera.position.set(1.85, 2.05, 1.95);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.65;
    controls.maxDistance = 5.4;
    controls.target.set(0, 0.12, 0);

    resetFnRef.current = () => {
      camera.position.set(0.0, 3.15, 0.28);
      controls.target.set(0, 0.12, 0);
      controls.update();
      needsUpdateRef.current = true;
    };

    // Studio IBL environment + balanced anatomical lighting
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.55;

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.65);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.15);
    keyLight.position.set(3.2, 4.5, 2.8);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x8ab4f8, 0.65);
    rimLight.position.set(-3.0, 2.0, -3.5);
    scene.add(rimLight);

    // Composite Brain Assembly
    const brainGroup = new THREE.Group();
    scene.add(brainGroup);

    const leftGeo = createHemisphereGeometry(-1);
    const rightGeo = createHemisphereGeometry(1);

    const cortexMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.46,
      metalness: 0.06,
      envMapIntensity: 0.65,
    });

    const leftMesh = new THREE.Mesh(leftGeo, cortexMat);
    const rightMesh = new THREE.Mesh(rightGeo, cortexMat);
    brainGroup.add(leftMesh, rightMesh);

    // Cerebellum (bilateral posterior-inferior lobes) + subtle brainstem stalk
    const subMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.68,
      metalness: 0.04,
      transparent: true,
      opacity: 0.78,
    });
    const cerebGeo = new THREE.SphereGeometry(0.24, 20, 16);
    const cerebL = new THREE.Mesh(cerebGeo, subMat);
    cerebL.scale.set(1.1, 0.72, 0.85);
    cerebL.position.set(-0.22, -0.24, 0.46);
    const cerebR = new THREE.Mesh(cerebGeo, subMat);
    cerebR.scale.set(1.1, 0.72, 0.85);
    cerebR.position.set(0.22, -0.24, 0.46);

    const stemGeo = new THREE.CylinderGeometry(0.11, 0.085, 0.42, 16);
    const stemMesh = new THREE.Mesh(stemGeo, subMat);
    stemMesh.position.set(0, -0.36, 0.18);
    stemMesh.rotation.x = 0.25;
    brainGroup.add(cerebL, cerebR, stemMesh);

    // Subtle translucent scalp orientation ring + anterior pointer (Nose = -Z)
    const ringGeo = new THREE.RingGeometry(0.97, 0.995, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x8ab4f8,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
    });
    const baseRing = new THREE.Mesh(ringGeo, ringMat);
    baseRing.rotation.x = -Math.PI / 2;
    baseRing.position.y = -0.1;
    brainGroup.add(baseRing);

    const noseGeo = new THREE.ConeGeometry(0.08, 0.18, 3);
    const noseMat = new THREE.MeshStandardMaterial({
      color: 0x8ab4f8,
      roughness: 0.4,
      transparent: true,
      opacity: 0.5,
    });
    const noseMesh = new THREE.Mesh(noseGeo, noseMat);
    noseMesh.rotation.x = -Math.PI / 2;
    noseMesh.position.set(0, -0.08, -1.07);
    brainGroup.add(noseMesh);

    // Valid 3D Electrodes + Precomputed Cortical Vertex IDW Weights
    const electrodes: Electrode3DInfo[] = [];
    recording.channelNames.forEach((ch, idx) => {
      const m2 = MONTAGE_2D_COORDS[ch];
      if (m2) {
        electrodes.push({
          name: ch,
          chIndex: idx,
          pos: montage2DTo3D(m2[0], m2[1]),
        });
      }
    });

    const leftWeights = buildVertexWeights(leftGeo, electrodes, 2.0);
    const rightWeights = buildVertexWeights(rightGeo, electrodes, 2.0);

    // InstancedMesh for all 64 electrodes
    const elecGeo = new THREE.SphereGeometry(0.033, 14, 10);
    const elecMat = new THREE.MeshStandardMaterial({
      roughness: 0.25,
      metalness: 0.2,
    });
    const elecInstanced = new THREE.InstancedMesh(elecGeo, elecMat, Math.max(1, electrodes.length));
    const dummy = new THREE.Object3D();
    const tmpColor = new THREE.Color();

    electrodes.forEach((e, i) => {
      dummy.position.copy(e.pos);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      elecInstanced.setMatrixAt(i, dummy.matrix);
      elecInstanced.setColorAt(i, tmpColor.set('#94a3b8'));
    });
    elecInstanced.instanceMatrix.needsUpdate = true;
    if (elecInstanced.instanceColor) elecInstanced.instanceColor.needsUpdate = true;
    brainGroup.add(elecInstanced);

    // Contralateral C3 & C4 Motor Imagery ERD Halo Spheres
    const erdGeo = new THREE.SphereGeometry(0.14, 18, 14);
    const c3HaloMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b, // Right Fist -> Left cortex C3
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    const c4HaloMat = new THREE.MeshBasicMaterial({
      color: 0x10b981, // Left Fist -> Right cortex C4
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    const c3Halo = new THREE.Mesh(erdGeo, c3HaloMat);
    const c4Halo = new THREE.Mesh(erdGeo, c4HaloMat);
    c3Halo.position.copy(montage2DTo3D(-0.45, 0.0).multiplyScalar(0.84));
    c4Halo.position.copy(montage2DTo3D(0.45, 0.0).multiplyScalar(0.84));
    brainGroup.add(c3Halo, c4Halo);

    // Raycaster for clicking 3D electrodes
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dist > 6 || !propsRef.current.showElectrodes || electrodes.length === 0) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(elecInstanced, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const hitElec = electrodes[hits[0].instanceId];
        if (hitElec) {
          propsRef.current.onToggleChannel(hitElec.name);
        }
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    // ResizeObserver for crisp responsive viewport
    const resize = () => {
      const w = Math.max(160, container.clientWidth);
      const h = Math.max(160, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      needsUpdateRef.current = true;
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    // Reusable scalar buffer for per-frame vertex coloring
    const elecScalars = new Float32Array(Math.max(1, electrodes.length));

    const updateCorticalColors = (geo: THREE.BufferGeometry, weights: Float32Array) => {
      const colorAttr = geo.attributes.color as THREE.BufferAttribute;
      const arr = colorAttr.array as Float32Array;
      const nVerts = colorAttr.count;
      const nElec = electrodes.length;
      const { showHeatmap: heat, corticalMode: mode, isDark: dark } = propsRef.current;

      if (!heat || nElec === 0) {
        const baseR = dark ? 0.54 : 0.62;
        const baseG = dark ? 0.58 : 0.66;
        const baseB = dark ? 0.65 : 0.72;
        for (let i = 0; i < nVerts; i++) {
          arr[i * 3] = baseR;
          arr[i * 3 + 1] = baseG;
          arr[i * 3 + 2] = baseB;
        }
        colorAttr.needsUpdate = true;
        return;
      }

      for (let i = 0; i < nVerts; i++) {
        const rowOff = i * nElec;
        let val = 0;
        for (let e = 0; e < nElec; e++) {
          val += weights[rowOff + e] * elecScalars[e];
        }
        let norm: number;
        if (mode === 'sloreta') {
          // Focal squared cortical current-density magnitude mapped from neutral -> hot coral/crimson
          const mag = Math.min(1.0, val * val * 1.85);
          norm = 0.5 + mag * 0.5;
        } else {
          norm = Math.max(0, Math.min(1, (val + 1) * 0.5));
        }
        const [r, g, b] = sampleCoolwarmRgb01(norm);
        arr[i * 3] = r;
        arr[i * 3 + 1] = g;
        arr[i * 3 + 2] = b;
      }
      colorAttr.needsUpdate = true;
    };

    let rafId = 0;
    let disposed = false;
    let lastDrawTime = 0;

    const renderFrame = (now: number) => {
      if (disposed) return;
      rafId = requestAnimationFrame(renderFrame);

      if (!propsRef.current.isActive) return;
      // Pace software WebGL cleanly to ~24 fps so main thread stays silky
      if (isSoftwareGl && now - lastDrawTime < 42) return;
      lastDrawTime = now;

      const {
        voltagesUv: vUv,
        prediction: pred,
        selectedChannels: sel,
        vmaxUv: vmax,
        sqiStatusMap: sqiMap,
        corticalMode: mode,
        showElectrodes: showEl,
        isDark: dark,
        channelColors: chColors,
      } = propsRef.current;

      // Sync theme background smoothly
      const targetBg = dark ? 0x131314 : 0xf4f6f9;
      if ((scene.background as THREE.Color).getHex() !== targetBg) {
        (scene.background as THREE.Color).setHex(targetBg);
      }

      // Compute normalized scalar per electrode for active cortical mode
      const safeVmax = Math.max(5, vmax);
      if (mode === 'pattern' && pred && pred.haufePattern.length > 0) {
        for (let e = 0; e < electrodes.length; e++) {
          const ci = electrodes[e].chIndex;
          elecScalars[e] = ci < pred.haufePattern.length ? pred.haufePattern[ci] : 0;
        }
      } else {
        for (let e = 0; e < electrodes.length; e++) {
          const ci = electrodes[e].chIndex;
          const raw = ci < vUv.length ? vUv[ci] : 0;
          elecScalars[e] = Math.max(-1.2, Math.min(1.2, raw / safeVmax));
        }
      }

      updateCorticalColors(leftGeo, leftWeights);
      updateCorticalColors(rightGeo, rightWeights);

      // Update InstancedMesh electrodes visibility, scale, and colors
      elecInstanced.visible = showEl;
      if (showEl) {
        const selSet = new Set(sel);
        for (let e = 0; e < electrodes.length; e++) {
          const info = electrodes[e];
          const isSel = selSet.has(info.name);
          const status = sqiMap[info.name] ?? 'GOOD';

          dummy.position.copy(info.pos);
          dummy.scale.setScalar(isSel ? 1.48 : status === 'BAD' ? 1.25 : 0.88);
          dummy.updateMatrix();
          elecInstanced.setMatrixAt(e, dummy.matrix);

          if (status === 'BAD') {
            tmpColor.set('#EA4335');
          } else if (status === 'WARN') {
            tmpColor.set('#FBBC04');
          } else if (isSel) {
            tmpColor.set(chColors[info.name] || '#8AB4F8');
          } else {
            tmpColor.set(dark ? '#CBD5E1' : '#475569');
          }
          elecInstanced.setColorAt(e, tmpColor);
        }
        elecInstanced.instanceMatrix.needsUpdate = true;
        if (elecInstanced.instanceColor) elecInstanced.instanceColor.needsUpdate = true;
      }

      // Contralateral C3/C4 Motor Imagery ERD glow
      const leftConf = pred && pred.motorLabel === 'Left Fist' ? pred.confidence : 0;
      const rightConf = pred && pred.motorLabel === 'Right Fist' ? pred.confidence : 0;
      const pulse = 0.88 + 0.12 * Math.sin(now * 0.006);
      c4HaloMat.opacity = leftConf > 0.45 ? Math.min(0.42, (leftConf - 0.35) * 0.65) * pulse : 0;
      c3HaloMat.opacity = rightConf > 0.45 ? Math.min(0.42, (rightConf - 0.35) * 0.65) * pulse : 0;
      c4Halo.scale.setScalar(1.0 + leftConf * 0.35);
      c3Halo.scale.setScalar(1.0 + rightConf * 0.35);

      controls.update();
      renderer.render(scene, camera);
      if (isSoftwareGl) {
        const gl = renderer.getContext();
        gl.finish();
      }
      needsUpdateRef.current = false;
    };

    rafId = requestAnimationFrame(renderFrame);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      leftGeo.dispose();
      rightGeo.dispose();
      cortexMat.dispose();
      cerebGeo.dispose();
      stemGeo.dispose();
      subMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      noseGeo.dispose();
      noseMat.dispose();
      elecGeo.dispose();
      elecMat.dispose();
      erdGeo.dispose();
      c3HaloMat.dispose();
      c4HaloMat.dispose();
      envRT.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [montageKey]);

  return (
    <div ref={mountRef} className="relative h-full w-full select-none overflow-hidden">
      <div className="pointer-events-none absolute bottom-2.5 left-3 flex items-center gap-3 text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
        <span>Drag to orbit · Scroll to zoom · Click electrode to toggle trace</span>
      </div>
    </div>
  );
};
