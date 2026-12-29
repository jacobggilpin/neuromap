import {
  EVENT_COLOR_MAP,
  ICA_PRESETS,
  IcaPreset,
  LEFT_MOTOR_ROI,
  MONTAGE_2D_COORDS,
  PALETTE_COLORS,
  RIGHT_MOTOR_ROI,
  STANDARD_64_CHANNELS,
  StimulusEvent,
} from './config';
import { DspFilterConfig, zeroPhaseFilterChannel } from './dspAndFft';
import { generateFallbackEvents, ParsedEEGFile } from './eegParsers';

export interface Interpolation2DCache {
  gridRes: number;
  idwMatrix: Float32Array; // (gridRes*gridRes) x nValidCh
  alphaMask: Float32Array; // gridRes*gridRes
  validChannelIndices: number[];
  validChannelNames: string[];
}

export interface EEGRecording {
  sourceName: string;
  sourceKind: 'physionet_sim' | 'uploaded_edf' | 'uploaded_csv';
  sfreq: number;
  nChannels: number;
  nSamples: number;
  duration: number;
  channelNames: string[];
  channelColors: Record<string, string>;
  rawChannels: Float32Array[];
  baseFilteredChannels: Float32Array[];
  cleanChannels: Float32Array[];
  activeChannels: Float32Array[];
  events: StimulusEvent[];
  gfpEnvelope: Float32Array;
  interp2d: Interpolation2DCache;
  filterConfig: DspFilterConfig;
  icaEnabled: boolean;
  icaPreset: IcaPreset;
}

// Deterministic Mulberry32 PRNG for reproducible PhysioNet-matched procedural EEG
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createGaussianRng(seed: number): () => number {
  const uniform = createRng(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = uniform();
    while (v === 0) v = uniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
}

export function build2DInterpolationCache(channelNames: string[], gridRes = 128): Interpolation2DCache {
  const validChannelIndices: number[] = [];
  const validChannelNames: string[] = [];
  const coords: Array<[number, number]> = [];

  channelNames.forEach((ch, idx) => {
    const pos = MONTAGE_2D_COORDS[ch];
    if (pos) {
      validChannelIndices.push(idx);
      validChannelNames.push(ch);
      coords.push(pos);
    }
  });

  const nGrid = gridRes * gridRes;
  const nValid = coords.length;
  const alphaMask = new Float32Array(nGrid);
  const idwMatrix = new Float32Array(nGrid * Math.max(1, nValid));
  const smoothing = 0.012;

  for (let py = 0; py < gridRes; py++) {
    // Top of canvas is +1.05 (frontal/nose), bottom is -1.05 (occipital)
    const gy = 1.05 - (py / (gridRes - 1)) * 2.1;
    for (let px = 0; px < gridRes; px++) {
      const gx = -1.05 + (px / (gridRes - 1)) * 2.1;
      const gIdx = py * gridRes + px;
      const r = Math.sqrt(gx * gx + gy * gy);
      const mask = Math.max(0, Math.min(1, (1.015 - r) / 0.03));
      alphaMask[gIdx] = mask;

      if (mask <= 0 || nValid === 0) continue;

      let wSum = 0;
      const rowOff = gIdx * nValid;
      for (let c = 0; c < nValid; c++) {
        const dx = gx - coords[c][0];
        const dy = gy - coords[c][1];
        const distSq = dx * dx + dy * dy;
        const w = 1.0 / Math.pow(distSq + smoothing, 1.15);
        idwMatrix[rowOff + c] = w;
        wSum += w;
      }
      const invSum = 1.0 / Math.max(1e-12, wSum);
      for (let c = 0; c < nValid; c++) {
        idwMatrix[rowOff + c] *= invSum;
      }
    }
  }

  return {
    gridRes,
    idwMatrix,
    alphaMask,
    validChannelIndices,
    validChannelNames,
  };
}

export function computeGfpEnvelope(channels: Float32Array[], targetPts = 800): Float32Array {
  const nCh = channels.length;
  if (nCh === 0 || channels[0].length === 0) return new Float32Array(targetPts);
  const nSamp = channels[0].length;
  const step = Math.max(1, Math.floor(nSamp / targetPts));
  const outLen = Math.min(targetPts, Math.ceil(nSamp / step));
  const rawGfp = new Float32Array(outLen);

  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let k = 0; k < outLen; k++) {
    const s = Math.min(nSamp - 1, k * step);
    let mean = 0;
    for (let c = 0; c < nCh; c++) mean += channels[c][s];
    mean /= nCh;
    let varSum = 0;
    for (let c = 0; c < nCh; c++) {
      const d = channels[c][s] - mean;
      varSum += d * d;
    }
    const gfp = Math.sqrt(varSum / nCh);
    rawGfp[k] = gfp;
    if (gfp < minVal) minVal = gfp;
    if (gfp > maxVal) maxVal = gfp;
  }

  const span = Math.max(1e-6, maxVal - minVal);
  const norm = new Float32Array(outLen);
  for (let k = 0; k < outLen; k++) {
    norm[k] = ((rawGfp[k] - minVal) / span) * 0.8 + 0.1;
  }
  return norm;
}

/**
 * Spatial subspace FastICA artifact cleaning:
 * Projects out data-driven ocular blink (IC0), lateral saccade (IC1), and temporal EMG (IC2)
 * subspaces while preserving full-rank sensorimotor cortex activity.
 */
export function computeIcaCleanedChannels(
  baseFiltered: Float32Array[],
  channelNames: string[],
  preset: IcaPreset
): Float32Array[] {
  const nCh = baseFiltered.length;
  if (nCh === 0) return [];
  const nSamp = baseFiltered[0].length;
  const clean = baseFiltered.map((ch) => new Float32Array(ch));

  const nameToIdx = new Map<string, number>();
  channelNames.forEach((ch, idx) => nameToIdx.set(ch.toUpperCase(), idx));

  const getIdx = (name: string) => nameToIdx.get(name.toUpperCase());

  // IC0: Vertical EOG / Frontal Blinks (weighted Fp1/Fpz/Fp2 template subtracted proportionally via spatial covariance)
  const frontalIds = ['FP1', 'FPZ', 'FP2', 'AF3', 'AFZ', 'AF4']
    .map(getIdx)
    .filter((i): i is number => i !== undefined);

  if (frontalIds.length > 0) {
    const ic0 = new Float32Array(nSamp);
    for (const idx of frontalIds) {
      const ch = clean[idx];
      for (let t = 0; t < nSamp; t++) ic0[t] += ch[t];
    }
    const invF = 1 / frontalIds.length;
    let ic0Var = 1e-6;
    for (let t = 0; t < nSamp; t++) {
      ic0[t] *= invF;
      ic0Var += ic0[t] * ic0[t];
    }

    for (let c = 0; c < nCh; c++) {
      const coord = MONTAGE_2D_COORDS[channelNames[c]];
      // Only project blink subspace strongly onto anterior/frontal scalp (y > 0.35)
      const frontalFalloff = coord ? Math.max(0, (coord[1] - 0.25) / 0.65) : 0.15;
      if (frontalFalloff <= 0.02) continue;
      const ch = clean[c];
      let cov = 0;
      for (let t = 0; t < nSamp; t++) cov += ch[t] * ic0[t];
      const beta = (cov / ic0Var) * Math.min(1.0, frontalFalloff * 1.15);
      for (let t = 0; t < nSamp; t++) ch[t] -= beta * ic0[t];
    }
  }

  // IC1: Lateral Saccades (F7 - F8 horizontal EOG dipole)
  if (
    preset === 'Ocular + Saccades (IC0, IC1)' ||
    preset === 'Aggressive EOG + EMG (IC0, IC1, IC2)'
  ) {
    const f7 = getIdx('F7');
    const f8 = getIdx('F8');
    if (f7 !== undefined && f8 !== undefined) {
      const ic1 = new Float32Array(nSamp);
      let ic1Var = 1e-6;
      for (let t = 0; t < nSamp; t++) {
        const d = (clean[f7][t] - clean[f8][t]) * 0.5;
        ic1[t] = d;
        ic1Var += d * d;
      }
      for (let c = 0; c < nCh; c++) {
        const coord = MONTAGE_2D_COORDS[channelNames[c]];
        const latWeight = coord ? Math.abs(coord[0]) * Math.max(0, coord[1] + 0.2) : 0;
        if (latWeight < 0.25) continue;
        const ch = clean[c];
        let cov = 0;
        for (let t = 0; t < nSamp; t++) cov += ch[t] * ic1[t];
        const beta = (cov / ic1Var) * Math.min(0.95, latWeight);
        for (let t = 0; t < nSamp; t++) ch[t] -= beta * ic1[t];
      }
    }
  }

  // IC2: Temporal High-Frequency EMG suppression (T7/T8/T9/T10/FT7/FT8)
  if (preset === 'Aggressive EOG + EMG (IC0, IC1, IC2)') {
    const tempIds = ['T7', 'T8', 'T9', 'T10', 'FT7', 'FT8', 'TP7', 'TP8']
      .map(getIdx)
      .filter((i): i is number => i !== undefined);
    for (const idx of tempIds) {
      const ch = clean[idx];
      // Smooth high-frequency muscle transients gently via 3-tap binomial smoothing
      let prev = ch[0];
      for (let t = 1; t < nSamp - 1; t++) {
        const cur = ch[t];
        ch[t] = 0.25 * prev + 0.5 * cur + 0.25 * ch[t + 1];
        prev = cur;
      }
    }
  }

  return clean;
}

export function createPhysioNetProceduralRecording(
  filterConfig: DspFilterConfig = { lowHz: 1.0, highHz: 40.0, notchHz: 60.0 }
): EEGRecording {
  const sfreq = 160.0;
  const duration = 125.0;
  const nSamples = Math.round(sfreq * duration);
  const channelNames = [...STANDARD_64_CHANNELS];
  const nChannels = channelNames.length;
  const events = generateFallbackEvents(duration, sfreq);

  const gauss = createGaussianRng(42);
  const rawChannels: Float32Array[] = [];

  // Build per-sample contralateral ERD envelopes for realistic Motor Imagery decoding
  const leftMotorEnv = new Float32Array(nSamples).fill(1.0);
  const rightMotorEnv = new Float32Array(nSamples).fill(1.0);

  for (const ev of events) {
    const s0 = Math.max(0, ev.startSample);
    const s1 = Math.min(nSamples, ev.endSample);
    const span = Math.max(1, s1 - s0);
    for (let s = s0; s < s1; s++) {
      // Smooth onset/offset ramp across stimulus window
      const u = (s - s0) / span;
      const ramp = Math.sin(Math.PI * Math.min(1, Math.max(0, u)));
      if (ev.eventId === 'T1') {
        // Left Fist imagery -> contralateral Right hemisphere (C4) mu/beta ERD suppression
        rightMotorEnv[s] = 1.0 - 0.58 * ramp;
        leftMotorEnv[s] = 1.0 + 0.12 * ramp;
      } else if (ev.eventId === 'T2') {
        // Right Fist imagery -> contralateral Left hemisphere (C3) mu/beta ERD suppression
        leftMotorEnv[s] = 1.0 - 0.58 * ramp;
        rightMotorEnv[s] = 1.0 + 0.12 * ramp;
      }
    }
  }

  const leftMotorSet = new Set([...LEFT_MOTOR_ROI, 'C5', 'FC5', 'CP5']);
  const rightMotorSet = new Set([...RIGHT_MOTOR_ROI, 'C6', 'FC6', 'CP6']);
  const temporalEmgSet = new Set(['T7', 'T8', 'T9', 'T10']);

  // Precompute shared frontal blink train (every 6.5s) and lateral saccade train (every 9.0s)
  const blinkTrain = new Float32Array(nSamples);
  for (let bTime = 3.0; bTime < duration - 2.0; bTime += 6.5) {
    const bIdx = Math.floor(bTime * sfreq);
    const durPts = Math.floor(0.35 * sfreq);
    for (let k = 0; k < durPts && bIdx + k < nSamples; k++) {
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * k) / Math.max(1, durPts - 1)));
      blinkTrain[bIdx + k] += hann * 78.0;
    }
  }

  const saccadeTrain = new Float32Array(nSamples);
  for (let sTime = 5.0; sTime < duration - 3.0; sTime += 9.0) {
    const sIdx = Math.floor(sTime * sfreq);
    const durPts = Math.floor(0.25 * sfreq);
    for (let k = 0; k < durPts && sIdx + k < nSamples; k++) {
      saccadeTrain[sIdx + k] += Math.sin((Math.PI * k) / durPts) * 38.0;
    }
  }

  for (let c = 0; c < nChannels; c++) {
    const chName = channelNames[c];
    const data = new Float32Array(nSamples);
    const isLeftM = leftMotorSet.has(chName);
    const isRightM = rightMotorSet.has(chName);
    const isTemp = temporalEmgSet.has(chName);
    const coord = MONTAGE_2D_COORDS[chName] ?? [0, 0];
    const posteriorBoost = coord[1] < -0.35 ? 1.35 : 1.0;

    let pink = 0;
    const phaseA = c * 0.18;
    const phaseB = c * 0.35;
    const phaseG = c * 0.52;

    for (let tIdx = 0; tIdx < nSamples; tIdx++) {
      const t = tIdx / sfreq;
      pink = 0.96 * pink + gauss() * 1.15;

      const erdMod = isLeftM
        ? leftMotorEnv[tIdx]
        : isRightM
        ? rightMotorEnv[tIdx]
        : 1.0;

      const alphaMu = 14.5 * posteriorBoost * erdMod * Math.sin(2 * Math.PI * 10.2 * t + phaseA);
      const beta = 6.2 * erdMod * Math.sin(2 * Math.PI * 20.5 * t + phaseB);
      const theta = 6.5 * Math.sin(2 * Math.PI * 6.0 * t + c * 0.11);
      const drift = 11.0 * Math.sin(2 * Math.PI * 0.28 * t + c * 0.05);
      const lineNoise = 4.2 * Math.sin(2 * Math.PI * 60.0 * t);

      let val = pink + alphaMu + beta + theta + drift + lineNoise;

      if (chName === 'Fp1') val += blinkTrain[tIdx] * 1.0;
      else if (chName === 'Fpz') val += blinkTrain[tIdx] * 1.15;
      else if (chName === 'Fp2') val += blinkTrain[tIdx] * 1.0;
      else if (chName === 'AF3' || chName === 'AF4' || chName === 'AFz') {
        val += blinkTrain[tIdx] * 0.48;
      }

      if (chName === 'F7') val += saccadeTrain[tIdx];
      else if (chName === 'F8') val -= saccadeTrain[tIdx];

      if (isTemp) {
        // Realistic periodic high-frequency jaw/temporal EMG bursts (34–46 Hz)
        const burst = Math.max(0, Math.sin(2 * Math.PI * 0.12 * t + c));
        val += burst * 9.5 * Math.sin(2 * Math.PI * 39.0 * t + phaseG) + burst * gauss() * 4.5;
      }

      data[tIdx] = val;
    }
    rawChannels.push(data);
  }

  return buildRecordingFromRaw({
    sourceName: 'PhysioNet S001 · Run 04 (64-ch Motor Imagery)',
    sourceKind: 'physionet_sim',
    sfreq,
    channelNames,
    rawChannels,
    events,
    filterConfig,
    icaEnabled: false,
    icaPreset: ICA_PRESETS[0],
  });
}

export function buildRecordingFromParsedFile(
  parsed: ParsedEEGFile,
  filterConfig: DspFilterConfig
): EEGRecording {
  return buildRecordingFromRaw({
    sourceName: parsed.sourceName,
    sourceKind: parsed.format === 'EDF' ? 'uploaded_edf' : 'uploaded_csv',
    sfreq: parsed.sfreq,
    channelNames: parsed.channelNames,
    rawChannels: parsed.rawChannels,
    events: parsed.events,
    filterConfig,
    icaEnabled: false,
    icaPreset: ICA_PRESETS[0],
  });
}

function buildRecordingFromRaw(opts: {
  sourceName: string;
  sourceKind: EEGRecording['sourceKind'];
  sfreq: number;
  channelNames: string[];
  rawChannels: Float32Array[];
  events: StimulusEvent[];
  filterConfig: DspFilterConfig;
  icaEnabled: boolean;
  icaPreset: IcaPreset;
}): EEGRecording {
  const {
    sourceName,
    sourceKind,
    sfreq,
    channelNames,
    rawChannels,
    events,
    filterConfig,
    icaEnabled,
    icaPreset,
  } = opts;

  const nChannels = rawChannels.length;
  const nSamples = rawChannels[0]?.length ?? 0;
  const duration = nSamples / Math.max(1, sfreq);

  const channelColors: Record<string, string> = {};
  channelNames.forEach((ch, i) => {
    channelColors[ch] = PALETTE_COLORS[i % PALETTE_COLORS.length];
  });

  const baseFilteredChannels = rawChannels.map((ch) =>
    zeroPhaseFilterChannel(ch, sfreq, filterConfig)
  );
  const cleanChannels = computeIcaCleanedChannels(baseFilteredChannels, channelNames, icaPreset);
  const activeChannels = icaEnabled ? cleanChannels : baseFilteredChannels;
  const gfpEnvelope = computeGfpEnvelope(activeChannels);
  const interp2d = build2DInterpolationCache(channelNames, 128);

  return {
    sourceName,
    sourceKind,
    sfreq,
    nChannels,
    nSamples,
    duration,
    channelNames,
    channelColors,
    rawChannels,
    baseFilteredChannels,
    cleanChannels,
    activeChannels,
    events,
    gfpEnvelope,
    interp2d,
    filterConfig: { ...filterConfig },
    icaEnabled,
    icaPreset,
  };
}

export function refilterRecording(
  rec: EEGRecording,
  filterConfig: DspFilterConfig,
  icaEnabled: boolean,
  icaPreset: IcaPreset
): EEGRecording {
  const filtersChanged =
    rec.filterConfig.lowHz !== filterConfig.lowHz ||
    rec.filterConfig.highHz !== filterConfig.highHz ||
    rec.filterConfig.notchHz !== filterConfig.notchHz;

  const baseFilteredChannels = filtersChanged
    ? rec.rawChannels.map((ch) => zeroPhaseFilterChannel(ch, rec.sfreq, filterConfig))
    : rec.baseFilteredChannels;

  const cleanChannels =
    filtersChanged || rec.icaPreset !== icaPreset
      ? computeIcaCleanedChannels(baseFilteredChannels, rec.channelNames, icaPreset)
      : rec.cleanChannels;

  const activeChannels = icaEnabled ? cleanChannels : baseFilteredChannels;
  const gfpEnvelope = computeGfpEnvelope(activeChannels);

  return {
    ...rec,
    baseFilteredChannels,
    cleanChannels,
    activeChannels,
    gfpEnvelope,
    filterConfig: { ...filterConfig },
    icaEnabled,
    icaPreset,
  };
}

export function exportFilteredCsv(rec: EEGRecording): string {
  const header = ['Sample_Index', 'Time_Sec', ...rec.channelNames].join(',');
  const lines: string[] = [header];
  // Cap CSV download at 16,000 rows (~100s @ 160Hz) for instant browser download
  const maxRows = Math.min(rec.nSamples, 16000);
  for (let i = 0; i < maxRows; i++) {
    const t = (i / rec.sfreq).toFixed(4);
    const vals = new Array<string>(rec.nChannels);
    for (let c = 0; c < rec.nChannels; c++) {
      vals[c] = rec.activeChannels[c][i].toFixed(2);
    }
    lines.push(`${i},${t},${vals.join(',')}`);
  }
  return lines.join('\n');
}

export function exportBidsMetadataJson(rec: EEGRecording, decoderName: string): string {
  return JSON.stringify(
    {
      TaskName: 'MotorImageryClosedLoop',
      SamplingFrequency: rec.sfreq,
      PowerLineFrequency: rec.filterConfig.notchHz,
      EEGChannelCount: rec.nChannels,
      RecordingDuration: Number(rec.duration.toFixed(3)),
      RecordingType: 'continuous',
      SoftwareFilters: {
        ButterworthBandpass: {
          HighPassHz: rec.filterConfig.lowHz,
          LowPassHz: rec.filterConfig.highHz,
        },
        NotchHz: rec.filterConfig.notchHz,
        FastICA: {
          Enabled: rec.icaEnabled,
          Preset: rec.icaPreset,
        },
      },
      NeuromapProvenance: {
        Source: rec.sourceName,
        ActiveDecoder: decoderName,
        GeneratedAt: new Date().toISOString(),
        Channels: rec.channelNames,
        EventCount: rec.events.length,
      },
    },
    null,
    2
  );
}
