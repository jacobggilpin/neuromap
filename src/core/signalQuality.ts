import { MONTAGE_2D_COORDS, STANDARD_64_CHANNELS } from './config';
import { computeRealSpectrum } from './dspAndFft';

export type ChannelStatus = 'GOOD' | 'WARN' | 'BAD';

export interface ChannelQuality {
  name: string;
  status: ChannelStatus;
  sqi: number; // 0..100
  rmsUv: number;
  ptpUv: number;
  lineNoiseRatio: number;
  emgRatio: number;
  kurtosis: number;
  flags: string[];
}

export interface SignalQualityReport {
  channels: ChannelQuality[];
  aggregateSqi: number;
  goodCount: number;
  warnCount: number;
  badCount: number;
  badChannels: string[];
  warnChannels: string[];
  activeFlags: string[];
  statusMap: Record<string, ChannelStatus>;
  maxLineNoiseRatio: number;
  maxEmgRatio: number;
  maxBlinkKurtosis: number;
}

export function evaluateSignalQuality(
  windowChannelsUv: Float32Array[],
  channelNames: string[],
  sfreq = 160.0,
  lineFreq = 60.0
): SignalQualityReport {
  const nCh = windowChannelsUv.length;
  const channels: ChannelQuality[] = [];
  const badChannels: string[] = [];
  const warnChannels: string[] = [];
  const activeFlagSet = new Set<string>();
  const statusMap: Record<string, ChannelStatus> = {};

  let sqiSum = 0;
  let maxLineNoiseRatio = 0;
  let maxEmgRatio = 0;
  let maxBlinkKurtosis = 0;

  for (let i = 0; i < nCh; i++) {
    const chData = windowChannelsUv[i];
    const name = channelNames[i] ?? STANDARD_64_CHANNELS[i] ?? `Ch${i + 1}`;
    const nT = chData.length;

    let hasNonFinite = false;
    let sum = 0;
    let minV = Infinity;
    let maxV = -Infinity;
    let peakAbs = 0;

    for (let t = 0; t < nT; t++) {
      const v = chData[t];
      if (!Number.isFinite(v)) {
        hasNonFinite = true;
        continue;
      }
      sum += v;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
      const a = Math.abs(v);
      if (a > peakAbs) peakAbs = a;
    }

    const mean = sum / Math.max(1, nT);
    const ptp = Number.isFinite(maxV - minV) ? maxV - minV : 0;

    let m2 = 0;
    let m4 = 0;
    for (let t = 0; t < nT; t++) {
      const d = (Number.isFinite(chData[t]) ? chData[t] : 0) - mean;
      const d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
    }
    const variance = m2 / Math.max(1, nT);
    const rms = Math.sqrt(variance);
    const kurtosis = variance > 1e-9 ? m4 / Math.max(1, nT) / (variance * variance) - 3.0 : 0.0;

    const { freqs, power } = computeRealSpectrum(chData, sfreq);
    let broadPow = 1e-12;
    let linePow = 0;
    let muBetaPow = 1e-12;
    let emgPow = 0;
    const lineBw = Math.max(2.0, sfreq / Math.max(1, nT));
    const maxBroad = Math.min(0.49 * sfreq, 70.0);
    const emgHi = Math.min(50.0, 0.49 * sfreq);

    for (let k = 0; k < freqs.length; k++) {
      const f = freqs[k];
      const p = power[k];
      if (f >= 1.0 && f <= maxBroad) broadPow += p;
      if (lineFreq < 0.5 * sfreq && Math.abs(f - lineFreq) <= lineBw) linePow += p;
      if (f >= 8.0 && f <= Math.min(30.0, 0.49 * sfreq)) muBetaPow += p;
      if (f >= 30.0 && f <= emgHi) emgPow += p;
    }

    const lineRatio = linePow / broadPow;
    const emgRatio = emgPow / muBetaPow;

    if (lineRatio > maxLineNoiseRatio) maxLineNoiseRatio = lineRatio;
    if (emgRatio > maxEmgRatio) maxEmgRatio = emgRatio;
    if (kurtosis > maxBlinkKurtosis) maxBlinkKurtosis = kurtosis;

    const flags: string[] = [];
    let penalty = 0;
    let isBad = false;

    if (hasNonFinite) {
      flags.push('NON_FINITE');
      penalty += 100;
      isBad = true;
    }
    if (ptp < 0.5) {
      flags.push('FLATLINE');
      penalty += 90;
      isBad = true;
    }
    if (peakAbs >= 350.0) {
      flags.push('RAIL');
      penalty += 85;
      isBad = true;
    }
    if (lineRatio >= 0.45) {
      flags.push('LINE_NOISE');
      penalty += 55;
      isBad = true;
    } else if (lineRatio >= 0.22) {
      flags.push('LINE_NOISE');
      penalty += 25;
    }
    if (emgRatio >= 2.0) {
      flags.push('EMG');
      penalty += 45;
      isBad = true;
    } else if (emgRatio >= 0.85) {
      flags.push('EMG');
      penalty += 20;
    }
    if (kurtosis >= 5.2) {
      flags.push('BLINK');
      penalty += 25;
    }

    const sqi = Math.max(0, Math.min(100, 100 - penalty));
    let status: ChannelStatus = 'GOOD';
    if (isBad || sqi < 45) {
      status = 'BAD';
      badChannels.push(name);
    } else if (flags.length > 0 || sqi < 80) {
      status = 'WARN';
      warnChannels.push(name);
    }

    flags.forEach((f) => activeFlagSet.add(f));
    statusMap[name] = status;
    sqiSum += sqi;

    channels.push({
      name,
      status,
      sqi,
      rmsUv: rms,
      ptpUv: ptp,
      lineNoiseRatio: lineRatio,
      emgRatio,
      kurtosis,
      flags,
    });
  }

  const goodCount = Math.max(0, nCh - badChannels.length - warnChannels.length);
  return {
    channels,
    aggregateSqi: nCh > 0 ? sqiSum / nCh : 0,
    goodCount,
    warnCount: warnChannels.length,
    badCount: badChannels.length,
    badChannels,
    warnChannels,
    activeFlags: Array.from(activeFlagSet).sort(),
    statusMap,
    maxLineNoiseRatio,
    maxEmgRatio,
    maxBlinkKurtosis,
  };
}

export function interpolateBadChannels(
  windowChannels: Float32Array[],
  badNames: string[],
  channelNames: string[]
): Float32Array[] {
  if (badNames.length === 0) return windowChannels;
  const badSet = new Set(badNames);
  const out = windowChannels.map((c) => new Float32Array(c));
  const goodIndices: number[] = [];

  for (let i = 0; i < channelNames.length; i++) {
    if (!badSet.has(channelNames[i]) && MONTAGE_2D_COORDS[channelNames[i]]) {
      goodIndices.push(i);
    }
  }
  if (goodIndices.length === 0) return out;

  for (let i = 0; i < channelNames.length; i++) {
    const chName = channelNames[i];
    if (!badSet.has(chName)) continue;
    const targetCoord = MONTAGE_2D_COORDS[chName];
    if (!targetCoord) continue;

    const weights = new Float64Array(goodIndices.length);
    let wSum = 0;
    for (let g = 0; g < goodIndices.length; g++) {
      const gCoord = MONTAGE_2D_COORDS[channelNames[goodIndices[g]]];
      const dx = gCoord[0] - targetCoord[0];
      const dy = gCoord[1] - targetCoord[1];
      const distSq = dx * dx + dy * dy + 0.015;
      const w = 1.0 / Math.pow(distSq, 1.5);
      weights[g] = w;
      wSum += w;
    }
    const nT = out[i].length;
    out[i].fill(0);
    for (let g = 0; g < goodIndices.length; g++) {
      const nw = weights[g] / wSum;
      const src = windowChannels[goodIndices[g]];
      for (let t = 0; t < nT; t++) {
        out[i][t] += src[t] * nw;
      }
    }
  }
  return out;
}
