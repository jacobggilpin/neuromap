// Cross-Subject Euclidean Alignment (EA) + 10-Trial Few-Shot UniversalBrain Transfer Head
// Pure TypeScript symmetric Jacobi eigendecomposition for R^(-1/2) whitening + L2 ridge head

import { LEFT_MOTOR_ROI, RIGHT_MOTOR_ROI, StimulusEvent } from './config';
import { computeRealSpectrum } from './dspAndFft';

export type CalibrationClass = 'Left Fist' | 'Rest' | 'Right Fist';

export interface CalibrationTrialSample {
  label: CalibrationClass;
  roiWindow: Float32Array[]; // (K x T) ROI channels
  rawFeatures: Float64Array; // (D,)
}

export interface EaCalibrationModel {
  roiChannelNames: string[];
  roiChannelIndices: number[];
  eaWhiteningMatrix: Float64Array; // K x K symmetric R^(-1/2)
  eaConditionBefore: number;
  eaConditionAfter: number;
  // 3-class ridge classifier weights: [Left Fist, Rest, Right Fist], each length (D + 1) with bias
  classWeights: [Float64Array, Float64Array, Float64Array];
  featureMean: Float64Array;
  featureStd: Float64Array;
  trialCount: number;
  looAccuracyPct: number;
  calibratedAt: string;
  mode: 'guided_live' | 'open_loop_events';
}

export const CALIBRATION_ROI_CHANNELS = [
  'C3',
  'C4',
  'Cz',
  'FC3',
  'FC4',
  'CP3',
  'CP4',
  'Fp1',
];

export const GUIDED_10_TRIAL_SEQUENCE: CalibrationClass[] = [
  'Rest',
  'Left Fist',
  'Right Fist',
  'Left Fist',
  'Rest',
  'Right Fist',
  'Left Fist',
  'Right Fist',
  'Left Fist',
  'Right Fist',
];

/**
 * Resolve available ROI channel indices for Euclidean Alignment (up to 8 key sensorimotor/frontal channels).
 */
export function resolveRoiChannels(channelNames: string[]): {
  names: string[];
  indices: number[];
} {
  const upperMap = new Map<string, number>();
  channelNames.forEach((ch, idx) => upperMap.set(ch.toUpperCase(), idx));

  const names: string[] = [];
  const indices: number[] = [];

  for (const target of CALIBRATION_ROI_CHANNELS) {
    const idx = upperMap.get(target.toUpperCase());
    if (idx !== undefined) {
      names.push(channelNames[idx]);
      indices.push(idx);
    }
  }

  // Fallback for non-standard montages: take first min(8, nCh) channels
  if (indices.length < 2) {
    const count = Math.min(8, channelNames.length);
    names.length = 0;
    indices.length = 0;
    for (let i = 0; i < count; i++) {
      names.push(channelNames[i]);
      indices.push(i);
    }
  }

  return { names, indices };
}

/**
 * Compute K x K sample covariance matrix with trace-scaled Ledoit-Wolf shrinkage for SPD stability.
 */
function computeCovMatrix(roiWindow: Float32Array[]): Float64Array {
  const k = roiWindow.length;
  const nT = roiWindow[0]?.length ?? 1;
  const cov = new Float64Array(k * k);
  const means = new Float64Array(k);

  for (let i = 0; i < k; i++) {
    let s = 0;
    const arr = roiWindow[i];
    for (let t = 0; t < nT; t++) s += arr[t];
    means[i] = s / Math.max(1, nT);
  }

  const invT = 1 / Math.max(1, nT - 1);
  let trace = 0;
  for (let i = 0; i < k; i++) {
    const ai = roiWindow[i];
    const mi = means[i];
    for (let j = i; j < k; j++) {
      const aj = roiWindow[j];
      const mj = means[j];
      let dot = 0;
      for (let t = 0; t < nT; t++) {
        dot += (ai[t] - mi) * (aj[t] - mj);
      }
      const val = dot * invT;
      cov[i * k + j] = val;
      cov[j * k + i] = val;
    }
    trace += cov[i * k + i];
  }

  // Shrinkage regularization (alpha = 0.08) guarantees strictly positive-definite covariance
  const alpha = 0.08;
  const avgDiag = Math.max(1e-4, trace / Math.max(1, k));
  for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) {
      cov[i * k + j] = (1 - alpha) * cov[i * k + j] + (i === j ? alpha * avgDiag : 0);
    }
  }
  return cov;
}

/**
 * Symmetric Jacobi Eigendecomposition for small K x K SPD matrices (K <= 12).
 * Returns eigenvalues and orthogonal eigenvector columns V so A = V * diag(evals) * V^T.
 */
function jacobiEigenSymmetric(
  mat: Float64Array,
  k: number
): { evals: Float64Array; vecs: Float64Array } {
  const a = Float64Array.from(mat);
  const v = new Float64Array(k * k);
  for (let i = 0; i < k; i++) v[i * k + i] = 1.0;

  const maxIter = 50 * k * k;
  for (let iter = 0; iter < maxIter; iter++) {
    // Find largest off-diagonal element
    let p = 0;
    let q = 1;
    let maxOff = 0;
    for (let i = 0; i < k; i++) {
      for (let j = i + 1; j < k; j++) {
        const val = Math.abs(a[i * k + j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-10) break;

    const app = a[p * k + p];
    const aqq = a[q * k + q];
    const apq = a[p * k + q];
    const tau = (aqq - app) / (2.0 * apq);
    const t =
      tau >= 0
        ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
        : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
    const c = 1.0 / Math.sqrt(1.0 + t * t);
    const s = t * c;

    a[p * k + p] = app - t * apq;
    a[q * k + q] = aqq + t * apq;
    a[p * k + q] = 0;
    a[q * k + p] = 0;

    for (let r = 0; r < k; r++) {
      if (r === p || r === q) continue;
      const arp = a[r * k + p];
      const arq = a[r * k + q];
      a[r * k + p] = c * arp - s * arq;
      a[p * k + r] = a[r * k + p];
      a[r * k + q] = s * arp + c * arq;
      a[q * k + r] = a[r * k + q];
    }

    for (let r = 0; r < k; r++) {
      const vrp = v[r * k + p];
      const vrq = v[r * k + q];
      v[r * k + p] = c * vrp - s * vrq;
      v[r * k + q] = s * vrp + c * vrq;
    }
  }

  const evals = new Float64Array(k);
  for (let i = 0; i < k; i++) {
    evals[i] = Math.max(1e-6, a[i * k + i]);
  }
  return { evals, vecs: v };
}

/**
 * Compute Euclidean Alignment inverse square root R^(-1/2) = V * diag(evals^(-1/2)) * V^T.
 */
function computeInvSqrtMatrix(meanCov: Float64Array, k: number): {
  invSqrt: Float64Array;
  condNumber: number;
} {
  const { evals, vecs } = jacobiEigenSymmetric(meanCov, k);
  let minE = Infinity;
  let maxE = 0;
  for (let i = 0; i < k; i++) {
    if (evals[i] < minE) minE = evals[i];
    if (evals[i] > maxE) maxE = evals[i];
  }

  const invSqrt = new Float64Array(k * k);
  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      let sum = 0;
      for (let m = 0; m < k; m++) {
        sum += vecs[i * k + m] * (1.0 / Math.sqrt(evals[m])) * vecs[j * k + m];
      }
      invSqrt[i * k + j] = sum;
      invSqrt[j * k + i] = sum;
    }
  }

  return {
    invSqrt,
    condNumber: maxE / Math.max(1e-6, minE),
  };
}

/**
 * Apply Euclidean Alignment matrix W (K x K) to a (K x T) EEG window -> whitened (K x T).
 */
export function applyEaWhitening(
  roiWindow: Float32Array[],
  whiteningMatrix: Float64Array
): Float32Array[] {
  const k = roiWindow.length;
  const nT = roiWindow[0]?.length ?? 0;
  const aligned: Float32Array[] = Array.from({ length: k }, () => new Float32Array(nT));

  for (let i = 0; i < k; i++) {
    const out = aligned[i];
    const rowOff = i * k;
    for (let j = 0; j < k; j++) {
      const w = whiteningMatrix[rowOff + j];
      const src = roiWindow[j];
      for (let t = 0; t < nT; t++) {
        out[t] += w * src[t];
      }
    }
  }
  return aligned;
}

function bandAvg(freqs: Float32Array, power: Float32Array, lo: number, hi: number): number {
  let s = 0;
  let c = 0;
  for (let k = 0; k < freqs.length; k++) {
    if (freqs[k] >= lo && freqs[k] <= hi) {
      s += power[k];
      c++;
    }
  }
  return c > 0 ? s / c : 1e-6;
}

/**
 * Extract an 8-D UniversalBrain-aligned spectral & spatial embedding from an aligned ROI window.
 */
export function extractFewShotEmbedding(
  roiWindow: Float32Array[],
  roiChannelNames: string[],
  sfreq: number
): Float64Array {
  const k = roiWindow.length;
  const muPow = new Float64Array(k);
  const betaPow = new Float64Array(k);
  const thetaPow = new Float64Array(k);

  for (let c = 0; c < k; c++) {
    const { freqs, power } = computeRealSpectrum(roiWindow[c], sfreq);
    thetaPow[c] = bandAvg(freqs, power, 4.0, 7.5);
    muPow[c] = bandAvg(freqs, power, 8.0, 12.5);
    betaPow[c] = bandAvg(freqs, power, 13.0, 30.0);
  }

  const leftSet = new Set(LEFT_MOTOR_ROI.map((s) => s.toUpperCase()));
  const rightSet = new Set(RIGHT_MOTOR_ROI.map((s) => s.toUpperCase()));

  let muL = 0;
  let nL = 0;
  let betaL = 0;
  let muR = 0;
  let nR = 0;
  let betaR = 0;
  let globalMu = 0;
  let globalBeta = 0;
  let globalTheta = 0;

  for (let c = 0; c < k; c++) {
    const up = roiChannelNames[c].toUpperCase();
    globalMu += muPow[c];
    globalBeta += betaPow[c];
    globalTheta += thetaPow[c];
    if (leftSet.has(up)) {
      muL += muPow[c];
      betaL += betaPow[c];
      nL++;
    } else if (rightSet.has(up)) {
      muR += muPow[c];
      betaR += betaPow[c];
      nR++;
    }
  }

  globalMu /= Math.max(1, k);
  globalBeta /= Math.max(1, k);
  globalTheta /= Math.max(1, k);

  muL = nL > 0 ? muL / nL : muPow[0] ?? globalMu;
  betaL = nL > 0 ? betaL / nL : betaPow[0] ?? globalBeta;
  muR = nR > 0 ? muR / nR : muPow[Math.min(1, k - 1)] ?? globalMu;
  betaR = nR > 0 ? betaR / nR : betaPow[Math.min(1, k - 1)] ?? globalBeta;

  const logMuL = Math.log(muL + 1e-6);
  const logMuR = Math.log(muR + 1e-6);
  const logBetaL = Math.log(betaL + 1e-6);
  const logBetaR = Math.log(betaR + 1e-6);
  const muContrast = logMuL - logMuR;
  const betaContrast = logBetaL - logBetaR;
  const lat = (muL - muR) / (muL + muR + 1e-6);
  const engagement = Math.log((globalBeta + 1e-6) / (globalMu + globalTheta + 1e-6));

  return new Float64Array([
    logMuL,
    logMuR,
    logBetaL,
    logBetaR,
    muContrast,
    betaContrast,
    lat,
    engagement,
  ]);
}

/**
 * Solve small (M x M) linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solveLinearSystem(aMat: Float64Array, bVec: Float64Array, m: number): Float64Array {
  const a = Float64Array.from(aMat);
  const b = Float64Array.from(bVec);

  for (let col = 0; col < m; col++) {
    let pivot = col;
    let maxVal = Math.abs(a[col * m + col]);
    for (let row = col + 1; row < m; row++) {
      const val = Math.abs(a[row * m + col]);
      if (val > maxVal) {
        maxVal = val;
        pivot = row;
      }
    }
    if (pivot !== col) {
      for (let c = col; c < m; c++) {
        const tmp = a[col * m + c];
        a[col * m + c] = a[pivot * m + c];
        a[pivot * m + c] = tmp;
      }
      const tb = b[col];
      b[col] = b[pivot];
      b[pivot] = tb;
    }

    const diag = Math.abs(a[col * m + col]) < 1e-9 ? 1e-9 : a[col * m + col];
    for (let row = col + 1; row < m; row++) {
      const factor = a[row * m + col] / diag;
      for (let c = col; c < m; c++) {
        a[row * m + c] -= factor * a[col * m + c];
      }
      b[row] -= factor * b[col];
    }
  }

  const x = new Float64Array(m);
  for (let row = m - 1; row >= 0; row--) {
    let sum = b[row];
    for (let c = row + 1; c < m; c++) {
      sum -= a[row * m + c] * x[c];
    }
    const diag = Math.abs(a[row * m + row]) < 1e-9 ? 1e-9 : a[row * m + row];
    x[row] = sum / diag;
  }
  return x;
}

const CLASS_ORDER: [CalibrationClass, CalibrationClass, CalibrationClass] = [
  'Left Fist',
  'Rest',
  'Right Fist',
];

function fitOneVsRestRidgeHead(
  normFeatures: Float64Array[],
  labels: CalibrationClass[],
  lambda = 1.5
): [Float64Array, Float64Array, Float64Array] {
  const n = normFeatures.length;
  const d = normFeatures[0]?.length ?? 8;
  const m = d + 1; // + bias

  // Build Gram matrix X^T X + lambda * I (do not penalize bias)
  const gram = new Float64Array(m * m);
  for (let s = 0; s < n; s++) {
    const f = normFeatures[s];
    for (let i = 0; i < m; i++) {
      const xi = i < d ? f[i] : 1.0;
      for (let j = i; j < m; j++) {
        const xj = j < d ? f[j] : 1.0;
        gram[i * m + j] += xi * xj;
      }
    }
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < i; j++) gram[i * m + j] = gram[j * m + i];
    if (i < d) gram[i * m + i] += lambda;
    else gram[i * m + i] += 1e-4;
  }

  const weights = CLASS_ORDER.map((cls) => {
    const xty = new Float64Array(m);
    for (let s = 0; s < n; s++) {
      const y = labels[s] === cls ? 1.0 : -1.0;
      const f = normFeatures[s];
      for (let i = 0; i < d; i++) xty[i] += f[i] * y;
      xty[d] += y;
    }
    return solveLinearSystem(gram, xty, m);
  }) as [Float64Array, Float64Array, Float64Array];

  return weights;
}

export function predictFewShotProbabilities(
  alignedEmbedding: Float64Array,
  model: EaCalibrationModel
): { 'Left Fist': number; Rest: number; 'Right Fist': number } {
  const d = alignedEmbedding.length;
  const logits = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const w = model.classWeights[c];
    let z = w[d];
    for (let i = 0; i < d; i++) {
      const normVal = (alignedEmbedding[i] - model.featureMean[i]) / model.featureStd[i];
      z += w[i] * normVal;
    }
    logits[c] = z * 2.2;
  }
  const maxZ = Math.max(logits[0], logits[1], logits[2]);
  const e0 = Math.exp(logits[0] - maxZ);
  const e1 = Math.exp(logits[1] - maxZ);
  const e2 = Math.exp(logits[2] - maxZ);
  const sum = e0 + e1 + e2;
  return {
    'Left Fist': e0 / sum,
    Rest: e1 / sum,
    'Right Fist': e2 / sum,
  };
}

/**
 * Fit Euclidean Alignment reference whitening matrix R^(-1/2) + 10-Trial Few-Shot Head
 * and compute Leave-One-Trial-Out (LOO) accuracy.
 */
export function fitEaCalibrationModel(opts: {
  trials: Array<{ label: CalibrationClass; roiWindow: Float32Array[] }>;
  roiChannelNames: string[];
  roiChannelIndices: number[];
  sfreq: number;
  mode: 'guided_live' | 'open_loop_events';
}): EaCalibrationModel {
  const { trials, roiChannelNames, roiChannelIndices, sfreq, mode } = opts;
  const k = roiChannelNames.length;
  const nTrials = trials.length;

  // 1. Compute mean spatial covariance matrix R_bar across calibration trials
  const meanCov = new Float64Array(k * k);
  for (const tr of trials) {
    const cov = computeCovMatrix(tr.roiWindow);
    for (let i = 0; i < k * k; i++) meanCov[i] += cov[i] / Math.max(1, nTrials);
  }

  const { invSqrt, condNumber: eaConditionBefore } = computeInvSqrtMatrix(meanCov, k);

  // Measure post-EA condition number on aligned mean covariance (should be ~1.0)
  const alignedMeanCov = new Float64Array(k * k);
  const alignedEmbeddings: Float64Array[] = [];
  const labels: CalibrationClass[] = [];

  for (const tr of trials) {
    const alignedWin = applyEaWhitening(tr.roiWindow, invSqrt);
    const acov = computeCovMatrix(alignedWin);
    for (let i = 0; i < k * k; i++) alignedMeanCov[i] += acov[i] / Math.max(1, nTrials);
    alignedEmbeddings.push(extractFewShotEmbedding(alignedWin, roiChannelNames, sfreq));
    labels.push(tr.label);
  }

  const { condNumber: eaConditionAfter } = computeInvSqrtMatrix(alignedMeanCov, k);

  // 2. Z-score standardize embeddings
  const d = alignedEmbeddings[0]?.length ?? 8;
  const featureMean = new Float64Array(d);
  const featureStd = new Float64Array(d);

  for (const emb of alignedEmbeddings) {
    for (let i = 0; i < d; i++) featureMean[i] += emb[i] / Math.max(1, nTrials);
  }
  for (const emb of alignedEmbeddings) {
    for (let i = 0; i < d; i++) {
      const diff = emb[i] - featureMean[i];
      featureStd[i] += (diff * diff) / Math.max(1, nTrials);
    }
  }
  for (let i = 0; i < d; i++) {
    featureStd[i] = Math.max(1e-4, Math.sqrt(featureStd[i]));
  }

  const normFeatures = alignedEmbeddings.map((emb) => {
    const out = new Float64Array(d);
    for (let i = 0; i < d; i++) out[i] = (emb[i] - featureMean[i]) / featureStd[i];
    return out;
  });

  // 3. Fit full 3-class Ridge head
  const classWeights = fitOneVsRestRidgeHead(normFeatures, labels, 1.5);

  // 4. Leave-One-Trial-Out (LOO) cross-validation accuracy
  let correct = 0;
  if (nTrials >= 4) {
    for (let hold = 0; hold < nTrials; hold++) {
      const trainX: Float64Array[] = [];
      const trainY: CalibrationClass[] = [];
      for (let i = 0; i < nTrials; i++) {
        if (i === hold) continue;
        trainX.push(normFeatures[i]);
        trainY.push(labels[i]);
      }
      const looWeights = fitOneVsRestRidgeHead(trainX, trainY, 1.5);
      const xTest = normFeatures[hold];
      let bestCls: CalibrationClass = 'Rest';
      let bestScore = -Infinity;
      for (let c = 0; c < 3; c++) {
        const w = looWeights[c];
        let s = w[d];
        for (let i = 0; i < d; i++) s += w[i] * xTest[i];
        if (s > bestScore) {
          bestScore = s;
          bestCls = CLASS_ORDER[c];
        }
      }
      if (bestCls === labels[hold]) correct++;
    }
  }

  return {
    roiChannelNames,
    roiChannelIndices,
    eaWhiteningMatrix: invSqrt,
    eaConditionBefore: Number(eaConditionBefore.toFixed(1)),
    eaConditionAfter: Number(eaConditionAfter.toFixed(2)),
    classWeights,
    featureMean,
    featureStd,
    trialCount: nTrials,
    looAccuracyPct: nTrials > 0 ? Math.round((correct / nTrials) * 100) : 0,
    calibratedAt: new Date().toLocaleTimeString([], {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }),
    mode,
  };
}

/**
 * Instant Open-Loop Calibration: extract up to 10 balanced epochs from loaded recording's T0/T1/T2 events.
 */
export function fitInstantOpenLoopEaCalibration(opts: {
  activeChannels: Float32Array[];
  channelNames: string[];
  events: StimulusEvent[];
  sfreq: number;
}): EaCalibrationModel | null {
  const { activeChannels, channelNames, events, sfreq } = opts;
  const { names, indices } = resolveRoiChannels(channelNames);
  if (indices.length < 2 || events.length < 3) return null;

  const winSamples = Math.max(64, Math.round(sfreq * 2.0));
  const buckets: Record<CalibrationClass, StimulusEvent[]> = {
    'Left Fist': [],
    'Right Fist': [],
    Rest: [],
  };

  for (const ev of events) {
    if (ev.eventId === 'T1') buckets['Left Fist'].push(ev);
    else if (ev.eventId === 'T2') buckets['Right Fist'].push(ev);
    else if (ev.eventId === 'T0') buckets.Rest.push(ev);
  }

  const picked: Array<{ label: CalibrationClass; ev: StimulusEvent }> = [];
  for (let i = 0; i < 4; i++) {
    if (buckets['Left Fist'][i]) picked.push({ label: 'Left Fist', ev: buckets['Left Fist'][i] });
    if (buckets['Right Fist'][i]) picked.push({ label: 'Right Fist', ev: buckets['Right Fist'][i] });
    if (i < 2 && buckets.Rest[i]) picked.push({ label: 'Rest', ev: buckets.Rest[i] });
  }

  const trials: Array<{ label: CalibrationClass; roiWindow: Float32Array[] }> = [];
  const totalSamples = activeChannels[0]?.length ?? 0;

  for (const item of picked.slice(0, 10)) {
    const mid = Math.floor((item.ev.startSample + item.ev.endSample) * 0.5);
    const start = Math.max(0, Math.min(totalSamples - winSamples, mid - Math.floor(winSamples / 2)));
    const end = Math.min(totalSamples, start + winSamples);
    if (end - start < 32) continue;
    const roiWindow = indices.map((chIdx) => activeChannels[chIdx].subarray(start, end));
    trials.push({ label: item.label, roiWindow });
  }

  if (trials.length < 4) return null;
  return fitEaCalibrationModel({
    trials,
    roiChannelNames: names,
    roiChannelIndices: indices,
    sfreq,
    mode: 'open_loop_events',
  });
}
