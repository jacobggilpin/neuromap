// Adaptive Closed-Loop Neurofeedback & Session Drift Guard Engine
// Monitors SQI < 70 threshold, electrode impedance/RMS drift, and mu/beta non-stationarity

import { PsdResult } from './dspAndFft';
import { PredictionResult } from './bciDecoder';
import { SignalQualityReport } from './signalQuality';

export type NeurofeedbackProtocolId = 'motor_erd' | 'alpha_calm' | 'smr_focus';

export interface NeurofeedbackProtocol {
  id: NeurofeedbackProtocolId;
  label: string;
  targetDescription: string;
  defaultThreshold: number;
}

export const NEUROFEEDBACK_PROTOCOLS: NeurofeedbackProtocol[] = [
  {
    id: 'motor_erd',
    label: 'Motor Imagery ERD (8–30 Hz)',
    targetDescription: 'Rewards sustained contralateral C3/C4 mu/beta desynchronization.',
    defaultThreshold: 62,
  },
  {
    id: 'alpha_calm',
    label: 'Alpha Relaxation (8–12.5 Hz)',
    targetDescription: 'Rewards elevated alpha rhythm dominance with low high-frequency EMG.',
    defaultThreshold: 58,
  },
  {
    id: 'smr_focus',
    label: 'Sensorimotor Focus (Beta / Theta)',
    targetDescription: 'Rewards calm beta engagement while suppressing drowsy theta drift.',
    defaultThreshold: 60,
  },
];

export interface DriftSamplePoint {
  timeSec: number;
  sqi: number;
  nonStationarityPct: number;
  electrodeDriftPct: number;
  neurofeedbackScore: number;
}

export interface DriftBaseline {
  meanRmsUv: number;
  muBetaPct: number;
  sampleCount: number;
}

export interface DriftGuardStatus {
  history: DriftSamplePoint[];
  baseline: DriftBaseline | null;
  currentSqi: number;
  electrodeDriftPct: number;
  nonStationarityPct: number;
  neurofeedbackScore: number;
  inTargetZone: boolean;
  targetStreakSec: number;
  sqiAlertActive: boolean;
  driftAlertActive: boolean;
  recommendedAction: 'none' | 'refit_ica' | 'retune_ai_filter';
  alertMessage: string | null;
}

export function createInitialDriftState(): DriftGuardStatus {
  return {
    history: [],
    baseline: null,
    currentSqi: 100,
    electrodeDriftPct: 0,
    nonStationarityPct: 0,
    neurofeedbackScore: 50,
    inTargetZone: false,
    targetStreakSec: 0,
    sqiAlertActive: false,
    driftAlertActive: false,
    recommendedAction: 'none',
    alertMessage: null,
  };
}

export function computeNeurofeedbackScore(opts: {
  protocol: NeurofeedbackProtocolId;
  psd: PsdResult;
  prediction: PredictionResult | null;
  sqiReport: SignalQualityReport | null;
}): number {
  const { protocol, psd, prediction, sqiReport } = opts;
  const bp = psd.bandPowersPct;
  const sqiFactor = sqiReport ? Math.max(0.35, sqiReport.aggregateSqi / 100) : 1.0;

  let raw = 50;
  if (protocol === 'motor_erd') {
    if (prediction && !prediction.artifactGated) {
      const latMag = Math.min(1.0, Math.abs(prediction.lateralityIndex) * 2.1);
      const motorConf = Math.max(
        prediction.probabilities['Left Fist'],
        prediction.probabilities['Right Fist']
      );
      raw = (latMag * 45 + motorConf * 65) * sqiFactor;
    } else {
      raw = 25 * sqiFactor;
    }
  } else if (protocol === 'alpha_calm') {
    const emgPenalty = sqiReport ? Math.min(25, sqiReport.maxEmgRatio * 12) : 0;
    raw = (bp.alphaMu * 2.1 + 18 - emgPenalty) * sqiFactor;
  } else {
    // SMR / Beta-to-Theta focus ratio
    const ratio = bp.beta / Math.max(4, bp.theta + bp.delta * 0.45);
    raw = Math.min(100, ratio * 48 + 20) * sqiFactor;
  }

  return Math.round(Math.max(0, Math.min(100, raw)));
}

export function updateDriftGuardStatus(opts: {
  prev: DriftGuardStatus;
  timeSec: number;
  dtSec: number;
  sqiReport: SignalQualityReport;
  psd: PsdResult;
  prediction: PredictionResult | null;
  protocol: NeurofeedbackProtocolId;
  threshold: number;
}): DriftGuardStatus {
  const { prev, timeSec, dtSec, sqiReport, psd, prediction, protocol, threshold } = opts;

  // Mean channel RMS as proxy for electrode contact/impedance drift
  const meanRms =
    sqiReport.channels.reduce((acc, ch) => acc + ch.rmsUv, 0) /
    Math.max(1, sqiReport.channels.length);
  const curMuBeta = psd.bandPowersPct.alphaMu + psd.bandPowersPct.beta;

  // Establish clean reference baseline over first 5 updates when SQI >= 75
  let baseline = prev.baseline;
  if (!baseline) {
    baseline = { meanRmsUv: Math.max(1, meanRms), muBetaPct: Math.max(5, curMuBeta), sampleCount: 1 };
  } else if (baseline.sampleCount < 6 && sqiReport.aggregateSqi >= 72) {
    const n = baseline.sampleCount + 1;
    baseline = {
      meanRmsUv: (baseline.meanRmsUv * baseline.sampleCount + meanRms) / n,
      muBetaPct: (baseline.muBetaPct * baseline.sampleCount + curMuBeta) / n,
      sampleCount: n,
    };
  }

  const electrodeDriftPct = Math.min(
    100,
    Math.round((Math.abs(meanRms - baseline.meanRmsUv) / Math.max(2, baseline.meanRmsUv)) * 100)
  );
  const nonStationarityPct = Math.min(
    100,
    Math.round((Math.abs(curMuBeta - baseline.muBetaPct) / Math.max(5, baseline.muBetaPct)) * 100)
  );

  const nfScore = computeNeurofeedbackScore({ protocol, psd, prediction, sqiReport });
  const inTargetZone = nfScore >= threshold && sqiReport.aggregateSqi >= 65;
  const targetStreakSec = inTargetZone ? prev.targetStreakSec + dtSec : 0;

  const sqiAlertActive = sqiReport.aggregateSqi < 70;
  const driftAlertActive = nonStationarityPct >= 38 || electrodeDriftPct >= 45;

  let recommendedAction: DriftGuardStatus['recommendedAction'] = 'none';
  let alertMessage: string | null = null;

  if (sqiAlertActive) {
    const hasOcular =
      sqiReport.activeFlags.includes('BLINK') || sqiReport.maxBlinkKurtosis > 5.5;
    recommendedAction = hasOcular ? 'refit_ica' : 'retune_ai_filter';
    alertMessage = hasOcular
      ? `SQI dropped to ${Math.round(sqiReport.aggregateSqi)}/100 (ocular/blink artifact). Refit FastICA or run AI Filter Re-Tune.`
      : `SQI dropped to ${Math.round(sqiReport.aggregateSqi)}/100 (${sqiReport.activeFlags.join(', ') || 'noise'}). Re-tune DSP filters with AI Advisor.`;
  } else if (driftAlertActive) {
    recommendedAction = 'retune_ai_filter';
    alertMessage = `Baseline drift detected (${nonStationarityPct}% μ/β shift, ${electrodeDriftPct}% RMS shift). Consider re-calibrating EA or re-tuning filters.`;
  }

  const point: DriftSamplePoint = {
    timeSec,
    sqi: sqiReport.aggregateSqi,
    nonStationarityPct,
    electrodeDriftPct,
    neurofeedbackScore: nfScore,
  };

  return {
    history: [...prev.history.slice(-89), point],
    baseline,
    currentSqi: sqiReport.aggregateSqi,
    electrodeDriftPct,
    nonStationarityPct,
    neurofeedbackScore: nfScore,
    inTargetZone,
    targetStreakSec,
    sqiAlertActive,
    driftAlertActive,
    recommendedAction,
    alertMessage,
  };
}
