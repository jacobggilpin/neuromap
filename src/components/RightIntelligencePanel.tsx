import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  Check,
  Eye,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Target,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  DECODER_OPTIONS,
  DecodedOutputEntry,
  DecoderModelId,
  PredictionResult,
} from '../core/bciDecoder';
import { IcaPreset, MONTAGE_2D_COORDS } from '../core/config';
import {
  DriftGuardStatus,
  NEUROFEEDBACK_PROTOCOLS,
  NeurofeedbackProtocolId,
} from '../core/driftGuard';
import { DspFilterConfig, PsdResult } from '../core/dspAndFft';
import { EaCalibrationModel } from '../core/eaCalibration';
import { SignalQualityReport } from '../core/signalQuality';

export interface AiFilterRecommendation {
  id: string;
  title: string;
  targetUseCase: string;
  lowHz: number;
  highHz: number;
  notchHz: number;
  icaEnabled: boolean;
  icaPreset: IcaPreset;
  expectedSnrGainDb: number;
  rationale: string;
  tradeoff: string;
}

export type RightPanelTab = 'decoder' | 'neurofeedback' | 'ai_advisor';

interface RightIntelligencePanelProps {
  activeTab: RightPanelTab;
  onChangeTab: (tab: RightPanelTab) => void;
  aiRetuneNonce: number;
  decoderId: DecoderModelId;
  onChangeDecoder: (id: DecoderModelId) => void;
  prediction: PredictionResult | null;
  smoothedScore: number;
  decodedLog: DecodedOutputEntry[];
  onClearLog: () => void;
  sqiReport: SignalQualityReport | null;
  psdResult: PsdResult;
  sfreq: number;
  nChannels: number;
  sourceName: string;
  filterConfig: DspFilterConfig;
  icaEnabled: boolean;
  icaPreset: IcaPreset;
  previewFilterId: string | null;
  onTogglePreviewFilter: (rec: AiFilterRecommendation | null) => void;
  onApplyRecommendation: (rec: AiFilterRecommendation) => void;
  wsConnected: boolean;
  onOpenBridgeTab: () => void;
  eaCalibration: EaCalibrationModel | null;
  onOpenCalibrationModal: () => void;
  driftStatus: DriftGuardStatus;
  nfProtocol: NeurofeedbackProtocolId;
  onChangeNfProtocol: (p: NeurofeedbackProtocolId) => void;
  nfThreshold: number;
  onChangeNfThreshold: (val: number) => void;
  autoRefitIcaOnLowSqi: boolean;
  onToggleAutoRefitIca: (val: boolean) => void;
  onManualRefitIca: () => void;
  onTriggerAiRetune: () => void;
  onResetDriftBaseline: () => void;
  isDark: boolean;
}

const TASK_GOALS = [
  'Motor Imagery (mu/beta ERD 8–30 Hz)',
  'General Clean EEG (UniversalBrain broadband)',
  'Sleep & Vigilance (Delta / Theta / Alpha)',
  'Aggressive Artifact Suppression (EOG + EMG)',
];

export const RightIntelligencePanel: React.FC<RightIntelligencePanelProps> = ({
  activeTab,
  onChangeTab,
  aiRetuneNonce,
  decoderId,
  onChangeDecoder,
  prediction,
  smoothedScore,
  decodedLog,
  onClearLog,
  sqiReport,
  psdResult,
  sfreq,
  nChannels,
  sourceName,
  filterConfig,
  icaEnabled,
  icaPreset,
  previewFilterId,
  onTogglePreviewFilter,
  onApplyRecommendation,
  wsConnected,
  onOpenBridgeTab,
  eaCalibration,
  onOpenCalibrationModal,
  driftStatus,
  nfProtocol,
  onChangeNfProtocol,
  nfThreshold,
  onChangeNfThreshold,
  autoRefitIcaOnLowSqi,
  onToggleAutoRefitIca,
  onManualRefitIca,
  onTriggerAiRetune,
  onResetDriftBaseline,
  isDark,
}) => {
  const [taskGoal, setTaskGoal] = useState(TASK_GOALS[0]);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [diagnosisSummary, setDiagnosisSummary] = useState<string | null>(null);
  const [recommendations, setRecommendations] = useState<AiFilterRecommendation[]>([]);
  const [appliedRecId, setAppliedRecId] = useState<string | null>(null);
  const [audioCueEnabled, setAudioCueEnabled] = useState(false);

  const driftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const lastChimeTsRef = useRef<number>(0);
  const lastRetuneNonceRef = useRef<number>(0);

  const activeDecoderMeta = useMemo(
    () => DECODER_OPTIONS.find((d) => d.id === decoderId) ?? DECODER_OPTIONS[0],
    [decoderId]
  );

  const activeProtocolMeta = useMemo(
    () => NEUROFEEDBACK_PROTOCOLS.find((p) => p.id === nfProtocol) ?? NEUROFEEDBACK_PROTOCOLS[0],
    [nfProtocol]
  );

  const handleAnalyzeWithAi = async () => {
    setAiLoading(true);
    setAiError(null);
    setAppliedRecId(null);

    try {
      const resp = await fetch('/api/ai/recommend-filters', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sfreq,
          nChannels,
          sourceName,
          taskGoal,
          currentFilters: {
            lowHz: filterConfig.lowHz,
            highHz: filterConfig.highHz,
            notchHz: filterConfig.notchHz,
            icaEnabled,
            icaPreset,
          },
          sqi: sqiReport
            ? {
                aggregateSqi: sqiReport.aggregateSqi,
                goodCount: sqiReport.goodCount,
                warnCount: sqiReport.warnCount,
                badCount: sqiReport.badCount,
                activeFlags: sqiReport.activeFlags,
                maxLineNoiseRatio: sqiReport.maxLineNoiseRatio,
                maxEmgRatio: sqiReport.maxEmgRatio,
                maxBlinkKurtosis: sqiReport.maxBlinkKurtosis,
                badChannels: sqiReport.badChannels,
              }
            : {
                aggregateSqi: 85,
                goodCount: nChannels,
                warnCount: 0,
                badCount: 0,
                activeFlags: [],
                maxLineNoiseRatio: 0.05,
                maxEmgRatio: 0.2,
                maxBlinkKurtosis: 1.5,
                badChannels: [],
              },
          bandPowers: psdResult.bandPowersPct,
        }),
      });

      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || `Server returned HTTP ${resp.status}`);
      }

      setDiagnosisSummary(data.diagnosisSummary || null);
      setRecommendations(Array.isArray(data.recommendations) ? data.recommendations : []);
    } catch (err: unknown) {
      setAiError(err instanceof Error ? err.message : 'Unable to reach AI Filter Advisor.');
    } finally {
      setAiLoading(false);
    }
  };

  // Trigger AI re-tuning automatically when user clicks "AI Filter Re-Tune" from Drift Guard
  useEffect(() => {
    if (aiRetuneNonce > 0 && aiRetuneNonce !== lastRetuneNonceRef.current) {
      lastRetuneNonceRef.current = aiRetuneNonce;
      void handleAnalyzeWithAi();
    }
  }, [aiRetuneNonce]);

  // Optional gentle Web Audio API harmonic chime when Neurofeedback score enters target zone
  useEffect(() => {
    if (!audioCueEnabled || !driftStatus.inTargetZone) return;
    const now = performance.now();
    if (now - lastChimeTsRef.current < 1800) return;
    lastChimeTsRef.current = now;

    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      if (!audioCtxRef.current) audioCtxRef.current = new AudioCtx();
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') void ctx.resume();

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(528, ctx.currentTime);
      gain.gain.setValueAtTime(0.001, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.045, ctx.currentTime + 0.05);
      gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.36);
    } catch {
      // ignore autoplay audio restrictions
    }
  }, [audioCueEnabled, driftStatus.inTargetZone, driftStatus.neurofeedbackScore]);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
      }
    };
  }, []);

  // Draw SQI + Mu/Beta Non-Stationarity Session Trend Canvas
  useEffect(() => {
    if (activeTab !== 'neurofeedback') return;
    const canvas = driftCanvasRef.current;
    if (!canvas) return;
    const w = 300;
    const h = 112;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 26;
    const padR = 8;
    const padT = 10;
    const padB = 18;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const yOf = (val: number) => padT + ph - (Math.max(0, Math.min(100, val)) / 100) * ph;

    // Horizontal grid lines
    ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)';
    ctx.lineWidth = 1;
    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = isDark ? '#9AA0A6' : '#5F6368';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const v of [0, 50, 100]) {
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillText(String(v), padL - 4, y);
    }

    // SQI 70/100 Drift Guard Threshold line
    const y70 = yOf(70);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = 'rgba(234, 67, 53, 0.7)';
    ctx.beginPath();
    ctx.moveTo(padL, y70);
    ctx.lineTo(padL + pw, y70);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = '#EA4335';
    ctx.fillText('70', padL - 4, y70);

    const hist = driftStatus.history;
    if (hist.length >= 2) {
      // Non-Stationarity (%) amber line
      ctx.strokeStyle = isDark ? '#FBBF24' : '#D97706';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      hist.forEach((pt, idx) => {
        const x = padL + (idx / Math.max(1, hist.length - 1)) * pw;
        const y = yOf(pt.nonStationarityPct);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Aggregate SQI blue/green line
      ctx.strokeStyle = isDark ? '#34D399' : '#188038';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      hist.forEach((pt, idx) => {
        const x = padL + (idx / Math.max(1, hist.length - 1)) * pw;
        const y = yOf(pt.sqi);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Legend along bottom
    ctx.font = '500 9px "DM Sans", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = isDark ? '#34D399' : '#188038';
    ctx.fillText('● SQI', padL, h - 2);
    ctx.fillStyle = isDark ? '#FBBF24' : '#D97706';
    ctx.fillText('● μ/β Drift %', padL + 44, h - 2);
    ctx.fillStyle = '#EA4335';
    ctx.fillText('-- Guard (70)', padL + 118, h - 2);

    ctx.restore();
  }, [activeTab, driftStatus.history, isDark]);

  // Convert bipolar smoothedScore (-1 Right to +1 Left) to gauge width
  const clampedScore = Math.max(-1, Math.min(1, smoothedScore));
  const leftBarPct = clampedScore > 0 ? clampedScore * 50 : 0;
  const rightBarPct = clampedScore < 0 ? -clampedScore * 50 : 0;

  const sqiDots = useMemo(() => {
    if (!sqiReport) return [];
    return sqiReport.channels
      .map((ch) => {
        const pos = MONTAGE_2D_COORDS[ch.name];
        if (!pos) return null;
        return {
          name: ch.name,
          status: ch.status,
          x: 40 + pos[0] * 31,
          y: 40 - pos[1] * 31,
        };
      })
      .filter((d): d is NonNullable<typeof d> => d !== null);
  }, [sqiReport]);

  return (
    <aside className="flex w-[348px] shrink-0 flex-col overflow-hidden rounded-2xl border border-[#DADCE0] bg-white dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* 3-Tab Material 3 Segmented Header */}
      <div className="border-b border-[#E8EAED] p-2 dark:border-[#2D2E30]">
        <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#F1F3F4] p-0.5 dark:bg-[#131314]">
          <button
            type="button"
            onClick={() => onChangeTab('decoder')}
            className={`inline-flex items-center justify-center gap-1 whitespace-nowrap rounded-md py-1.5 text-[11.5px] font-medium transition-colors ${
              activeTab === 'decoder'
                ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
            }`}
          >
            <Brain className="h-3.5 w-3.5 shrink-0" />
            Decoder
          </button>
          <button
            type="button"
            onClick={() => onChangeTab('neurofeedback')}
            className={`inline-flex items-center justify-center gap-1 whitespace-nowrap rounded-md py-1.5 text-[11.5px] font-medium transition-colors ${
              activeTab === 'neurofeedback'
                ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
            }`}
          >
            <Activity className="h-3.5 w-3.5 shrink-0" />
            Drift &amp; NF
          </button>
          <button
            type="button"
            onClick={() => onChangeTab('ai_advisor')}
            className={`inline-flex items-center justify-center gap-1 whitespace-nowrap rounded-md py-1.5 text-[11.5px] font-medium transition-colors ${
              activeTab === 'ai_advisor'
                ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5 shrink-0" />
            AI Filter
          </button>
        </div>
      </div>

      {/* TAB 1: UNIVERSAL BRAIN DECODER + EA TRANSFER */}
      {activeTab === 'decoder' && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-3.5 py-3 text-xs">
          {/* Decoder Selector */}
          <div>
            <label className="mb-1 block text-[11px] font-medium text-[#5F6368] dark:text-[#9AA0A6]">
              Active BCI Decoder
            </label>
            <select
              value={decoderId}
              onChange={(e) => onChangeDecoder(e.target.value as DecoderModelId)}
              className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2.5 py-1.5 text-xs font-medium text-[#1F1F1F] focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
            >
              {DECODER_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <p className="mt-1 text-[11px] leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
              {activeDecoderMeta.architecture}
            </p>

            {/* Cross-Subject EA + 10-Trial Few-Shot Calibration Strip */}
            <div className="mt-2.5 flex items-center justify-between gap-2 rounded-xl bg-[#F8F9FA] px-2.5 py-2 dark:bg-[#131314]">
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  <Target className="h-3.5 w-3.5 shrink-0 text-[#1A73E8] dark:text-[#8AB4F8]" />
                  <span className="truncate">
                    {eaCalibration
                      ? `EA + Few-Shot (${eaCalibration.looAccuracyPct}% LOO)`
                      : 'EA Cross-Subject Transfer'}
                  </span>
                </div>
                <div className="mt-0.5 text-[10.5px] text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
                  {eaCalibration
                    ? `R⁻¹/² cond ${eaCalibration.eaConditionBefore} → ${eaCalibration.eaConditionAfter}`
                    : 'Zero-shot · Fit 10 trials in <60s'}
                </div>
              </div>
              <button
                type="button"
                onClick={onOpenCalibrationModal}
                className="shrink-0 whitespace-nowrap rounded-lg border border-[#DADCE0] bg-white px-2.5 py-1 text-[11px] font-medium text-[#1A73E8] transition-colors hover:bg-[#E8F0FE] dark:border-[#3C4043] dark:bg-[#1E1F20] dark:text-[#8AB4F8] dark:hover:bg-[#282A2C]"
              >
                {eaCalibration ? 'Recalibrate' : 'Calibrate'}
              </button>
            </div>

            {decoderId === 'local_ws_bridge' && !wsConnected && (
              <button
                type="button"
                onClick={onOpenBridgeTab}
                className="mt-2 w-full rounded-lg border border-[#1A73E8]/40 bg-[#E8F0FE] px-2.5 py-1.5 text-[11px] font-medium text-[#1A73E8] transition-colors hover:bg-[#D2E3FC] dark:border-[#8AB4F8]/40 dark:bg-[#8AB4F8]/10 dark:text-[#8AB4F8]"
              >
                Open Local Ollama &amp; UniversalBrain Setup →
              </button>
            )}
          </div>

          <hr className="my-3 border-[#E8EAED] dark:border-[#2D2E30]" />

          {/* Live Decoded State Readout */}
          <div>
            <div className="flex items-baseline justify-between">
              <span className="text-[11px] font-medium text-[#5F6368] dark:text-[#9AA0A6]">
                Decoded Neural State
                {prediction?.eaAligned && (
                  <span className="ml-1.5 font-semibold text-[#188038] dark:text-[#81C995]">
                    · EA Aligned
                  </span>
                )}
              </span>
              {prediction && (
                <span className="font-mono text-[11px] text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
                  {prediction.latencyMs.toFixed(1)} ms
                </span>
              )}
            </div>

            <div className="mt-1 flex items-baseline justify-between gap-2">
              <h2
                className={`font-['Plus_Jakarta_Sans'] text-xl font-bold tracking-tight ${
                  prediction?.artifactGated
                    ? 'text-[#EA4335]'
                    : prediction?.motorLabel === 'Left Fist'
                    ? 'text-[#188038] dark:text-[#34D399]'
                    : prediction?.motorLabel === 'Right Fist'
                    ? 'text-[#D97706] dark:text-[#FBBF24]'
                    : 'text-[#1F1F1F] dark:text-[#E3E3E3]'
                }`}
              >
                {prediction ? prediction.motorLabel : 'Initializing'}
              </h2>
              <span className="font-mono text-sm font-semibold text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
                {prediction ? `${Math.round(prediction.confidence * 100)}%` : '—'}
              </span>
            </div>

            <p className="mt-0.5 text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
              {prediction?.cognitiveState ?? 'Awaiting EEG window…'}
            </p>

            {prediction?.artifactGated && (
              <div className="mt-2 flex items-center gap-1.5 rounded-lg bg-[#FCE8E6] px-2.5 py-1.5 text-[11px] font-medium text-[#C5221F] dark:bg-[#EA4335]/15 dark:text-[#F28B82]">
                <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                <span>Output held due to ocular/rail artifact spike</span>
              </div>
            )}

            {/* Bipolar Contralateral Motor Imagery Gauge */}
            <div className="mt-3">
              <div className="mb-1 flex justify-between text-[10.5px] font-medium text-[#5F6368] dark:text-[#9AA0A6]">
                <span className="text-[#188038] dark:text-[#34D399]">Left Fist (C4)</span>
                <span>Rest</span>
                <span className="text-[#D97706] dark:text-[#FBBF24]">Right Fist (C3)</span>
              </div>
              <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-[#F1F3F4] dark:bg-[#131314]">
                <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[#DADCE0] dark:bg-[#3C4043]" />
                {leftBarPct > 0 && (
                  <div
                    className="absolute top-0 bottom-0 bg-[#10B981] transition-all duration-100"
                    style={{ right: '50%', width: `${leftBarPct}%` }}
                  />
                )}
                {rightBarPct > 0 && (
                  <div
                    className="absolute top-0 bottom-0 bg-[#F59E0B] transition-all duration-100"
                    style={{ left: '50%', width: `${rightBarPct}%` }}
                  />
                )}
              </div>

              {prediction && (
                <div className="mt-1.5 flex items-center justify-between font-mono text-[10.5px] text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
                  <span>
                    L {(prediction.probabilities['Left Fist'] * 100).toFixed(0)}% · 0{' '}
                    {(prediction.probabilities.Rest * 100).toFixed(0)}% · R{' '}
                    {(prediction.probabilities['Right Fist'] * 100).toFixed(0)}%
                  </span>
                  <span>
                    LI {prediction.lateralityIndex >= 0 ? '+' : ''}
                    {prediction.lateralityIndex.toFixed(2)}
                  </span>
                </div>
              )}
            </div>
          </div>

          <hr className="my-3 border-[#E8EAED] dark:border-[#2D2E30]" />

          {/* UniversalBrain Decoded Intent & Output Stream */}
          <div className="flex min-h-[120px] flex-1 flex-col">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                UniversalBrain Output Stream
              </span>
              {decodedLog.length > 0 && (
                <button
                  type="button"
                  onClick={onClearLog}
                  title="Clear output stream"
                  className="inline-flex items-center gap-1 text-[11px] text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]"
                >
                  <Trash2 className="h-3 w-3" />
                  Clear
                </button>
              )}
            </div>

            <div className="flex-1 space-y-2 overflow-y-auto rounded-xl bg-[#F8F9FA] p-2.5 dark:bg-[#131314]">
              {decodedLog.length === 0 ? (
                <p className="py-4 text-center text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
                  Press Play or connect Local Bridge to stream decoded neural outputs.
                </p>
              ) : (
                decodedLog.map((entry) => (
                  <div
                    key={entry.id}
                    className="border-b border-[#E8EAED] pb-2 last:border-b-0 last:pb-0 dark:border-[#2D2E30]"
                  >
                    <div className="flex items-center justify-between font-mono text-[10px] text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
                      <span>
                        {entry.wallTime} ·{' '}
                        <strong
                          className={
                            entry.motorLabel === 'Left Fist'
                              ? 'text-[#188038] dark:text-[#34D399]'
                              : entry.motorLabel === 'Right Fist'
                              ? 'text-[#D97706] dark:text-[#FBBF24]'
                              : 'text-[#1F1F1F] dark:text-[#E3E3E3]'
                          }
                        >
                          {entry.motorLabel}
                        </strong>
                      </span>
                      <span>{Math.round(entry.confidence * 100)}%</span>
                    </div>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[#1F1F1F] dark:text-[#E3E3E3]">
                      {entry.decodedText}
                    </p>
                  </div>
                ))
              )}
            </div>
          </div>

          <hr className="my-3 border-[#E8EAED] dark:border-[#2D2E30]" />

          {/* Compact 64-Channel SQI Mini-Cap HUD */}
          <div className="flex items-center gap-3">
            <svg
              viewBox="0 0 80 80"
              className="h-16 w-16 shrink-0"
              aria-label="Signal Quality Mini Cap"
            >
              <circle
                cx="40"
                cy="40"
                r="34"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.2"
                className="text-[#DADCE0] dark:text-[#3C4043]"
              />
              <path
                d="M 35 6 L 40 2 L 45 6"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.2"
                className="text-[#DADCE0] dark:text-[#3C4043]"
              />
              {sqiDots.map((dot) => (
                <circle
                  key={dot.name}
                  cx={dot.x}
                  cy={dot.y}
                  r={dot.status === 'BAD' ? 2.4 : 1.8}
                  fill={
                    dot.status === 'BAD'
                      ? '#EA4335'
                      : dot.status === 'WARN'
                      ? '#FBBC04'
                      : '#34A853'
                  }
                />
              ))}
            </svg>

            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex items-baseline justify-between">
                <span className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  Signal Quality
                </span>
                <span
                  className={`font-mono text-sm font-bold tabular-nums ${
                    sqiReport && sqiReport.aggregateSqi < 70
                      ? 'text-[#EA4335]'
                      : 'text-[#1F1F1F] dark:text-[#E3E3E3]'
                  }`}
                >
                  {sqiReport ? `${Math.round(sqiReport.aggregateSqi)}/100` : '—'}
                </span>
              </div>
              {sqiReport && (
                <>
                  <div className="flex items-center gap-2 font-mono text-[10.5px] tabular-nums">
                    <span className="text-[#188038] dark:text-[#81C995]">
                      {sqiReport.goodCount} Good
                    </span>
                    <span className="text-[#D97706] dark:text-[#FDD663]">
                      {sqiReport.warnCount} Warn
                    </span>
                    <span className="text-[#C5221F] dark:text-[#F28B82]">
                      {sqiReport.badCount} Bad
                    </span>
                  </div>
                  <p className="truncate text-[10.5px] text-[#5F6368] dark:text-[#9AA0A6]">
                    Flags: {sqiReport.activeFlags.length > 0 ? sqiReport.activeFlags.join(', ') : 'Clean'}
                  </p>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: ADAPTIVE CLOSED-LOOP NEUROFEEDBACK & SESSION DRIFT GUARD */}
      {activeTab === 'neurofeedback' && (
        <div className="flex min-h-0 flex-1 flex-col space-y-4 overflow-y-auto px-3.5 py-3 text-xs">
          {/* Closed-Loop Neurofeedback Protocol */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                Closed-Loop Neurofeedback
              </h3>
              <button
                type="button"
                onClick={() => setAudioCueEnabled((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  audioCueEnabled
                    ? 'bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#8AB4F8]/15 dark:text-[#8AB4F8]'
                    : 'text-[#5F6368] hover:bg-[#F1F3F4] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C]'
                }`}
              >
                {audioCueEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
                {audioCueEnabled ? 'Tone On' : 'Tone Off'}
              </button>
            </div>

            <select
              value={nfProtocol}
              onChange={(e) => onChangeNfProtocol(e.target.value as NeurofeedbackProtocolId)}
              className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2.5 py-1.5 text-xs font-medium text-[#1F1F1F] focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3]"
            >
              {NEUROFEEDBACK_PROTOCOLS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
            <p className="text-[11px] leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
              {activeProtocolMeta.targetDescription}
            </p>

            {/* Neurofeedback Score Meter */}
            <div className="rounded-xl bg-[#F8F9FA] p-3 dark:bg-[#131314]">
              <div className="flex items-baseline justify-between">
                <div>
                  <span className="text-[10.5px] text-[#5F6368] dark:text-[#9AA0A6]">
                    Live Reward Score
                  </span>
                  <div className="flex items-baseline gap-2">
                    <span
                      className={`font-['Plus_Jakarta_Sans'] text-2xl font-bold tabular-nums ${
                        driftStatus.inTargetZone
                          ? 'text-[#188038] dark:text-[#34D399]'
                          : 'text-[#1F1F1F] dark:text-[#E3E3E3]'
                      }`}
                    >
                      {driftStatus.neurofeedbackScore}
                    </span>
                    <span className="font-mono text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
                      / 100
                    </span>
                  </div>
                </div>
                <div className="text-right font-mono tabular-nums">
                  <div className="text-[10.5px] text-[#5F6368] dark:text-[#9AA0A6]">
                    Target Streak
                  </div>
                  <div className="text-sm font-semibold text-[#1A73E8] dark:text-[#8AB4F8]">
                    {driftStatus.targetStreakSec.toFixed(1)}s
                  </div>
                </div>
              </div>

              <div className="relative mt-2.5 h-3 w-full overflow-hidden rounded-full bg-[#E8EAED] dark:bg-[#282A2C]">
                <div
                  className={`h-full transition-all duration-150 ${
                    driftStatus.inTargetZone ? 'bg-[#10B981]' : 'bg-[#1A73E8] dark:bg-[#8AB4F8]'
                  }`}
                  style={{ width: `${driftStatus.neurofeedbackScore}%` }}
                />
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-[#EA4335]"
                  style={{ left: `${nfThreshold}%` }}
                  title={`Target threshold: ${nfThreshold}`}
                />
              </div>

              <div className="mt-2.5">
                <div className="mb-1 flex justify-between text-[10.5px]">
                  <span className="text-[#5F6368] dark:text-[#9AA0A6]">Target Threshold</span>
                  <span className="font-mono text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
                    {nfThreshold}
                  </span>
                </div>
                <input
                  type="range"
                  min={25}
                  max={90}
                  step={1}
                  value={nfThreshold}
                  onChange={(e) => onChangeNfThreshold(Number(e.target.value))}
                  className="m3-slider w-full"
                />
              </div>
            </div>
          </section>

          <hr className="border-[#E8EAED] dark:border-[#2D2E30]" />

          {/* Session Drift Guard */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                Session Drift Guard
              </h3>
              <button
                type="button"
                onClick={onResetDriftBaseline}
                className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
              >
                <RefreshCw className="h-3 w-3" />
                Reset Baseline
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2 rounded-xl bg-[#F8F9FA] p-2.5 font-mono text-[10.5px] tabular-nums dark:bg-[#131314]">
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">Live SQI</div>
                <div
                  className={`font-semibold ${
                    driftStatus.sqiAlertActive
                      ? 'text-[#EA4335]'
                      : 'text-[#188038] dark:text-[#81C995]'
                  }`}
                >
                  {Math.round(driftStatus.currentSqi)}/100
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">RMS Drift</div>
                <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  {driftStatus.electrodeDriftPct}%
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">μ/β Shift</div>
                <div
                  className={`font-semibold ${
                    driftStatus.nonStationarityPct >= 38
                      ? 'text-[#D97706] dark:text-[#FBBF24]'
                      : 'text-[#1F1F1F] dark:text-[#E3E3E3]'
                  }`}
                >
                  {driftStatus.nonStationarityPct}%
                </div>
              </div>
            </div>

            {/* Session SQI + Drift Sparkline Canvas */}
            <div className="overflow-hidden rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-2 dark:border-[#2D2E30] dark:bg-[#131314]">
              <canvas
                ref={driftCanvasRef}
                className="block h-[112px] w-full"
                aria-label="Session SQI and Mu/Beta Drift History"
              />
            </div>

            {/* Auto-Refit FastICA Toggle */}
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-[#E8EAED] px-3 py-2 dark:border-[#2D2E30]">
              <span className="text-[11px] font-medium text-[#1F1F1F] dark:text-[#E3E3E3]">
                Auto-refit FastICA if SQI &lt; 70
              </span>
              <input
                type="checkbox"
                checked={autoRefitIcaOnLowSqi}
                onChange={(e) => onToggleAutoRefitIca(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#1A73E8] dark:accent-[#8AB4F8]"
              />
            </label>

            {/* Drift Alert & Instant Recovery Actions */}
            {driftStatus.alertMessage ? (
              <div className="rounded-xl border border-[#EA4335]/35 bg-[#FCE8E6] p-3 text-[11px] text-[#C5221F] dark:bg-[#EA4335]/15 dark:text-[#F28B82]">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{driftStatus.alertMessage}</span>
                </div>
              </div>
            ) : (
              <p className="text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
                Impedance &amp; mu/beta baseline stable. Drift Guard monitors continuously for SQI
                drops below 70/100.
              </p>
            )}

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={onManualRefitIca}
                className="rounded-lg border border-[#DADCE0] bg-white px-2.5 py-1.5 text-[11px] font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
              >
                Refit FastICA
              </button>
              <button
                type="button"
                onClick={onTriggerAiRetune}
                className="rounded-lg bg-[#1A73E8] px-2.5 py-1.5 text-[11px] font-medium text-white transition-colors hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
              >
                AI Filter Re-Tune
              </button>
            </div>
          </section>
        </div>
      )}

      {/* TAB 3: GEMINI AI FILTER ADVISOR */}
      {activeTab === 'ai_advisor' && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-3.5 py-3 text-xs">
          <div className="space-y-2.5">
            <p className="text-[11.5px] leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
              Inspects live SQI metrics, 60 Hz powerline ratio, EMG power, blink kurtosis, and PSD
              band balance to recommend optimal Butterworth + FastICA filter pipelines.
            </p>

            {/* Live Signal Snapshot */}
            <div className="grid grid-cols-3 gap-2 rounded-xl bg-[#F8F9FA] p-2.5 font-mono text-[10.5px] tabular-nums dark:bg-[#131314]">
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">60Hz Line</div>
                <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  {sqiReport ? `${(sqiReport.maxLineNoiseRatio * 100).toFixed(1)}%` : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">EMG Ratio</div>
                <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  {sqiReport ? sqiReport.maxEmgRatio.toFixed(2) : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">Blink Kurt.</div>
                <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                  {sqiReport ? sqiReport.maxBlinkKurtosis.toFixed(1) : '—'}
                </div>
              </div>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-[#5F6368] dark:text-[#9AA0A6]">
                Decoding Objective
              </label>
              <select
                value={taskGoal}
                onChange={(e) => setTaskGoal(e.target.value)}
                className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2.5 py-1.5 text-xs text-[#1F1F1F] focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
              >
                {TASK_GOALS.map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              disabled={aiLoading}
              onClick={handleAnalyzeWithAi}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#1A73E8] px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-[#1765CC] disabled:opacity-60 dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
            >
              {aiLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Analyzing EEG Telemetry…
                </>
              ) : (
                <>
                  <Sparkles className="h-3.5 w-3.5" />
                  Analyze Signal &amp; Recommend Filters
                </>
              )}
            </button>

            {aiError && (
              <div className="flex items-start gap-2 rounded-xl border border-[#EA4335]/35 bg-[#FCE8E6] p-2.5 text-[11px] text-[#C5221F] dark:bg-[#EA4335]/15 dark:text-[#F28B82]">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{aiError}</span>
              </div>
            )}

            {diagnosisSummary && (
              <div className="rounded-xl bg-[#E8F0FE]/70 p-2.5 text-[11.5px] leading-relaxed text-[#1F1F1F] dark:bg-[#8AB4F8]/10 dark:text-[#E3E3E3]">
                <div className="mb-0.5 text-[10.5px] font-semibold text-[#1A73E8] uppercase dark:text-[#8AB4F8]">
                  Signal Diagnosis
                </div>
                {diagnosisSummary}
              </div>
            )}
          </div>

          {/* Recommendations List */}
          <div className="mt-3 space-y-2.5">
            {recommendations.map((rec, idx) => {
              const isPreviewing = previewFilterId === rec.id;
              const isApplied = appliedRecId === rec.id;
              return (
                <div
                  key={rec.id}
                  className="rounded-xl border border-[#DADCE0] bg-[#F8F9FA] p-3 dark:border-[#3C4043] dark:bg-[#131314]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                        {idx + 1}. {rec.title}
                      </div>
                      <div className="mt-0.5 font-mono text-[10.5px] text-[#1A73E8] tabular-nums dark:text-[#8AB4F8]">
                        {rec.lowHz}–{rec.highHz} Hz · Notch {rec.notchHz} Hz ·{' '}
                        {rec.icaEnabled ? rec.icaPreset.split('(')[0].trim() : 'ICA Off'}
                      </div>
                    </div>
                    <span className="shrink-0 font-mono text-[11px] font-semibold text-[#188038] tabular-nums dark:text-[#81C995]">
                      +{rec.expectedSnrGainDb.toFixed(1)} dB
                    </span>
                  </div>

                  <p className="mt-1.5 text-[11px] leading-relaxed text-[#1F1F1F]/90 dark:text-[#E3E3E3]/90">
                    {rec.rationale}
                  </p>
                  <p className="mt-1 text-[10.5px] text-[#5F6368] dark:text-[#9AA0A6]">
                    Trade-off: {rec.tradeoff}
                  </p>

                  <div className="mt-2.5 flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onTogglePreviewFilter(isPreviewing ? null : rec)}
                      className={`inline-flex flex-1 items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[11px] font-medium transition-colors ${
                        isPreviewing
                          ? 'border-[#188038] bg-[#E6F4EA] text-[#188038] dark:border-[#34D399] dark:bg-[#34D399]/15 dark:text-[#34D399]'
                          : 'border-[#DADCE0] bg-white text-[#1F1F1F] hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:bg-[#1E1F20] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]'
                      }`}
                    >
                      <Eye className="h-3 w-3" />
                      {isPreviewing ? 'Previewing PSD' : 'Preview on PSD'}
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        onApplyRecommendation(rec);
                        setAppliedRecId(rec.id);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-[#1A73E8] px-2 py-1.5 text-[11px] font-medium text-white transition-colors hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
                    >
                      {isApplied ? (
                        <>
                          <Check className="h-3 w-3" />
                          Applied
                        </>
                      ) : (
                        'Apply Filter'
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
};
