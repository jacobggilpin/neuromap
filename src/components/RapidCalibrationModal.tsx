import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Play, RotateCcw, Sparkles, X, Zap } from 'lucide-react';
import {
  CalibrationClass,
  EaCalibrationModel,
  fitEaCalibrationModel,
  GUIDED_10_TRIAL_SEQUENCE,
  resolveRoiChannels,
} from '../core/eaCalibration';

interface RapidCalibrationModalProps {
  open: boolean;
  onClose: () => void;
  channelNames: string[];
  sfreq: number;
  hasRecordingEvents: boolean;
  currentModel: EaCalibrationModel | null;
  getLiveWindow: () => Float32Array[];
  onRunInstantOpenLoop: () => EaCalibrationModel | null;
  onApplyModel: (model: EaCalibrationModel | null) => void;
}

const TRIAL_DURATION_MS = 4000; // 10 trials x 4s = 40s guided rapid calibration

export const RapidCalibrationModal: React.FC<RapidCalibrationModalProps> = ({
  open,
  onClose,
  channelNames,
  sfreq,
  hasRecordingEvents,
  currentModel,
  getLiveWindow,
  onRunInstantOpenLoop,
  onApplyModel,
}) => {
  const [running, setRunning] = useState(false);
  const [trialIndex, setTrialIndex] = useState(0);
  const [trialProgress, setTrialProgress] = useState(0);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const collectedRef = useRef<Array<{ label: CalibrationClass; roiWindow: Float32Array[] }>>([]);

  useEffect(() => {
    if (!open) {
      setRunning(false);
      setTrialIndex(0);
      setTrialProgress(0);
    }
  }, [open]);

  // Live 10-trial guided capture timer
  useEffect(() => {
    if (!running || !open) return;

    const { names, indices } = resolveRoiChannels(channelNames);
    if (indices.length < 2) {
      setStatusMessage('At least 2 EEG channels are required for Euclidean Alignment.');
      setRunning(false);
      return;
    }

    const startTime = performance.now();
    const interval = window.setInterval(() => {
      const elapsed = performance.now() - startTime;
      const pct = Math.min(100, (elapsed / TRIAL_DURATION_MS) * 100);
      setTrialProgress(pct);

      if (elapsed >= TRIAL_DURATION_MS) {
        window.clearInterval(interval);
        const fullWin = getLiveWindow();
        const roiWindow = indices.map((idx) =>
          idx < fullWin.length ? new Float32Array(fullWin[idx]) : new Float32Array(64)
        );
        const label = GUIDED_10_TRIAL_SEQUENCE[trialIndex];
        collectedRef.current.push({ label, roiWindow });

        if (trialIndex + 1 >= GUIDED_10_TRIAL_SEQUENCE.length) {
          const fitted = fitEaCalibrationModel({
            trials: collectedRef.current,
            roiChannelNames: names,
            roiChannelIndices: indices,
            sfreq,
            mode: 'guided_live',
          });
          onApplyModel(fitted);
          setStatusMessage(
            `Calibrated across 10 live trials · LOO accuracy ${fitted.looAccuracyPct}% · EA condition ${fitted.eaConditionBefore} → ${fitted.eaConditionAfter}`
          );
          setRunning(false);
          setTrialIndex(0);
          setTrialProgress(0);
        } else {
          setTrialIndex((idx) => idx + 1);
          setTrialProgress(0);
        }
      }
    }, 60);

    return () => window.clearInterval(interval);
  }, [running, open, trialIndex, channelNames, sfreq, getLiveWindow, onApplyModel]);

  if (!open) return null;

  const activeCue = GUIDED_10_TRIAL_SEQUENCE[trialIndex] ?? 'Rest';
  const { names: roiNames } = resolveRoiChannels(channelNames);

  const handleStartGuided = () => {
    collectedRef.current = [];
    setStatusMessage(null);
    setTrialIndex(0);
    setTrialProgress(0);
    setRunning(true);
  };

  const handleInstantOpenLoop = () => {
    setRunning(false);
    const model = onRunInstantOpenLoop();
    if (!model) {
      setStatusMessage(
        'No T0/T1/T2 cue events found in this file. Use the 40-second guided live calibration below instead.'
      );
      return;
    }
    onApplyModel(model);
    setStatusMessage(
      `Instant EA + 10-trial head fitted from file events · LOO accuracy ${model.looAccuracyPct}%`
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label="Cross-Subject Euclidean Alignment & Few-Shot Calibration"
    >
      <div className="w-full max-w-xl overflow-hidden rounded-2xl border border-[#DADCE0] bg-white shadow-2xl dark:border-[#3C4043] dark:bg-[#1E1F20]">
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-[#E8EAED] px-5 py-3.5 dark:border-[#2D2E30]">
          <div>
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-bold text-[#1F1F1F] dark:text-[#E3E3E3]">
              Euclidean Alignment &amp; 10-Trial Few-Shot Calibration
            </h2>
            <p className="mt-0.5 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
              Whitens spatial covariance (R⁻¹/²) and fits a lightweight 3-class head in under 60
              seconds.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5 text-xs">
          {/* Active Calibration Summary */}
          {currentModel && (
            <div className="rounded-xl border border-[#188038]/30 bg-[#E6F4EA]/70 p-3.5 dark:border-[#34D399]/30 dark:bg-[#34D399]/10">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-[#137333] dark:text-[#34D399]">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>
                    EA Whitening + Few-Shot Head Active ({currentModel.trialCount} trials)
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    onApplyModel(null);
                    setStatusMessage('Cleared EA calibration. Reverted to zero-shot decoder.');
                  }}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[#5F6368] hover:bg-black/5 dark:text-[#9AA0A6] dark:hover:bg-white/10"
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset
                </button>
              </div>
              <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
                <div>
                  <span className="text-[#5F6368] dark:text-[#9AA0A6]">LOO Accuracy</span>
                  <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    {currentModel.looAccuracyPct}%
                  </div>
                </div>
                <div>
                  <span className="text-[#5F6368] dark:text-[#9AA0A6]">Cov. Condition</span>
                  <div className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    {currentModel.eaConditionBefore} → {currentModel.eaConditionAfter}
                  </div>
                </div>
                <div>
                  <span className="text-[#5F6368] dark:text-[#9AA0A6]">ROI Channels</span>
                  <div className="truncate font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    {currentModel.roiChannelNames.join(', ')}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Live Guided Trial Stage */}
          {running ? (
            <div className="rounded-xl border border-[#1A73E8]/35 bg-[#F8F9FA] p-5 text-center dark:border-[#8AB4F8]/35 dark:bg-[#131314]">
              <div className="font-mono text-[11px] font-semibold text-[#5F6368] uppercase tabular-nums dark:text-[#9AA0A6]">
                Trial {trialIndex + 1} of {GUIDED_10_TRIAL_SEQUENCE.length}
              </div>
              <div
                className={`mt-2 font-['Plus_Jakarta_Sans'] text-3xl font-bold tracking-tight ${
                  activeCue === 'Left Fist'
                    ? 'text-[#188038] dark:text-[#34D399]'
                    : activeCue === 'Right Fist'
                    ? 'text-[#D97706] dark:text-[#FBBF24]'
                    : 'text-[#1A73E8] dark:text-[#8AB4F8]'
                }`}
              >
                {activeCue === 'Left Fist'
                  ? 'Imagine Left Fist'
                  : activeCue === 'Right Fist'
                  ? 'Imagine Right Fist'
                  : 'Relax · Eyes Open'}
              </div>
              <p className="mt-1 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
                Hold steady mental imagery while Neuromap samples {roiNames.length} sensorimotor
                channels…
              </p>

              <div className="mx-auto mt-4 h-2 max-w-sm overflow-hidden rounded-full bg-[#DADCE0] dark:bg-[#282A2C]">
                <div
                  className="h-full bg-[#1A73E8] transition-all duration-75 dark:bg-[#8AB4F8]"
                  style={{ width: `${trialProgress}%` }}
                />
              </div>

              <button
                type="button"
                onClick={() => setRunning(false)}
                className="mt-4 rounded-lg border border-[#DADCE0] px-3 py-1.5 text-xs font-medium text-[#5F6368] hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C]"
              >
                Cancel Calibration
              </button>
            </div>
          ) : (
            <div className="grid gap-3 sm:grid-cols-2">
              {/* Option A: Instant Open-Loop Calibration */}
              <div className="flex flex-col justify-between rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-4 dark:border-[#2D2E30] dark:bg-[#131314]">
                <div>
                  <div className="flex items-center gap-1.5 font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    <Zap className="h-4 w-4 text-[#1A73E8] dark:text-[#8AB4F8]" />
                    Instant Open-Loop Fit
                  </div>
                  <p className="mt-1.5 leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                    Extracts 10 balanced T0/T1/T2 cue epochs from the loaded recording to fit the
                    EA whitening matrix and few-shot head immediately.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={!hasRecordingEvents}
                  onClick={handleInstantOpenLoop}
                  className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[#1A73E8] px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-[#1765CC] disabled:opacity-50 dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Fit from Recording Events
                </button>
              </div>

              {/* Option B: 40-Second Live Cued Calibration */}
              <div className="flex flex-col justify-between rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-4 dark:border-[#2D2E30] dark:bg-[#131314]">
                <div>
                  <div className="flex items-center gap-1.5 font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    <Play className="h-4 w-4 text-[#188038] dark:text-[#34D399]" />
                    Live 10-Trial Guided (40s)
                  </div>
                  <p className="mt-1.5 leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                    Follow 10 short visual cues on your live EEG headset or stream to align your
                    session covariance and adapt the decoder head.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleStartGuided}
                  className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-[#DADCE0] bg-white px-3 py-2 text-xs font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:bg-[#1E1F20] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
                >
                  <Play className="h-3.5 w-3.5" />
                  Start 40s Guided Trials
                </button>
              </div>
            </div>
          )}

          {statusMessage && (
            <p className="rounded-lg bg-[#F1F3F4] px-3 py-2 text-[11.5px] text-[#1F1F1F] dark:bg-[#282A2C] dark:text-[#E3E3E3]">
              {statusMessage}
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
