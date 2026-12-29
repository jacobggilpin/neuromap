import React from 'react';
import { ArrowRight, Award, Compass, Sparkles } from 'lucide-react';
import { EEGMMIDB_LEADERBOARD } from '../core/config';

interface BenchmarksViewProps {
  onReturnToWorkstation: () => void;
}

const COMPETITIVE_MATRIX = [
  {
    system: 'Neuromap (This Workstation)',
    focus: 'Unified Open + Closed Loop BCI & UniversalBrain Studio',
    viz: 'Interactive 2D Topomap + 3D Cortex (Voltage / sLORETA / Haufe) + Real-time PSD',
    decoding: 'Riemannian TS, CSP+LDA, FBCSP + Meta UniversalBrain + Local Ollama Bridge',
    aiConditioning: 'Gemini AI Filter Advisor with PSD Before/After preview & 1-click FastICA',
  },
  {
    system: 'OpenBCI GUI',
    focus: 'Consumer & Lab Live Hardware Acquisition',
    viz: 'Time series, FFT, 2D Head Plot, Band Power widgets',
    decoding: 'Basic focus/band-power thresholds; external LSL needed for ML decoders',
    aiConditioning: 'Manual notch & bandpass dropdowns; no AI filter recommendation',
  },
  {
    system: 'MNE-Python + BrainDecode',
    focus: 'Offline Academic Scripting & Deep Learning',
    viz: 'Matplotlib / PyVista scripts (non-unified desktop windows)',
    decoding: 'Deep4Net, EEGNet, ShallowFBCSPNet (Python notebook workflow)',
    aiConditioning: 'Manual ICA / Autoreject scripts; high coding barrier for clinicians',
  },
  {
    system: 'EEGLAB / BCILAB',
    focus: 'MATLAB Neurophysiology & ICA Research',
    viz: 'Classic 2D ERP / ERSP / scalp maps (MATLAB GUI)',
    decoding: 'CSP, SpecCSP, Riemannian pipelines via BCILAB plugin',
    aiConditioning: 'ICLabel automatic IC classification; requires MATLAB license',
  },
  {
    system: 'Meta FAIR Universal Brain & Brain2Qwerty',
    focus: 'Foundation Neural Models (113k+ hrs EEG/MEG/fMRI)',
    viz: 'Research PyTorch checkpoints (`universal-brain`), no interactive GUI',
    decoding: 'Cross-subject embeddings aligned to Llama-3.2 text, w2v-BERT speech, DINOv2',
    aiConditioning: 'Standardized processor preprocessing; pairs directly with Neuromap Local Bridge',
  },
];

const OUTSIDE_THE_BOX_ROADMAP = [
  {
    title: 'Zero-Calibration Cross-Subject UniversalBrain Transfer',
    status: 'Live in Workstation',
    detail:
      'Combines Euclidean Alignment (R⁻¹/²) covariance whitening with a 10-trial few-shot classifier head (instant open-loop event fit or 40-second guided live trials) in both the browser decoder and local Python UniversalBrain bridge.',
  },
  {
    title: 'Adaptive Closed-Loop Neurofeedback & Drift Guard',
    status: 'Live in Workstation',
    detail:
      'Tracks electrode RMS drift and mu/beta baseline non-stationarity across the session, runs Motor ERD / Alpha Calm / SMR Focus reward protocols, and prompts automatic FastICA refitting or Gemini AI filter re-tuning whenever SQI drops below 70/100.',
  },
  {
    title: 'Multimodal Sensor Fusion (EEG + EOG + EMG + PPG)',
    status: 'Optional Future',
    detail:
      'Route auxiliary ocular and jaw EMG channels from BrainFlow/LSL directly into artifact gating and foundation model context windows.',
  },
  {
    title: 'Continuous Semantic Thought-to-Action Macros',
    status: 'Optional Future',
    detail:
      'Pair sustained neural states with local constrained grammars for accessibility macros or external device commands.',
  },
];

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ onReturnToWorkstation }) => {
  return (
    <div className="flex-1 overflow-y-auto px-6 py-6">
      <div className="mx-auto max-w-5xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-bold tracking-tight text-[#1F1F1F] dark:text-[#E3E3E3]">
              Benchmarks &amp; EEG System Research
            </h1>
            <p className="mt-1 max-w-2xl text-sm text-[#5F6368] dark:text-[#9AA0A6]">
              Verified 10-subject PhysioNet EEGMMIDB run-wise cross-validation results from your
              Neuromap repository alongside competitive architecture research and next-horizon
              recommendations.
            </p>
          </div>
          <button
            type="button"
            onClick={onReturnToWorkstation}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DADCE0] bg-white px-3.5 py-2 text-xs font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:bg-[#1E1F20] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
          >
            Back to Workstation
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* 1. Verified 10-Subject PhysioNet Leaderboard */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="mb-3 flex items-center gap-2">
            <Award className="h-4 w-4 text-[#1A73E8] dark:text-[#8AB4F8]" />
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              PhysioNet EEGMMIDB 10-Subject Decoder Leaderboard (Leakage-Free Run-Wise CV)
            </h2>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#E8EAED] text-[11px] font-semibold text-[#5F6368] uppercase dark:border-[#2D2E30] dark:text-[#9AA0A6]">
                  <th className="py-2 pr-4">Decoder</th>
                  <th className="px-3 py-2 text-right">Mean Accuracy</th>
                  <th className="px-3 py-2 text-right">ITR (bits/min)</th>
                  <th className="px-3 py-2 text-right">Cohen&apos;s κ</th>
                  <th className="px-3 py-2 text-right">Brier Score</th>
                  <th className="py-2 pl-3 text-right">Med. Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8EAED] font-mono tabular-nums dark:divide-[#2D2E30]">
                {EEGMMIDB_LEADERBOARD.map((row, idx) => (
                  <tr key={row.decoderId} className="hover:bg-[#F8F9FA] dark:hover:bg-[#282A2C]/40">
                    <td className="py-2.5 pr-4 font-sans font-medium text-[#1F1F1F] dark:text-[#E3E3E3]">
                      {row.name}
                      {idx === 0 && (
                        <span className="ml-2 text-[10.5px] font-semibold text-[#188038] dark:text-[#81C995]">
                          · Top Calibrated
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                      {row.meanAccPct.toFixed(2)}% ± {row.stdAccPct.toFixed(1)}%
                    </td>
                    <td className="px-3 py-2.5 text-right text-[#5F6368] dark:text-[#9AA0A6]">
                      {row.meanItr.toFixed(2)}
                    </td>
                    <td className="px-3 py-2.5 text-right text-[#5F6368] dark:text-[#9AA0A6]">
                      {row.meanKappa.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 text-right text-[#5F6368] dark:text-[#9AA0A6]">
                      {row.meanBrier.toFixed(3)}
                    </td>
                    <td className="py-2.5 pl-3 text-right text-[#1A73E8] dark:text-[#8AB4F8]">
                      {row.medLatencyMs.toFixed(2)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Per-Subject Accuracy Matrix (S001–S010) */}
          <div className="mt-5">
            <h3 className="mb-2 text-xs font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              Per-Subject Accuracy Breakdown (S001–S010)
            </h3>
            <div className="overflow-x-auto">
              <div className="grid min-w-[600px] grid-cols-[180px_repeat(10,1fr)] gap-1 text-center font-mono text-[10.5px] tabular-nums">
                <div className="text-left text-[#5F6368] dark:text-[#9AA0A6]">Model</div>
                {Array.from({ length: 10 }, (_, i) => (
                  <div key={i} className="text-[#5F6368] dark:text-[#9AA0A6]">
                    S{String(i + 1).padStart(3, '0')}
                  </div>
                ))}
                {EEGMMIDB_LEADERBOARD.map((row) => (
                  <React.Fragment key={row.decoderId}>
                    <div className="truncate py-1.5 text-left font-sans text-xs text-[#1F1F1F] dark:text-[#E3E3E3]">
                      {row.name}
                    </div>
                    {row.subjectAccs.map((acc, sIdx) => {
                      const high = acc >= 75;
                      const mid = acc >= 60 && acc < 75;
                      return (
                        <div
                          key={sIdx}
                          className={`rounded-md py-1.5 font-medium ${
                            high
                              ? 'bg-[#E6F4EA] text-[#137333] dark:bg-[#34D399]/20 dark:text-[#34D399]'
                              : mid
                              ? 'bg-[#E8F0FE] text-[#1967D2] dark:bg-[#8AB4F8]/15 dark:text-[#8AB4F8]'
                              : 'bg-[#F1F3F4] text-[#5F6368] dark:bg-[#282A2C] dark:text-[#9AA0A6]'
                          }`}
                        >
                          {acc.toFixed(0)}%
                        </div>
                      );
                    })}
                  </React.Fragment>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 2. Competitive EEG & BCI Systems Research */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="mb-3 flex items-center gap-2">
            <Compass className="h-4 w-4 text-[#1A73E8] dark:text-[#8AB4F8]" />
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              Competitive Landscape Research (EEG Visualization &amp; Decoding Platforms)
            </h2>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#E8EAED] text-[11px] font-semibold text-[#5F6368] uppercase dark:border-[#2D2E30] dark:text-[#9AA0A6]">
                  <th className="py-2 pr-3">Platform</th>
                  <th className="px-3 py-2">Visualization</th>
                  <th className="px-3 py-2">Decoding Engine</th>
                  <th className="py-2 pl-3">AI Conditioning</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8EAED] dark:divide-[#2D2E30]">
                {COMPETITIVE_MATRIX.map((item, idx) => (
                  <tr
                    key={item.system}
                    className={idx === 0 ? 'bg-[#E8F0FE]/35 dark:bg-[#8AB4F8]/5' : ''}
                  >
                    <td className="py-3 pr-3 align-top font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                      <div>{item.system}</div>
                      <div className="mt-0.5 text-[11px] font-normal text-[#5F6368] dark:text-[#9AA0A6]">
                        {item.focus}
                      </div>
                    </td>
                    <td className="px-3 py-3 align-top leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                      {item.viz}
                    </td>
                    <td className="px-3 py-3 align-top leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                      {item.decoding}
                    </td>
                    <td className="py-3 pl-3 align-top leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                      {item.aiConditioning}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* 3. Outside-the-Box Architectural Recommendations */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="mb-3 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#1A73E8] dark:text-[#8AB4F8]" />
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              Recommended High-Impact Expansions
            </h2>
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {OUTSIDE_THE_BOX_ROADMAP.map((item) => (
              <div
                key={item.title}
                className="rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-4 dark:border-[#2D2E30] dark:bg-[#131314]"
              >
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-xs font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                    {item.title}
                  </h3>
                  <span
                    className={`shrink-0 text-[10.5px] font-semibold ${
                      item.status === 'Live in Workstation'
                        ? 'text-[#188038] dark:text-[#81C995]'
                        : 'text-[#5F6368] dark:text-[#9AA0A6]'
                    }`}
                  >
                    {item.status}
                  </span>
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-[#5F6368] dark:text-[#9AA0A6]">
                  {item.detail}
                </p>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};
