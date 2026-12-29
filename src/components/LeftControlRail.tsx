import React, { useEffect, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  FileJson,
  Radio,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import { ICA_PRESETS, IcaPreset } from '../core/config';
import { DspFilterConfig } from '../core/dspAndFft';

export type LoopMode = 'open_loop' | 'closed_loop_sim' | 'closed_loop_ws';

interface LeftControlRailProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  loopMode: LoopMode;
  onChangeLoopMode: (mode: LoopMode) => void;
  sourceName: string;
  sfreq: number;
  nChannels: number;
  wsConnected: boolean;
  onOpenBridgeTab: () => void;
  onTriggerFileOpen: () => void;
  onLoadPhysioNet: () => void;
  gainUv: number;
  onChangeGainUv: (v: number) => void;
  windowSec: number;
  onChangeWindowSec: (v: number) => void;
  vmaxUv: number;
  onChangeVmaxUv: (v: number) => void;
  filterConfig: DspFilterConfig;
  onApplyFilterConfig: (cfg: DspFilterConfig) => void;
  showRawOverlay: boolean;
  onToggleRawOverlay: (val: boolean) => void;
  icaEnabled: boolean;
  onToggleIca: (val: boolean) => void;
  icaPreset: IcaPreset;
  onChangeIcaPreset: (preset: IcaPreset) => void;
  artifactGating: boolean;
  onToggleArtifactGating: (val: boolean) => void;
  onExportCsv: () => void;
  onExportBids: () => void;
}

export const LeftControlRail: React.FC<LeftControlRailProps> = ({
  collapsed,
  onToggleCollapse,
  loopMode,
  onChangeLoopMode,
  sourceName,
  sfreq,
  nChannels,
  wsConnected,
  onOpenBridgeTab,
  onTriggerFileOpen,
  onLoadPhysioNet,
  gainUv,
  onChangeGainUv,
  windowSec,
  onChangeWindowSec,
  vmaxUv,
  onChangeVmaxUv,
  filterConfig,
  onApplyFilterConfig,
  showRawOverlay,
  onToggleRawOverlay,
  icaEnabled,
  onToggleIca,
  icaPreset,
  onChangeIcaPreset,
  artifactGating,
  onToggleArtifactGating,
  onExportCsv,
  onExportBids,
}) => {
  const [lowDraft, setLowDraft] = useState(String(filterConfig.lowHz));
  const [highDraft, setHighDraft] = useState(String(filterConfig.highHz));
  const [notchDraft, setNotchDraft] = useState(String(filterConfig.notchHz));

  useEffect(() => {
    setLowDraft(String(filterConfig.lowHz));
    setHighDraft(String(filterConfig.highHz));
    setNotchDraft(String(filterConfig.notchHz));
  }, [filterConfig.lowHz, filterConfig.highHz, filterConfig.notchHz]);

  const handleApplyManual = (e: React.FormEvent) => {
    e.preventDefault();
    const nyq = sfreq * 0.5;
    const low = Math.max(0.1, Math.min(nyq - 3, Number(lowDraft) || 1.0));
    const high = Math.max(low + 1, Math.min(nyq - 1, Number(highDraft) || 40.0));
    const notch = Math.max(0, Math.min(nyq - 1, Number(notchDraft) || 60.0));
    onApplyFilterConfig({
      lowHz: Number(low.toFixed(1)),
      highHz: Number(high.toFixed(1)),
      notchHz: Number(notch.toFixed(1)),
    });
  };

  if (collapsed) {
    return (
      <aside className="flex w-11 shrink-0 flex-col items-center rounded-2xl border border-[#DADCE0] bg-white py-3 dark:border-[#3C4043] dark:bg-[#1E1F20]">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Expand Controls (F4)"
          className="flex h-8 w-8 items-center justify-center rounded-lg text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
        >
          <ChevronRight className="h-4 w-4" />
        </button>
        <div className="mt-4 flex flex-col items-center gap-3 text-[#5F6368] dark:text-[#9AA0A6]">
          <SlidersHorizontal className="h-4 w-4" />
          <Radio className="h-4 w-4" />
          <ShieldCheck className="h-4 w-4" />
        </div>
      </aside>
    );
  }

  return (
    <aside className="flex w-[264px] shrink-0 flex-col overflow-hidden rounded-2xl border border-[#DADCE0] bg-white dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* Rail Header */}
      <div className="flex items-center justify-between border-b border-[#E8EAED] px-3.5 py-2.5 dark:border-[#2D2E30]">
        <span className="text-xs font-semibold tracking-wide text-[#1F1F1F] uppercase dark:text-[#E3E3E3]">
          Signal Controls
        </span>
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Collapse Panel (F4)"
          className="flex h-6 w-6 items-center justify-center rounded-md text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
        >
          <ChevronLeft className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Sections */}
      <div className="flex-1 space-y-5 overflow-y-auto px-3.5 py-3.5 text-xs">
        {/* 1. Loop & Input Mode */}
        <section>
          <div className="mb-2 flex items-center justify-between">
            <h3 className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">Acquisition Mode</h3>
            <span className="font-mono text-[11px] text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
              {nChannels}ch · {Math.round(sfreq)}Hz
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#F1F3F4] p-0.5 dark:bg-[#131314]">
            <button
              type="button"
              onClick={() => onChangeLoopMode('open_loop')}
              className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                loopMode === 'open_loop'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              Open-Loop File
            </button>
            <button
              type="button"
              onClick={() =>
                onChangeLoopMode(wsConnected ? 'closed_loop_ws' : 'closed_loop_sim')
              }
              className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                loopMode !== 'open_loop'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              Closed-Loop Live
            </button>
          </div>

          <p className="mt-2 truncate text-[11px] text-[#5F6368] dark:text-[#9AA0A6]" title={sourceName}>
            {sourceName}
          </p>

          {loopMode === 'open_loop' ? (
            <div className="mt-2 flex gap-1.5">
              <button
                type="button"
                onClick={onTriggerFileOpen}
                className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg border border-[#DADCE0] px-2 py-1.5 text-[11px] font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
              >
                <Upload className="h-3 w-3" />
                EDF / CSV
              </button>
              <button
                type="button"
                onClick={onLoadPhysioNet}
                title="Reload Built-In PhysioNet S001 Dataset"
                className="inline-flex items-center justify-center gap-1 rounded-lg border border-[#DADCE0] px-2 py-1.5 text-[11px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:border-[#3C4043] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
              >
                <RotateCcw className="h-3 w-3" />
                S001
              </button>
            </div>
          ) : (
            <div className="mt-2 space-y-1.5">
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => onChangeLoopMode('closed_loop_sim')}
                  className={`flex-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition-colors ${
                    loopMode === 'closed_loop_sim'
                      ? 'border-[#1A73E8] bg-[#E8F0FE] text-[#1A73E8] dark:border-[#8AB4F8] dark:bg-[#8AB4F8]/15 dark:text-[#8AB4F8]'
                      : 'border-[#DADCE0] text-[#5F6368] dark:border-[#3C4043] dark:text-[#9AA0A6]'
                  }`}
                >
                  Simulated Stream
                </button>
                <button
                  type="button"
                  onClick={onOpenBridgeTab}
                  className={`flex-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition-colors ${
                    loopMode === 'closed_loop_ws' && wsConnected
                      ? 'border-[#188038] bg-[#E6F4EA] text-[#188038] dark:border-[#81C995] dark:bg-[#81C995]/15 dark:text-[#81C995]'
                      : 'border-[#DADCE0] text-[#5F6368] hover:text-[#1F1F1F] dark:border-[#3C4043] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
                  }`}
                >
                  {wsConnected ? 'WS Connected' : 'Setup WS Bridge'}
                </button>
              </div>
            </div>
          )}
        </section>

        <hr className="border-[#E8EAED] dark:border-[#2D2E30]" />

        {/* 2. Display Scaling */}
        <section className="space-y-3">
          <h3 className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">Display Scaling</h3>

          <div>
            <div className="mb-1 flex justify-between text-[11px]">
              <span className="text-[#5F6368] dark:text-[#9AA0A6]">Trace Gain</span>
              <span className="font-mono text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
                {gainUv} µV/div
              </span>
            </div>
            <input
              type="range"
              min={20}
              max={200}
              step={5}
              value={gainUv}
              onChange={(e) => onChangeGainUv(Number(e.target.value))}
              className="m3-slider w-full"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-[11px]">
              <span className="text-[#5F6368] dark:text-[#9AA0A6]">Time Window</span>
              <span className="font-mono text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
                {windowSec.toFixed(1)} s
              </span>
            </div>
            <input
              type="range"
              min={2}
              max={10}
              step={0.5}
              value={windowSec}
              onChange={(e) => onChangeWindowSec(Number(e.target.value))}
              className="m3-slider w-full"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-[11px]">
              <span className="text-[#5F6368] dark:text-[#9AA0A6]">Brain Map Scale</span>
              <span className="font-mono text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
                ±{vmaxUv} µV
              </span>
            </div>
            <input
              type="range"
              min={15}
              max={150}
              step={5}
              value={vmaxUv}
              onChange={(e) => onChangeVmaxUv(Number(e.target.value))}
              className="m3-slider w-full"
            />
          </div>
        </section>

        <hr className="border-[#E8EAED] dark:border-[#2D2E30]" />

        {/* 3. DSP Filter Bank */}
        <section>
          <h3 className="mb-2 font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
            Zero-Phase DSP Filters
          </h3>
          <form onSubmit={handleApplyManual} className="space-y-2">
            <div className="grid grid-cols-3 gap-1.5">
              <label className="block">
                <span className="mb-0.5 block text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">
                  HPF (Hz)
                </span>
                <input
                  type="number"
                  step="0.5"
                  min="0.1"
                  max={Math.floor(sfreq * 0.45)}
                  value={lowDraft}
                  onChange={(e) => setLowDraft(e.target.value)}
                  className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2 py-1 font-mono text-xs text-[#1F1F1F] tabular-nums focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
                />
              </label>
              <label className="block">
                <span className="mb-0.5 block text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">
                  LPF (Hz)
                </span>
                <input
                  type="number"
                  step="1"
                  min="2"
                  max={Math.floor(sfreq * 0.49)}
                  value={highDraft}
                  onChange={(e) => setHighDraft(e.target.value)}
                  className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2 py-1 font-mono text-xs text-[#1F1F1F] tabular-nums focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
                />
              </label>
              <label className="block">
                <span className="mb-0.5 block text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">
                  Notch
                </span>
                <input
                  type="number"
                  step="5"
                  min="0"
                  max={Math.floor(sfreq * 0.49)}
                  value={notchDraft}
                  onChange={(e) => setNotchDraft(e.target.value)}
                  className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2 py-1 font-mono text-xs text-[#1F1F1F] tabular-nums focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
                />
              </label>
            </div>
            <button
              type="submit"
              className="w-full rounded-lg bg-[#F1F3F4] py-1.5 text-xs font-medium text-[#1F1F1F] transition-colors hover:bg-[#E8EAED] dark:bg-[#282A2C] dark:text-[#E3E3E3] dark:hover:bg-[#35373A]"
            >
              Apply Filter Parameters
            </button>
          </form>

          <label className="mt-2.5 flex cursor-pointer items-center gap-2 text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
            <input
              type="checkbox"
              checked={showRawOverlay}
              onChange={(e) => onToggleRawOverlay(e.target.checked)}
              className="h-3.5 w-3.5 accent-[#1A73E8] dark:accent-[#8AB4F8]"
            />
            Show unfiltered A/B ghost trace
          </label>
        </section>

        <hr className="border-[#E8EAED] dark:border-[#2D2E30]" />

        {/* 4. FastICA & Artifact Gating */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              FastICA Artifact Cleaning
            </h3>
            <button
              type="button"
              role="switch"
              aria-checked={icaEnabled}
              onClick={() => onToggleIca(!icaEnabled)}
              className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full transition-colors ${
                icaEnabled ? 'bg-[#1A73E8] dark:bg-[#8AB4F8]' : 'bg-[#DADCE0] dark:bg-[#3C4043]'
              }`}
            >
              <span
                className={`pointer-events-none mt-0.5 inline-block h-4 w-4 rounded-full bg-white shadow-xs transition-transform dark:bg-[#131314] ${
                  icaEnabled ? 'translate-x-4.5' : 'translate-x-0.5'
                }`}
              />
            </button>
          </div>

          <select
            value={icaPreset}
            onChange={(e) => onChangeIcaPreset(e.target.value as IcaPreset)}
            className="w-full rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2.5 py-1.5 text-[11px] text-[#1F1F1F] focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
          >
            {ICA_PRESETS.map((preset) => (
              <option key={preset} value={preset}>
                {preset}
              </option>
            ))}
          </select>

          <label className="flex cursor-pointer items-center gap-2 text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
            <input
              type="checkbox"
              checked={artifactGating}
              onChange={(e) => onToggleArtifactGating(e.target.checked)}
              className="h-3.5 w-3.5 accent-[#1A73E8] dark:accent-[#8AB4F8]"
            />
            Artifact-gated BCI decoding
          </label>
        </section>

        <hr className="border-[#E8EAED] dark:border-[#2D2E30]" />

        {/* 5. Export */}
        <section>
          <h3 className="mb-2 font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">Export Session</h3>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={onExportCsv}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-[#DADCE0] px-2 py-1.5 text-[11px] font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
            >
              <Download className="h-3 w-3" />
              Clean CSV
            </button>
            <button
              type="button"
              onClick={onExportBids}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-[#DADCE0] px-2 py-1.5 text-[11px] font-medium text-[#1F1F1F] transition-colors hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
            >
              <FileJson className="h-3 w-3" />
              BIDS JSON
            </button>
          </div>
        </section>
      </div>
    </aside>
  );
};
