import React, { useState } from 'react';
import { Compass, Layers, RotateCcw } from 'lucide-react';
import { EEGRecording } from '../core/eegEngine';
import { PredictionResult } from '../core/bciDecoder';
import { ChannelStatus } from '../core/signalQuality';
import { Topomap2DCanvas } from './Topomap2DCanvas';
import { Brain3DCanvas, Cortical3DMode } from './Brain3DCanvas';

interface BrainViewportProps {
  recording: EEGRecording;
  voltagesUv: Float32Array;
  prediction: PredictionResult | null;
  selectedChannels: string[];
  vmaxUv: number;
  sqiStatusMap: Record<string, ChannelStatus>;
  isDark: boolean;
  onToggleChannel: (chName: string) => void;
  onSelectAll: () => void;
  onClearSelection: () => void;
}

export const BrainViewport: React.FC<BrainViewportProps> = ({
  recording,
  voltagesUv,
  prediction,
  selectedChannels,
  vmaxUv,
  sqiStatusMap,
  isDark,
  onToggleChannel,
  onSelectAll,
  onClearSelection,
}) => {
  const [viewMode, setViewMode] = useState<'2d' | '3d'>('2d');
  const [corticalMode, setCorticalMode] = useState<Cortical3DMode>('voltage');
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showElectrodes, setShowElectrodes] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  return (
    <section className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-[#DADCE0] bg-white dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* Viewport Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E8EAED] px-3.5 py-2 dark:border-[#2D2E30]">
        <div className="flex items-center gap-3">
          {/* Segmented 2D / 3D Switch */}
          <div className="inline-flex rounded-lg bg-[#F1F3F4] p-0.5 dark:bg-[#131314]">
            <button
              type="button"
              onClick={() => setViewMode('2d')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                viewMode === '2d'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              2D Scalp Map
            </button>
            <button
              type="button"
              onClick={() => setViewMode('3d')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                viewMode === '3d'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              <Compass className="h-3.5 w-3.5" />
              3D Cortex
            </button>
          </div>

          <span className="text-xs text-[#5F6368] tabular-nums dark:text-[#9AA0A6]">
            {selectedChannels.length} / {recording.nChannels} active
          </span>
        </div>

        {/* Right Controls: 3D modes or Channel Selection */}
        <div className="flex items-center gap-2">
          {viewMode === '3d' && (
            <>
              <div className="inline-flex rounded-lg bg-[#F1F3F4] p-0.5 dark:bg-[#131314]">
                {(
                  [
                    { id: 'voltage', label: 'Voltage' },
                    { id: 'sloreta', label: 'sLORETA' },
                    { id: 'pattern', label: 'Pattern' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setCorticalMode(m.id)}
                    className={`whitespace-nowrap rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      corticalMode === m.id
                        ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                        : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <label className="hidden cursor-pointer items-center gap-1 text-[11px] text-[#5F6368] sm:inline-flex dark:text-[#9AA0A6]">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={(e) => setShowHeatmap(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#1A73E8] dark:accent-[#8AB4F8]"
                />
                Heatmap
              </label>
              <label className="hidden cursor-pointer items-center gap-1 text-[11px] text-[#5F6368] sm:inline-flex dark:text-[#9AA0A6]">
                <input
                  type="checkbox"
                  checked={showElectrodes}
                  onChange={(e) => setShowElectrodes(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#1A73E8] dark:accent-[#8AB4F8]"
                />
                Electrodes
              </label>

              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                title="Reset to Top-Down Cortical View"
                className="inline-flex items-center gap-1 whitespace-nowrap rounded-lg px-2 py-1 text-[11px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
              >
                <RotateCcw className="h-3 w-3" />
                Top-Down
              </button>
            </>
          )}

          <div className="h-3.5 w-px bg-[#DADCE0] dark:bg-[#3C4043]" />

          <button
            type="button"
            onClick={onSelectAll}
            className="whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
          >
            Select All
          </button>
          <button
            type="button"
            onClick={onClearSelection}
            className="whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Viewport Body */}
      <div className="relative min-h-0 flex-1 bg-[#F8F9FA] dark:bg-[#131314]">
        <div className={viewMode === '2d' ? 'h-full w-full' : 'hidden'}>
          <Topomap2DCanvas
            recording={recording}
            voltagesUv={voltagesUv}
            selectedChannels={selectedChannels}
            vmaxUv={vmaxUv}
            sqiStatusMap={sqiStatusMap}
            isDark={isDark}
            onToggleChannel={onToggleChannel}
          />
        </div>
        <div className={viewMode === '3d' ? 'h-full w-full' : 'hidden'}>
          <Brain3DCanvas
            recording={recording}
            voltagesUv={voltagesUv}
            prediction={prediction}
            selectedChannels={selectedChannels}
            vmaxUv={vmaxUv}
            sqiStatusMap={sqiStatusMap}
            corticalMode={corticalMode}
            showHeatmap={showHeatmap}
            showElectrodes={showElectrodes}
            resetSignal={resetSignal}
            isDark={isDark}
            isActive={viewMode === '3d'}
            onToggleChannel={onToggleChannel}
          />
        </div>
      </div>
    </section>
  );
};
