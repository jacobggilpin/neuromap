import React, { useEffect, useRef, useState } from 'react';
import { Activity, BarChart2, X } from 'lucide-react';
import { EEGRecording } from '../core/eegEngine';
import {
  computeFilterTransferGain,
  DspFilterConfig,
  PsdResult,
} from '../core/dspAndFft';

interface SignalsTrayProps {
  recording: EEGRecording;
  currentSample: number;
  selectedChannels: string[];
  gainUv: number;
  windowSec: number;
  showRawOverlay: boolean;
  psdResult: PsdResult;
  previewFilter: {
    title: string;
    config: DspFilterConfig;
  } | null;
  onClearPreviewFilter: () => void;
  isDark: boolean;
}

export const SignalsTray: React.FC<SignalsTrayProps> = ({
  recording,
  currentSample,
  selectedChannels,
  gainUv,
  windowSec,
  showRawOverlay,
  psdResult,
  previewFilter,
  onClearPreviewFilter,
  isDark,
}) => {
  const [activeTab, setActiveTab] = useState<'waveforms' | 'psd'>('waveforms');
  const containerRef = useRef<HTMLDivElement | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const psdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState({ width: 640, height: 180 });

  // Auto-switch to PSD view when user clicks "Preview on PSD" from AI Filter Advisor
  useEffect(() => {
    if (previewFilter) {
      setActiveTab('psd');
    }
  }, [previewFilter]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(240, Math.floor(entry.contentRect.width));
        const h = Math.max(120, Math.floor(entry.contentRect.height));
        setSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Draw Multi-Channel Waveforms
  useEffect(() => {
    if (activeTab !== 'waveforms') return;
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(size.width * dpr) || canvas.height !== Math.round(size.height * dpr)) {
      canvas.width = Math.round(size.width * dpr);
      canvas.height = Math.round(size.height * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size.width, size.height);

    const leftMargin = 52;
    const rightMargin = 14;
    const topMargin = 8;
    const bottomMargin = 20;
    const plotW = Math.max(80, size.width - leftMargin - rightMargin);
    const plotH = Math.max(60, size.height - topMargin - bottomMargin);

    // Subtle vertical second-interval grid lines
    const gridColor = isDark ? 'rgba(255, 255, 255, 0.06)' : 'rgba(0, 0, 0, 0.06)';
    const textColor = isDark ? '#9AA0A6' : '#5F6368';
    const nTicks = Math.max(2, Math.min(10, Math.round(windowSec)));

    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = textColor;
    ctx.textAlign = 'center';
    for (let i = 0; i <= nTicks; i++) {
      const gx = leftMargin + (i / nTicks) * plotW;
      ctx.beginPath();
      ctx.moveTo(gx, topMargin);
      ctx.lineTo(gx, topMargin + plotH);
      ctx.stroke();
      const relSec = -windowSec + (i / nTicks) * windowSec;
      ctx.fillText(`${relSec === 0 ? '0s' : `${relSec.toFixed(0)}s`}`, gx, size.height - 6);
    }

    const activeNames = selectedChannels.slice(0, 12);
    if (activeNames.length === 0) {
      ctx.font = '500 12px "DM Sans", sans-serif';
      ctx.fillStyle = textColor;
      ctx.textAlign = 'center';
      ctx.fillText(
        'Click any electrode on the 2D or 3D brain map to inspect its waveform',
        leftMargin + plotW * 0.5,
        topMargin + plotH * 0.5
      );
      ctx.restore();
      return;
    }

    const nameToIdx = new Map<string, number>();
    recording.channelNames.forEach((ch, idx) => nameToIdx.set(ch, idx));

    const winSamples = Math.max(16, Math.round(windowSec * recording.sfreq));
    const endS = Math.min(recording.nSamples - 1, Math.max(0, currentSample));
    const startS = Math.max(0, endS - winSamples + 1);
    const actualLen = Math.max(2, endS - startS + 1);
    const step = Math.max(1, Math.floor(actualLen / Math.max(120, plotW)));

    const rowH = plotH / activeNames.length;
    const uvToPx = (rowH * 0.42) / Math.max(10, gainUv);

    activeNames.forEach((chName, rowIdx) => {
      const chIdx = nameToIdx.get(chName);
      if (chIdx === undefined) return;

      const midY = topMargin + (rowIdx + 0.5) * rowH;
      const color = recording.channelColors[chName] ?? '#8AB4F8';

      // Baseline rule
      ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftMargin, midY);
      ctx.lineTo(leftMargin + plotW, midY);
      ctx.stroke();

      // Channel label on left rail
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = color;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(chName, leftMargin - 10, midY);

      // Optional unfiltered A/B ghost overlay
      if (showRawOverlay) {
        const rawArr = recording.rawChannels[chIdx];
        ctx.strokeStyle = isDark ? 'rgba(154, 160, 166, 0.28)' : 'rgba(95, 99, 104, 0.26)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        let first = true;
        for (let s = startS; s <= endS; s += step) {
          const x = leftMargin + ((s - startS) / Math.max(1, winSamples - 1)) * plotW;
          const y = midY - Math.max(-rowH * 0.48, Math.min(rowH * 0.48, rawArr[s] * uvToPx));
          if (first) {
            ctx.moveTo(x, y);
            first = false;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      }

      // Active conditioned signal trace
      const sigArr = recording.activeChannels[chIdx];
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      let first = true;
      for (let s = startS; s <= endS; s += step) {
        const x = leftMargin + ((s - startS) / Math.max(1, winSamples - 1)) * plotW;
        const y = midY - Math.max(-rowH * 0.48, Math.min(rowH * 0.48, sigArr[s] * uvToPx));
        if (first) {
          ctx.moveTo(x, y);
          first = false;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    });

    // Right-edge live sweep cursor
    const cursorX = leftMargin + ((actualLen - 1) / Math.max(1, winSamples - 1)) * plotW;
    ctx.strokeStyle = isDark ? 'rgba(138, 180, 248, 0.5)' : 'rgba(26, 115, 232, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cursorX, topMargin);
    ctx.lineTo(cursorX, topMargin + plotH);
    ctx.stroke();

    ctx.restore();
  }, [activeTab, recording, currentSample, selectedChannels, gainUv, windowSec, showRawOverlay, isDark, size]);

  // Draw Real-Time PSD Frequency Spectrum & AI Filter Preview Overlay
  useEffect(() => {
    if (activeTab !== 'psd') return;
    const canvas = psdCanvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(size.width * dpr) || canvas.height !== Math.round(size.height * dpr)) {
      canvas.width = Math.round(size.width * dpr);
      canvas.height = Math.round(size.height * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size.width, size.height);

    const leftPad = 42;
    const rightPad = 14;
    const topPad = 14;
    const bottomPad = 24;
    const plotW = Math.max(120, size.width - leftPad - rightPad);
    const plotH = Math.max(60, size.height - topPad - bottomPad);
    const maxFreq = Math.min(65, recording.sfreq * 0.48);
    const minDb = -35;
    const maxDb = 30;

    const xOfFreq = (f: number) => leftPad + (Math.min(maxFreq, Math.max(0, f)) / maxFreq) * plotW;
    const yOfDb = (db: number) =>
      topPad + plotH - (Math.max(0, Math.min(1, (db - minDb) / (maxDb - minDb))) * plotH);

    // Subtle canonical EEG frequency band regions
    const bands = [
      { label: 'δ', lo: 0.5, hi: 4, fillDark: 'rgba(138, 180, 248, 0.06)', fillLight: 'rgba(26, 115, 232, 0.05)' },
      { label: 'θ', lo: 4, hi: 8, fillDark: 'rgba(171, 71, 188, 0.06)', fillLight: 'rgba(147, 51, 234, 0.05)' },
      { label: 'α/μ', lo: 8, hi: 12.5, fillDark: 'rgba(52, 211, 153, 0.10)', fillLight: 'rgba(16, 185, 129, 0.09)' },
      { label: 'β', lo: 12.5, hi: 30, fillDark: 'rgba(251, 191, 36, 0.07)', fillLight: 'rgba(245, 158, 11, 0.06)' },
      { label: 'γ', lo: 30, hi: Math.min(50, maxFreq), fillDark: 'rgba(244, 63, 94, 0.05)', fillLight: 'rgba(239, 68, 68, 0.05)' },
    ];

    ctx.font = '600 9.5px "DM Sans", sans-serif';
    ctx.textAlign = 'center';
    for (const b of bands) {
      if (b.lo >= maxFreq) continue;
      const x0 = xOfFreq(b.lo);
      const x1 = xOfFreq(b.hi);
      ctx.fillStyle = isDark ? b.fillDark : b.fillLight;
      ctx.fillRect(x0, topPad, x1 - x0, plotH);
      ctx.fillStyle = isDark ? 'rgba(227,227,227,0.45)' : 'rgba(31,31,31,0.45)';
      ctx.fillText(b.label, (x0 + x1) * 0.5, topPad + 10);
    }

    // Horizontal dB grid lines
    const gridStroke = isDark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)';
    const labelColor = isDark ? '#9AA0A6' : '#5F6368';
    ctx.strokeStyle = gridStroke;
    ctx.lineWidth = 1;
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = labelColor;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const db of [-30, -15, 0, 15, 30]) {
      const y = yOfDb(db);
      ctx.beginPath();
      ctx.moveTo(leftPad, y);
      ctx.lineTo(leftPad + plotW, y);
      ctx.stroke();
      ctx.fillText(`${db}dB`, leftPad - 6, y);
    }

    // Frequency X-axis ticks
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let f = 0; f <= maxFreq; f += 10) {
      const x = xOfFreq(f);
      ctx.beginPath();
      ctx.moveTo(x, topPad);
      ctx.lineTo(x, topPad + plotH);
      ctx.stroke();
      ctx.fillText(`${f}Hz`, x, topPad + plotH + 6);
    }

    // 60 Hz powerline reference guide
    if (60 < maxFreq) {
      const x60 = xOfFreq(60);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(234, 67, 53, 0.55)';
      ctx.beginPath();
      ctx.moveTo(x60, topPad);
      ctx.lineTo(x60, topPad + plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Current active PSD curve + area fill
    const { freqs, powerDb, powerLinear } = psdResult;
    ctx.beginPath();
    let started = false;
    let lastX = leftPad;
    for (let k = 0; k < freqs.length; k++) {
      if (freqs[k] < 0.5 || freqs[k] > maxFreq) continue;
      const x = xOfFreq(freqs[k]);
      const y = yOfDb(powerDb[k]);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastX = x;
    }

    ctx.strokeStyle = isDark ? '#8AB4F8' : '#1A73E8';
    ctx.lineWidth = 2;
    ctx.stroke();

    if (started) {
      ctx.lineTo(lastX, topPad + plotH);
      ctx.lineTo(xOfFreq(0.5), topPad + plotH);
      ctx.closePath();
      ctx.fillStyle = isDark ? 'rgba(138, 180, 248, 0.14)' : 'rgba(26, 115, 232, 0.12)';
      ctx.fill();
    }

    // Optional AI Filter Before/After Preview Curve
    if (previewFilter) {
      const curGain = computeFilterTransferGain(freqs, recording.sfreq, recording.filterConfig);
      const nextGain = computeFilterTransferGain(freqs, recording.sfreq, previewFilter.config);

      ctx.save();
      ctx.strokeStyle = isDark ? '#34D399' : '#188038';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      let pStart = false;
      for (let k = 0; k < freqs.length; k++) {
        if (freqs[k] < 0.5 || freqs[k] > maxFreq) continue;
        // Project raw spectrum ratio safely into the candidate filter transfer response
        const ratio = nextGain[k] / Math.max(0.02, curGain[k]);
        const clampedRatio = Math.max(0.001, Math.min(4.0, ratio));
        const projDb = 10 * Math.log10(Math.max(1e-6, powerLinear[k] * clampedRatio));
        const x = xOfFreq(freqs[k]);
        const y = yOfDb(projDb);
        if (!pStart) {
          ctx.moveTo(x, y);
          pStart = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [activeTab, psdResult, previewFilter, recording.sfreq, recording.filterConfig, isDark, size]);

  const bp = psdResult.bandPowersPct;

  return (
    <section className="flex h-[228px] shrink-0 flex-col overflow-hidden rounded-2xl border border-[#DADCE0] bg-white dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* Header Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E8EAED] px-3.5 py-1.5 dark:border-[#2D2E30]">
        <div className="flex items-center gap-3">
          <div className="inline-flex rounded-lg bg-[#F1F3F4] p-0.5 dark:bg-[#131314]">
            <button
              type="button"
              onClick={() => setActiveTab('waveforms')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                activeTab === 'waveforms'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Waveforms
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('psd')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                activeTab === 'psd'
                  ? 'bg-white text-[#1A73E8] shadow-xs dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:text-[#E3E3E3]'
              }`}
            >
              <BarChart2 className="h-3.5 w-3.5" />
              PSD Spectrum &amp; Bands
            </button>
          </div>

          {activeTab === 'waveforms' ? (
            <span className="hidden text-[11px] text-[#5F6368] tabular-nums sm:inline dark:text-[#9AA0A6]">
              BP {recording.filterConfig.lowHz}–{recording.filterConfig.highHz} Hz · Notch{' '}
              {recording.filterConfig.notchHz} Hz · {recording.icaEnabled ? 'FastICA ON' : 'FastICA OFF'}
            </span>
          ) : (
            <span className="hidden text-[11px] text-[#5F6368] tabular-nums sm:inline dark:text-[#9AA0A6]">
              Peak {psdResult.peakFreqHz.toFixed(1)} Hz · α/μ {bp.alphaMu.toFixed(0)}% · β{' '}
              {bp.beta.toFixed(0)}%
            </span>
          )}
        </div>

        {/* Right contextual legend */}
        <div className="flex items-center gap-2 text-[11px]">
          {activeTab === 'psd' && previewFilter ? (
            <div className="inline-flex items-center gap-1.5 font-medium text-[#188038] dark:text-[#34D399]">
              <span>
                Preview: {previewFilter.title} ({previewFilter.config.lowHz}–
                {previewFilter.config.highHz} Hz)
              </span>
              <button
                type="button"
                onClick={onClearPreviewFilter}
                className="rounded p-0.5 hover:bg-black/5 dark:hover:bg-white/10"
                title="Clear filter preview"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : activeTab === 'psd' ? (
            <div className="hidden items-center gap-2.5 font-mono text-[10.5px] text-[#5F6368] tabular-nums md:flex dark:text-[#9AA0A6]">
              <span>δ {bp.delta.toFixed(0)}%</span>
              <span>θ {bp.theta.toFixed(0)}%</span>
              <span className="font-semibold text-[#188038] dark:text-[#34D399]">
                α/μ {bp.alphaMu.toFixed(0)}%
              </span>
              <span className="font-semibold text-[#D97706] dark:text-[#FBBF24]">
                β {bp.beta.toFixed(0)}%
              </span>
              <span>γ {bp.gamma.toFixed(0)}%</span>
            </div>
          ) : null}
        </div>
      </div>

      {/* Canvas Container */}
      <div ref={containerRef} className="relative min-h-0 flex-1 bg-[#F8F9FA] dark:bg-[#131314]">
        {activeTab === 'waveforms' ? (
          <canvas ref={waveCanvasRef} className="block h-full w-full" />
        ) : (
          <canvas ref={psdCanvasRef} className="block h-full w-full" />
        )}
      </div>
    </section>
  );
};
