import React, { useEffect, useRef } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, Radio } from 'lucide-react';
import { EVENT_COLOR_MAP } from '../core/config';
import { EEGRecording } from '../core/eegEngine';
import { LoopMode } from './LeftControlRail';

interface TransportDockProps {
  recording: EEGRecording;
  currentSample: number;
  isPlaying: boolean;
  speed: number;
  loopMode: LoopMode;
  isDark: boolean;
  onTogglePlay: () => void;
  onStepSample: (delta: number) => void;
  onSeekSample: (sample: number) => void;
  onChangeSpeed: (speed: number) => void;
}

function formatSec(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${mins}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

export const TransportDock: React.FC<TransportDockProps> = ({
  recording,
  currentSample,
  isPlaying,
  speed,
  loopMode,
  isDark,
  onTogglePlay,
  onStepSample,
  onSeekSample,
  onChangeSpeed,
}) => {
  const timelineRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  const curSec = currentSample / Math.max(1, recording.sfreq);
  const activeEvent = recording.events.find(
    (ev) => curSec >= ev.startTime && curSec < ev.endTime
  );
  const evStyle = activeEvent ? EVENT_COLOR_MAP[activeEvent.eventId] : null;

  // Render GFP + Event Timeline Scrubber
  useEffect(() => {
    const canvas = timelineRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, Math.floor(rect.width));
    const h = Math.max(28, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // 1. Stimulus Event Blocks (T0 / T1 / T2)
    const dur = Math.max(0.1, recording.duration);
    for (const ev of recording.events) {
      const style = EVENT_COLOR_MAP[ev.eventId];
      if (!style) continue;
      const x0 = (ev.startTime / dur) * w;
      const x1 = (ev.endTime / dur) * w;
      ctx.fillStyle = isDark ? style.bgDark : style.bgLight;
      ctx.fillRect(x0, 2, Math.max(1, x1 - x0), h - 4);
      ctx.fillStyle = style.border;
      ctx.fillRect(x0, h - 4, Math.max(1, x1 - x0), 2.5);
    }

    // 2. Global Field Power (GFP) sparkline
    const gfp = recording.gfpEnvelope;
    if (gfp.length > 2) {
      ctx.strokeStyle = isDark ? 'rgba(227, 227, 227, 0.55)' : 'rgba(31, 31, 31, 0.48)';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < gfp.length; i++) {
        const x = (i / (gfp.length - 1)) * w;
        const y = h - 5 - gfp[i] * (h - 10);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // 3. Playhead Cursor
    const frac = Math.max(0, Math.min(1, currentSample / Math.max(1, recording.nSamples - 1)));
    const px = frac * w;
    ctx.strokeStyle = isDark ? '#8AB4F8' : '#1A73E8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();

    ctx.restore();
  }, [recording, currentSample, isDark]);

  const seekFromPointer = (clientX: number) => {
    const canvas = timelineRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    onSeekSample(Math.round(frac * Math.max(1, recording.nSamples - 1)));
  };

  return (
    <footer className="flex h-13 shrink-0 items-center gap-3 rounded-2xl border border-[#DADCE0] bg-white px-3.5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* Transport Buttons */}
      <div className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          onClick={onTogglePlay}
          title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-[#1A73E8] text-white transition-colors hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
        >
          {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 translate-x-0.5" />}
        </button>

        {loopMode === 'open_loop' && (
          <>
            <button
              type="button"
              onClick={() => onStepSample(-16)}
              title="Step Back 0.1s (←)"
              className="inline-flex h-8 w-7 items-center justify-center rounded-lg text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onStepSample(16)}
              title="Step Forward 0.1s (→)"
              className="inline-flex h-8 w-7 items-center justify-center rounded-lg text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </>
        )}
      </div>

      {/* Playback Speed */}
      <select
        value={speed}
        onChange={(e) => onChangeSpeed(Number(e.target.value))}
        aria-label="Playback Speed"
        className="h-8 shrink-0 rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-2 font-mono text-xs text-[#1F1F1F] tabular-nums focus:border-[#1A73E8] focus:outline-none dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3]"
      >
        <option value={0.1}>0.1x</option>
        <option value={0.25}>0.25x</option>
        <option value={0.5}>0.5x</option>
        <option value={1.0}>1.0x</option>
      </select>

      {/* Interactive GFP + Stimulus Event Timeline */}
      <div className="relative flex h-8 min-w-0 flex-1 items-center overflow-hidden rounded-lg border border-[#E8EAED] bg-[#F8F9FA] dark:border-[#2D2E30] dark:bg-[#131314]">
        <canvas
          ref={timelineRef}
          onPointerDown={(e) => {
            if (loopMode !== 'open_loop') return;
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            seekFromPointer(e.clientX);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current || loopMode !== 'open_loop') return;
            seekFromPointer(e.clientX);
          }}
          onPointerUp={() => {
            draggingRef.current = false;
          }}
          className={`block h-full w-full ${loopMode === 'open_loop' ? 'cursor-ew-resize' : 'cursor-default'}`}
        />
      </div>

      {/* Time Readout & Current Cue */}
      <div className="flex shrink-0 items-center gap-3 text-xs">
        <span className="font-mono text-[#1F1F1F] tabular-nums dark:text-[#E3E3E3]">
          {formatSec(curSec)} / {formatSec(recording.duration)}
        </span>

        {loopMode !== 'open_loop' ? (
          <span className="hidden items-center gap-1 font-medium text-[#188038] sm:inline-flex dark:text-[#81C995]">
            <Radio className="h-3.5 w-3.5" />
            {loopMode === 'closed_loop_ws' ? 'Live WS' : 'Live Sim'}
          </span>
        ) : activeEvent && evStyle ? (
          <span
            className="hidden whitespace-nowrap font-medium sm:inline"
            style={{ color: evStyle.border }}
          >
            Cue: {activeEvent.eventId} · {evStyle.name}
          </span>
        ) : null}
      </div>
    </footer>
  );
};
