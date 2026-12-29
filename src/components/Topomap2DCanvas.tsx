import React, { useEffect, useRef, useState } from 'react';
import { MONTAGE_2D_COORDS, UNIFIED_LUT_256 } from '../core/config';
import { EEGRecording } from '../core/eegEngine';
import { ChannelStatus } from '../core/signalQuality';

interface Topomap2DCanvasProps {
  recording: EEGRecording;
  voltagesUv: Float32Array;
  selectedChannels: string[];
  vmaxUv: number;
  sqiStatusMap: Record<string, ChannelStatus>;
  isDark: boolean;
  onToggleChannel: (chName: string) => void;
}

export const Topomap2DCanvas: React.FC<Topomap2DCanvasProps> = ({
  recording,
  voltagesUv,
  selectedChannels,
  vmaxUv,
  sqiStatusMap,
  isDark,
  onToggleChannel,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);
  const [size, setSize] = useState({ width: 420, height: 340 });
  const [hoveredCh, setHoveredCh] = useState<{
    name: string;
    uv: number;
    status: ChannelStatus;
    x: number;
    y: number;
  } | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(200, Math.floor(entry.contentRect.height));
        setSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Pre-create 128x128 offscreen heatmap buffer
  useEffect(() => {
    const res = recording.interp2d.gridRes;
    const off = document.createElement('canvas');
    off.width = res;
    off.height = res;
    offscreenRef.current = off;
    const ctx = off.getContext('2d');
    imgDataRef.current = ctx ? ctx.createImageData(res, res) : null;
  }, [recording.interp2d.gridRes]);

  // Helper to compute exact square head geometry inside canvas
  const getLayout = (w: number, h: number) => {
    const barReserve = 34;
    const pad = 18;
    const availW = Math.max(120, w - pad * 2);
    const availH = Math.max(120, h - pad * 2 - barReserve);
    const headDiameter = Math.min(availW, availH);
    const headRadius = headDiameter * 0.455;
    const cx = w * 0.5;
    const cy = pad + availH * 0.52;
    return { cx, cy, headRadius, barReserve };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const offscreen = offscreenRef.current;
    const imgData = imgDataRef.current;
    if (!canvas || !offscreen || !imgData) return;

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

    const { cx, cy, headRadius } = getLayout(size.width, size.height);
    const { gridRes, idwMatrix, alphaMask, validChannelIndices, validChannelNames } = recording.interp2d;
    const nValid = validChannelIndices.length;
    const safeVmax = Math.max(5, vmaxUv);

    // 1. Compute 128x128 interpolated scalp field into offscreen ImageData
    const vals = new Float32Array(nValid);
    for (let i = 0; i < nValid; i++) {
      const chIdx = validChannelIndices[i];
      vals[i] = chIdx < voltagesUv.length ? voltagesUv[chIdx] : 0;
    }

    const pixels = imgData.data;
    const nGrid = gridRes * gridRes;
    for (let g = 0; g < nGrid; g++) {
      const alpha = alphaMask[g];
      const pOff = g * 4;
      if (alpha <= 0.005 || nValid === 0) {
        pixels[pOff] = 0;
        pixels[pOff + 1] = 0;
        pixels[pOff + 2] = 0;
        pixels[pOff + 3] = 0;
        continue;
      }

      const rowOff = g * nValid;
      let v = 0;
      for (let c = 0; c < nValid; c++) {
        v += idwMatrix[rowOff + c] * vals[c];
      }

      const norm = Math.max(0, Math.min(1, (v / safeVmax + 1) * 0.5));
      const lutIdx = Math.round(norm * 255) * 4;
      pixels[pOff] = UNIFIED_LUT_256[lutIdx];
      pixels[pOff + 1] = UNIFIED_LUT_256[lutIdx + 1];
      pixels[pOff + 2] = UNIFIED_LUT_256[lutIdx + 2];
      pixels[pOff + 3] = Math.round(UNIFIED_LUT_256[lutIdx + 3] * alpha);
    }

    const offCtx = offscreen.getContext('2d');
    if (offCtx) {
      offCtx.putImageData(imgData, 0, 0);
      // Grid spans [-1.05, +1.05] in normalized head units
      const drawHalf = headRadius * 1.05;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(offscreen, cx - drawHalf, cy - drawHalf, drawHalf * 2, drawHalf * 2);
    }

    // 2. Anatomical Head Outline (Nose, Ears, Scalp Circle, subtle midline reference)
    const outlineStroke = isDark ? 'rgba(227, 227, 227, 0.45)' : 'rgba(31, 31, 31, 0.48)';
    const subtleStroke = isDark ? 'rgba(227, 227, 227, 0.14)' : 'rgba(31, 31, 31, 0.14)';

    // Subtle anatomical crosshairs
    ctx.strokeStyle = subtleStroke;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - headRadius, cy);
    ctx.lineTo(cx + headRadius, cy);
    ctx.moveTo(cx, cy - headRadius);
    ctx.lineTo(cx, cy + headRadius);
    ctx.stroke();

    // Nose triangle (anterior / top)
    ctx.strokeStyle = outlineStroke;
    ctx.lineWidth = 1.75;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(cx - headRadius * 0.13, cy - headRadius * 0.99);
    ctx.lineTo(cx, cy - headRadius * 1.13);
    ctx.lineTo(cx + headRadius * 0.13, cy - headRadius * 0.99);
    ctx.stroke();

    // Left & Right Ears
    ctx.beginPath();
    ctx.ellipse(cx - headRadius * 1.01, cy, headRadius * 0.065, headRadius * 0.17, 0, Math.PI * 0.5, Math.PI * 1.5);
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(cx + headRadius * 1.01, cy, headRadius * 0.065, headRadius * 0.17, 0, -Math.PI * 0.5, Math.PI * 0.5);
    ctx.stroke();

    // Scalp circle
    ctx.beginPath();
    ctx.arc(cx, cy, headRadius, 0, Math.PI * 2);
    ctx.stroke();

    // 3. Electrode Nodes & Labels
    const selectedSet = new Set(selectedChannels);
    const compactLabels = headRadius < 120;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let i = 0; i < validChannelNames.length; i++) {
      const ch = validChannelNames[i];
      const pos = MONTAGE_2D_COORDS[ch];
      if (!pos) continue;

      const ex = cx + pos[0] * headRadius;
      const ey = cy - pos[1] * headRadius;
      const isSelected = selectedSet.has(ch);
      const status = sqiStatusMap[ch] ?? 'GOOD';
      const chColor = recording.channelColors[ch] ?? '#8AB4F8';

      // SQI Bad / Warn halo
      if (status === 'BAD' || status === 'WARN') {
        ctx.save();
        ctx.beginPath();
        ctx.arc(ex, ey, isSelected ? 10.5 : 8.5, 0, Math.PI * 2);
        ctx.strokeStyle = status === 'BAD' ? '#EA4335' : '#FBBC04';
        ctx.lineWidth = status === 'BAD' ? 1.8 : 1.3;
        if (status === 'BAD') ctx.setLineDash([2.5, 2]);
        ctx.stroke();
        ctx.restore();
      }

      if (isSelected) {
        ctx.beginPath();
        ctx.arc(ex, ey, 6.2, 0, Math.PI * 2);
        ctx.fillStyle = isDark ? 'rgba(19, 19, 20, 0.85)' : 'rgba(255, 255, 255, 0.92)';
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = chColor;
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(ex, ey, 2.2, 0, Math.PI * 2);
        ctx.fillStyle = isDark ? 'rgba(241, 243, 244, 0.82)' : 'rgba(24, 24, 27, 0.72)';
        ctx.fill();
      }

      // Draw crisp label for selected channels, primary 10-20 landmarks, or all channels if space permits
      const isKey1020 =
        ch === 'Fp1' || ch === 'Fp2' || ch === 'Fz' || ch === 'F3' || ch === 'F4' ||
        ch === 'C3' || ch === 'Cz' || ch === 'C4' || ch === 'P3' || ch === 'Pz' || ch === 'P4' ||
        ch === 'O1' || ch === 'Oz' || ch === 'O2' || ch === 'T7' || ch === 'T8';

      if (!compactLabels || isSelected || isKey1020) {
        ctx.font = isSelected
          ? '600 9.5px "JetBrains Mono", monospace'
          : '500 8.5px "JetBrains Mono", monospace';
        const ly = ey - (isSelected ? 11.5 : 7.5);
        // Subtle text backdrop for universal legibility over bright coolwarm hues
        ctx.fillStyle = isDark ? 'rgba(19, 19, 20, 0.65)' : 'rgba(255, 255, 255, 0.72)';
        const tw = ctx.measureText(ch).width + 4;
        ctx.fillRect(ex - tw * 0.5, ly - 5, tw, 10);
        ctx.fillStyle = isSelected
          ? chColor
          : isDark
          ? 'rgba(232, 234, 237, 0.88)'
          : 'rgba(32, 33, 36, 0.9)';
        ctx.fillText(ch, ex, ly);
      }
    }

    // 4. Horizontal Coolwarm Colorbar at bottom
    const barW = Math.min(240, size.width - 64);
    const barH = 8;
    const barX = (size.width - barW) * 0.5;
    const barY = size.height - 20;

    const grad = ctx.createLinearGradient(barX, 0, barX + barW, 0);
    grad.addColorStop(0.0, '#1E88E5');
    grad.addColorStop(0.25, '#00E5FF');
    grad.addColorStop(0.5, '#1B202C');
    grad.addColorStop(0.75, '#FF6E40');
    grad.addColorStop(1.0, '#E53935');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(barX, barY, barW, barH, 4);
    ctx.fill();

    ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.14)' : 'rgba(0,0,0,0.14)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = isDark ? '#9AA0A6' : '#5F6368';
    ctx.textAlign = 'right';
    ctx.fillText(`-${Math.round(safeVmax)} µV`, barX - 8, barY + 4);
    ctx.textAlign = 'left';
    ctx.fillText(`+${Math.round(safeVmax)} µV`, barX + barW + 8, barY + 4);

    // Subtle Anterior / Posterior labels
    ctx.font = '600 9px "DM Sans", sans-serif';
    ctx.fillStyle = isDark ? 'rgba(154, 160, 166, 0.7)' : 'rgba(95, 99, 104, 0.8)';
    ctx.textAlign = 'left';
    ctx.fillText('L', cx - headRadius - 18, cy);
    ctx.textAlign = 'right';
    ctx.fillText('R', cx + headRadius + 18, cy);

    ctx.restore();
  }, [recording, voltagesUv, selectedChannels, vmaxUv, sqiStatusMap, isDark, size]);

  const findNearestElectrode = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const { cx, cy, headRadius } = getLayout(size.width, size.height);
    const nx = (x - cx) / headRadius;
    const ny = -(y - cy) / headRadius;

    let bestName: string | null = null;
    let bestIdx = -1;
    let bestDistSq = 0.14 * 0.14;

    const { validChannelNames, validChannelIndices } = recording.interp2d;
    for (let i = 0; i < validChannelNames.length; i++) {
      const ch = validChannelNames[i];
      const pos = MONTAGE_2D_COORDS[ch];
      if (!pos) continue;
      const dx = nx - pos[0];
      const dy = ny - pos[1];
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestName = ch;
        bestIdx = validChannelIndices[i];
      }
    }

    if (!bestName) return null;
    return {
      name: bestName,
      uv: bestIdx >= 0 && bestIdx < voltagesUv.length ? voltagesUv[bestIdx] : 0,
      status: sqiStatusMap[bestName] ?? 'GOOD',
      x,
      y,
    };
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = findNearestElectrode(e.clientX, e.clientY);
    if (hit) {
      onToggleChannel(hit.name);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = findNearestElectrode(e.clientX, e.clientY);
    setHoveredCh(hit);
  };

  return (
    <div ref={containerRef} className="relative h-full w-full select-none overflow-hidden">
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoveredCh(null)}
        className={`block h-full w-full ${hoveredCh ? 'cursor-pointer' : 'cursor-default'}`}
      />
      {hoveredCh && (
        <div
          className="pointer-events-none absolute z-10 rounded-lg border border-black/10 bg-white/95 px-2.5 py-1.5 text-xs shadow-md backdrop-blur dark:border-white/10 dark:bg-[#1E1F20]/95"
          style={{
            left: Math.min(size.width - 135, Math.max(10, hoveredCh.x + 12)),
            top: Math.max(10, hoveredCh.y - 36),
          }}
        >
          <div className="flex items-center gap-2 font-mono">
            <span className="font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">{hoveredCh.name}</span>
            <span className="tabular-nums text-[#5F6368] dark:text-[#9AA0A6]">
              {hoveredCh.uv >= 0 ? '+' : ''}
              {hoveredCh.uv.toFixed(1)} µV
            </span>
          </div>
          <div className="mt-0.5 text-[10px] text-[#5F6368] dark:text-[#9AA0A6]">
            SQI: {hoveredCh.status} · Click to toggle trace
          </div>
        </div>
      )}
    </div>
  );
};
