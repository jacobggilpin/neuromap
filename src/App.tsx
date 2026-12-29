import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, X } from 'lucide-react';
import {
  DEFAULT_SELECTED_CHANNELS,
  IcaPreset,
} from './core/config';
import {
  computeMultiChannelPsd,
  DspFilterConfig,
  PsdResult,
} from './core/dspAndFft';
import {
  buildRecordingFromParsedFile,
  createPhysioNetProceduralRecording,
  EEGRecording,
  exportBidsMetadataJson,
  exportFilteredCsv,
  refilterRecording,
} from './core/eegEngine';
import { parseCSVText, parseEDFBuffer } from './core/eegParsers';
import { evaluateSignalQuality, SignalQualityReport } from './core/signalQuality';
import {
  decodeEegWindow,
  DecodedOutputEntry,
  DecoderModelId,
  PredictionResult,
} from './core/bciDecoder';
import {
  EaCalibrationModel,
  fitInstantOpenLoopEaCalibration,
} from './core/eaCalibration';
import {
  createInitialDriftState,
  DriftGuardStatus,
  NEUROFEEDBACK_PROTOCOLS,
  NeurofeedbackProtocolId,
  updateDriftGuardStatus,
} from './core/driftGuard';
import { triggerTextFileDownload } from './core/localBridgeKit';
import { TopBar, WorkspaceTab } from './components/TopBar';
import { LeftControlRail, LoopMode } from './components/LeftControlRail';
import { BrainViewport } from './components/BrainViewport';
import { SignalsTray } from './components/SignalsTray';
import {
  AiFilterRecommendation,
  RightIntelligencePanel,
  RightPanelTab,
} from './components/RightIntelligencePanel';
import { RapidCalibrationModal } from './components/RapidCalibrationModal';
import { TransportDock } from './components/TransportDock';
import { LocalBridgeView } from './components/LocalBridgeView';
import { BenchmarksView } from './components/BenchmarksView';

function extractChannelWindows(
  channels: Float32Array[],
  endSample: number,
  winSamples: number
): Float32Array[] {
  const end = Math.max(1, endSample);
  const start = Math.max(0, end - winSamples);
  const len = Math.max(16, end - start);
  return channels.map((ch) => {
    if (end <= ch.length && end - start >= 16) {
      return ch.subarray(start, end);
    }
    const pad = new Float32Array(len);
    const avail = Math.min(ch.length, end);
    if (avail > 0) {
      pad.set(ch.subarray(Math.max(0, avail - len), avail));
    }
    return pad;
  });
}

function formatWallTime(): string {
  const d = new Date();
  return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export const App: React.FC = () => {
  // Theme: Google Material 3 Dark by default with Light toggle
  const [isDark, setIsDark] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('neuromap_theme');
      if (saved === 'light') return false;
    } catch {
      // ignore storage errors
    }
    return true;
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
    try {
      localStorage.setItem('neuromap_theme', isDark ? 'dark' : 'light');
    } catch {
      // ignore
    }
  }, [isDark]);

  // Core Workspace Navigation & Layout
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('workstation');
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [loopMode, setLoopMode] = useState<LoopMode>('open_loop');
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Active EEG Recording
  const [recording, setRecording] = useState<EEGRecording>(() =>
    createPhysioNetProceduralRecording({ lowHz: 1.0, highHz: 40.0, notchHz: 60.0 })
  );
  const [selectedChannels, setSelectedChannels] = useState<string[]>(DEFAULT_SELECTED_CHANNELS);

  // Display & Playback Controls
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1.0);
  const [gainUv, setGainUv] = useState(65);
  const [windowSec, setWindowSec] = useState(5.0);
  const [vmaxUv, setVmaxUv] = useState(55);
  const [showRawOverlay, setShowRawOverlay] = useState(false);
  const [artifactGating, setArtifactGating] = useState(true);

  // Transport Cursor
  const [currentSample, setCurrentSample] = useState<number>(320); // Start 2s in so window is full
  const sampleFloatRef = useRef<number>(320);
  const streamEpochRef = useRef<number>(1);

  // Decoder & AI Filter Preview State
  const [decoderId, setDecoderId] = useState<DecoderModelId>('universal_brain');
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [smoothedScore, setSmoothedScore] = useState(0);
  const [decodedLog, setDecodedLog] = useState<DecodedOutputEntry[]>([]);
  const [sqiReport, setSqiReport] = useState<SignalQualityReport | null>(null);
  const [psdResult, setPsdResult] = useState<PsdResult>(() =>
    computeMultiChannelPsd([], 160)
  );
  const [previewFilter, setPreviewFilter] = useState<{
    id: string;
    title: string;
    config: DspFilterConfig;
  } | null>(null);

  // Cross-Subject EA + 10-Trial Few-Shot Transfer Calibration
  const [eaCalibration, setEaCalibration] = useState<EaCalibrationModel | null>(null);
  const [calibrationModalOpen, setCalibrationModalOpen] = useState(false);

  // Adaptive Closed-Loop Neurofeedback & Session Drift Guard
  const [rightPanelTab, setRightPanelTab] = useState<RightPanelTab>('decoder');
  const [aiRetuneNonce, setAiRetuneNonce] = useState(0);
  const [nfProtocol, setNfProtocol] = useState<NeurofeedbackProtocolId>('motor_erd');
  const [nfThreshold, setNfThreshold] = useState<number>(62);
  const [autoRefitIcaOnLowSqi, setAutoRefitIcaOnLowSqi] = useState(false);
  const [driftStatus, setDriftStatus] = useState<DriftGuardStatus>(() =>
    createInitialDriftState()
  );
  const [driftAlertDismissed, setDriftAlertDismissed] = useState(false);
  const lastAutoRefitTsRef = useRef<number>(0);

  // Local WebSocket Bridge State (Ollama + Meta UniversalBrain)
  const [wsUrl, setWsUrl] = useState('ws://localhost:8765/ws/eeg');
  const [wsConnected, setWsConnected] = useState(false);
  const [wsStatusMsg, setWsStatusMsg] = useState(
    'Disconnected · Run neuromap_local_bridge.py locally, then connect.'
  );
  const [wsFramesReceived, setWsFramesReceived] = useState(0);
  const [lastBridgeText, setLastBridgeText] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const liveWsVoltagesRef = useRef<Float32Array | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const lastDecodeTsRef = useRef<number>(0);
  const lastSqiTsRef = useRef<number>(0);
  const lastLogTsRef = useRef<number>(0);
  const lastLogLabelRef = useRef<string>('');

  // Wall-clock synced playback RAF loop
  useEffect(() => {
    if (!isPlaying || loopMode === 'closed_loop_ws') return;
    let rafId = 0;
    let prevNow = performance.now();

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const dtSec = Math.min(0.1, (now - prevNow) / 1000);
      prevNow = now;
      if (dtSec <= 0) return;

      let next = sampleFloatRef.current + dtSec * recording.sfreq * speed;
      if (next >= recording.nSamples) {
        next = Math.min(recording.nSamples - 1, Math.round(recording.sfreq * 2.0));
      }
      sampleFloatRef.current = next;
      setCurrentSample(Math.floor(next));
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, speed, recording.sfreq, recording.nSamples, loopMode]);

  // Real-time 10 Hz Decoder + PSD + 2.5 Hz SQI Pipeline
  useEffect(() => {
    if (loopMode === 'closed_loop_ws' && wsConnected) return;

    const now = performance.now();
    const shouldDecode = now - lastDecodeTsRef.current >= 100 || prediction === null;
    const shouldSqi = now - lastSqiTsRef.current >= 400 || sqiReport === null;

    if (!shouldDecode && !shouldSqi) return;

    const winSamples = Math.max(64, Math.round(recording.sfreq * 2.0));
    const windows = extractChannelWindows(recording.activeChannels, currentSample, winSamples);

    let activeSqi = sqiReport;
    const prevSqiTs = lastSqiTsRef.current;
    if (shouldSqi) {
      lastSqiTsRef.current = now;
      activeSqi = evaluateSignalQuality(
        windows,
        recording.channelNames,
        recording.sfreq,
        recording.filterConfig.notchHz || 60.0
      );
      setSqiReport(activeSqi);
    }

    let activePsd = psdResult;
    let activePred = prediction;

    if (shouldDecode) {
      lastDecodeTsRef.current = now;

      // PSD across selected channels (or first 8 channels if none selected)
      const nameToIdx = new Map<string, number>();
      recording.channelNames.forEach((ch, idx) => nameToIdx.set(ch, idx));
      const psdChWindows: Float32Array[] = [];
      for (const ch of selectedChannels) {
        const idx = nameToIdx.get(ch);
        if (idx !== undefined && idx < windows.length) {
          psdChWindows.push(windows[idx]);
        }
      }
      if (psdChWindows.length === 0) {
        psdChWindows.push(...windows.slice(0, Math.min(8, windows.length)));
      }
      activePsd = computeMultiChannelPsd(psdChWindows, recording.sfreq);
      setPsdResult(activePsd);

      // BCI Decoding (with optional Cross-Subject EA + 10-Trial Few-Shot Head)
      const result = decodeEegWindow({
        windowChannels: windows,
        channelNames: recording.channelNames,
        sfreq: recording.sfreq,
        decoderId: decoderId === 'local_ws_bridge' ? 'universal_brain' : decoderId,
        streamEpoch: streamEpochRef.current,
        sqiReport: activeSqi,
        artifactGatingEnabled: artifactGating,
        eaCalibration,
      });

      activePred = result;
      setPrediction(result);

      const rawBipolar = result.probabilities['Left Fist'] - result.probabilities['Right Fist'];
      setSmoothedScore((prev) => prev * 0.72 + rawBipolar * 0.28);

      const labelChanged = result.motorLabel !== lastLogLabelRef.current;
      if (labelChanged || now - lastLogTsRef.current >= 1600) {
        lastLogTsRef.current = now;
        lastLogLabelRef.current = result.motorLabel;
        const entry: DecodedOutputEntry = {
          id: `${now.toFixed(0)}-${currentSample}`,
          timestampSec: currentSample / Math.max(1, recording.sfreq),
          wallTime: formatWallTime(),
          decoderId: result.decoderId,
          motorLabel: result.motorLabel,
          cognitiveState: result.cognitiveState,
          decodedText: result.decodedText,
          confidence: result.confidence,
          lateralityIndex: result.lateralityIndex,
          latencyMs: result.latencyMs,
          artifactGated: result.artifactGated,
          source: 'browser',
        };
        setDecodedLog((prev) => [entry, ...prev].slice(0, 36));
      }
    }

    // Update Adaptive Closed-Loop Neurofeedback & Session Drift Guard on each SQI cycle
    if (shouldSqi && activeSqi) {
      const dtSec = prevSqiTs > 0 ? Math.min(1.5, (now - prevSqiTs) / 1000) : 0.4;
      setDriftStatus((prev) =>
        updateDriftGuardStatus({
          prev,
          timeSec: currentSample / Math.max(1, recording.sfreq),
          dtSec,
          sqiReport: activeSqi!,
          psd: activePsd,
          prediction: activePred,
          protocol: nfProtocol,
          threshold: nfThreshold,
        })
      );

      // Optional automatic FastICA refit when SQI drops below 70 (15s cooldown)
      if (
        autoRefitIcaOnLowSqi &&
        activeSqi.aggregateSqi < 70 &&
        now - lastAutoRefitTsRef.current > 15000
      ) {
        lastAutoRefitTsRef.current = now;
        streamEpochRef.current += 1;
        setRecording((prev) =>
          refilterRecording(
            prev,
            prev.filterConfig,
            true,
            'Ocular + Saccades (IC0, IC1)'
          )
        );
      }
    }
  }, [
    currentSample,
    recording,
    selectedChannels,
    decoderId,
    artifactGating,
    eaCalibration,
    nfProtocol,
    nfThreshold,
    autoRefitIcaOnLowSqi,
    loopMode,
    wsConnected,
  ]);

  // Instantaneous voltage vector across all channels for 2D/3D brain maps
  const currentVoltagesUv = useMemo(() => {
    if (loopMode === 'closed_loop_ws' && wsConnected && liveWsVoltagesRef.current) {
      return liveWsVoltagesRef.current;
    }
    const arr = new Float32Array(recording.nChannels);
    const s = Math.max(0, Math.min(recording.nSamples - 1, currentSample));
    for (let c = 0; c < recording.nChannels; c++) {
      arr[c] = recording.activeChannels[c][s];
    }
    return arr;
  }, [recording, currentSample, loopMode, wsConnected, wsFramesReceived]);

  // File Open (.edf / .csv)
  const loadUploadedFile = useCallback(
    async (file: File) => {
      setBannerError(null);
      const lower = file.name.toLowerCase();
      try {
        let parsed;
        if (lower.endsWith('.edf') || lower.endsWith('.edf+') || lower.endsWith('.bdf')) {
          const buf = await file.arrayBuffer();
          parsed = parseEDFBuffer(buf, file.name);
        } else if (lower.endsWith('.csv') || lower.endsWith('.txt')) {
          const text = await file.text();
          parsed = parseCSVText(text, file.name);
        } else {
          throw new Error('Unsupported file format. Please upload an .edf, .edf+, or .csv EEG file.');
        }

        const nextRec = buildRecordingFromParsedFile(parsed, recording.filterConfig);
        streamEpochRef.current += 1;
        setRecording(nextRec);
        const startS = Math.min(nextRec.nSamples - 1, Math.round(nextRec.sfreq * 2.0));
        sampleFloatRef.current = startS;
        setCurrentSample(startS);

        const defaultPresent = DEFAULT_SELECTED_CHANNELS.filter((ch) =>
          nextRec.channelNames.includes(ch)
        );
        setSelectedChannels(
          defaultPresent.length > 0 ? defaultPresent : nextRec.channelNames.slice(0, 6)
        );
        setLoopMode('open_loop');
        setDecodedLog([]);
        setPreviewFilter(null);
        setEaCalibration(null);
        setDriftStatus(createInitialDriftState());
        setDriftAlertDismissed(false);
        setActiveTab('workstation');
      } catch (err: unknown) {
        setBannerError(err instanceof Error ? err.message : 'Failed to parse uploaded EEG file.');
      }
    },
    [recording.filterConfig]
  );

  const handleLoadPhysioNet = useCallback(() => {
    setBannerError(null);
    const nextRec = createPhysioNetProceduralRecording(recording.filterConfig);
    streamEpochRef.current += 1;
    setRecording(nextRec);
    sampleFloatRef.current = 320;
    setCurrentSample(320);
    setSelectedChannels(DEFAULT_SELECTED_CHANNELS);
    setLoopMode('open_loop');
    setDecodedLog([]);
    setPreviewFilter(null);
    setEaCalibration(null);
    setDriftStatus(createInitialDriftState());
    setDriftAlertDismissed(false);
  }, [recording.filterConfig]);

  // DSP Filter & FastICA Handlers
  const handleApplyFilterConfig = useCallback((cfg: DspFilterConfig) => {
    streamEpochRef.current += 1;
    setRecording((prev) => refilterRecording(prev, cfg, prev.icaEnabled, prev.icaPreset));
    setPreviewFilter(null);
  }, []);

  const handleToggleIca = useCallback((enabled: boolean) => {
    streamEpochRef.current += 1;
    setRecording((prev) => refilterRecording(prev, prev.filterConfig, enabled, prev.icaPreset));
  }, []);

  const handleChangeIcaPreset = useCallback((preset: IcaPreset) => {
    streamEpochRef.current += 1;
    setRecording((prev) => refilterRecording(prev, prev.filterConfig, prev.icaEnabled, preset));
  }, []);

  const handleApplyAiRecommendation = useCallback((rec: AiFilterRecommendation) => {
    streamEpochRef.current += 1;
    setRecording((prev) =>
      refilterRecording(
        prev,
        { lowHz: rec.lowHz, highHz: rec.highHz, notchHz: rec.notchHz },
        rec.icaEnabled,
        rec.icaPreset
      )
    );
    setPreviewFilter(null);
    setDriftAlertDismissed(false);
  }, []);

  const handleManualRefitIca = useCallback(() => {
    streamEpochRef.current += 1;
    setRecording((prev) =>
      refilterRecording(
        prev,
        prev.filterConfig,
        true,
        prev.icaEnabled ? prev.icaPreset : 'Ocular + Saccades (IC0, IC1)'
      )
    );
    setDriftAlertDismissed(false);
  }, []);

  const handleTriggerAiRetune = useCallback(() => {
    setRightPanelTab('ai_advisor');
    setAiRetuneNonce((n) => n + 1);
  }, []);

  const handleChangeNfProtocol = useCallback((p: NeurofeedbackProtocolId) => {
    setNfProtocol(p);
    const meta = NEUROFEEDBACK_PROTOCOLS.find((item) => item.id === p);
    if (meta) setNfThreshold(meta.defaultThreshold);
  }, []);

  const getLiveCalibrationWindow = useCallback(() => {
    const winSamples = Math.max(64, Math.round(recording.sfreq * 2.0));
    return extractChannelWindows(
      recording.activeChannels,
      Math.floor(sampleFloatRef.current),
      winSamples
    );
  }, [recording.activeChannels, recording.sfreq]);

  const handleRunInstantOpenLoopCalibration = useCallback(() => {
    return fitInstantOpenLoopEaCalibration({
      activeChannels: recording.activeChannels,
      channelNames: recording.channelNames,
      events: recording.events,
      sfreq: recording.sfreq,
    });
  }, [recording.activeChannels, recording.channelNames, recording.events, recording.sfreq]);

  // Channel Selection Handlers
  const handleToggleChannel = useCallback((chName: string) => {
    setSelectedChannels((prev) =>
      prev.includes(chName) ? prev.filter((c) => c !== chName) : [...prev, chName]
    );
  }, []);

  const handleSelectAllChannels = useCallback(() => {
    setSelectedChannels(recording.channelNames.slice(0, 12));
  }, [recording.channelNames]);

  const handleClearChannels = useCallback(() => {
    setSelectedChannels([]);
  }, []);

  // Local WebSocket Bridge Connection (Meta UniversalBrain + Ollama)
  const handleDisconnectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setWsConnected(false);
    setWsStatusMsg('Disconnected · Run neuromap_local_bridge.py locally, then connect.');
    if (loopMode === 'closed_loop_ws') {
      setLoopMode('open_loop');
    }
  }, [loopMode]);

  const handleConnectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    const trimmed = wsUrl.trim();
    if (!trimmed.startsWith('ws://') && !trimmed.startsWith('wss://')) {
      setWsStatusMsg('Invalid URL: must start with ws:// or wss:// (e.g. ws://localhost:8765/ws/eeg).');
      return;
    }
    setWsStatusMsg(`Connecting to ${trimmed}…`);
    try {
      const ws = new WebSocket(trimmed);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        setWsStatusMsg(`Connected to ${trimmed}`);
        setLoopMode('closed_loop_ws');
        setDecoderId('local_ws_bridge');
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg.type === 'ubm_frame') {
            setWsFramesReceived((n) => n + 1);
            if (Array.isArray(msg.latestVoltagesUv) && Array.isArray(msg.channelNames)) {
              const mapped = new Float32Array(recording.nChannels);
              const incomingMap = new Map<string, number>();
              msg.channelNames.forEach((name: string, idx: number) => {
                const v = Number(msg.latestVoltagesUv[idx]);
                if (Number.isFinite(v)) incomingMap.set(name.toUpperCase(), v);
              });
              recording.channelNames.forEach((name, idx) => {
                mapped[idx] = incomingMap.get(name.toUpperCase()) ?? 0;
              });
              liveWsVoltagesRef.current = mapped;
            }

            if (msg.decode && typeof msg.decode === 'object') {
              const d = msg.decode;
              const probs = {
                'Left Fist': Number(d.probabilities?.['Left Fist'] ?? 0.2),
                Rest: Number(d.probabilities?.Rest ?? 0.6),
                'Right Fist': Number(d.probabilities?.['Right Fist'] ?? 0.2),
              };
              const motorLabel =
                d.motorLabel === 'Left Fist' || d.motorLabel === 'Right Fist'
                  ? d.motorLabel
                  : 'Rest';
              const text = String(d.decodedText || `Local UniversalBrain: ${motorLabel}`);
              setLastBridgeText(text);

              const nextPred: PredictionResult = {
                motorLabel,
                confidence: Number(d.confidence ?? 0.5),
                probabilities: probs,
                cognitiveState: String(d.cognitiveState || 'Local UniversalBrain + Ollama'),
                decodedText: text,
                lateralityIndex: Number(d.lateralityIndex ?? 0),
                muErdLeftPct: 0,
                muErdRightPct: 0,
                latencyMs: Number(d.latencyMs ?? 5),
                streamEpoch: streamEpochRef.current,
                decoderId: 'local_ws_bridge',
                artifactGated: false,
                eaAligned: true,
                haufePattern: new Float32Array(recording.nChannels),
              };
              setPrediction(nextPred);
              setSmoothedScore((prev) => prev * 0.7 + (probs['Left Fist'] - probs['Right Fist']) * 0.3);

              const now = performance.now();
              if (now - lastLogTsRef.current >= 1100 || motorLabel !== lastLogLabelRef.current) {
                lastLogTsRef.current = now;
                lastLogLabelRef.current = motorLabel;
                setDecodedLog((prev) =>
                  [
                    {
                      id: `ws-${now.toFixed(0)}`,
                      timestampSec: 0,
                      wallTime: formatWallTime(),
                      decoderId: 'local_ws_bridge' as const,
                      motorLabel,
                      cognitiveState: nextPred.cognitiveState,
                      decodedText: text,
                      confidence: nextPred.confidence,
                      lateralityIndex: nextPred.lateralityIndex,
                      latencyMs: nextPred.latencyMs,
                      artifactGated: false,
                      source: 'local_bridge' as const,
                    },
                    ...prev,
                  ].slice(0, 36)
                );
              }
            }
          }
        } catch {
          // ignore malformed ws frames
        }
      };

      ws.onerror = () => {
        setWsStatusMsg(
          'Unable to reach local bridge. Start neuromap_local_bridge.py on port 8765 first.'
        );
      };

      ws.onclose = () => {
        setWsConnected(false);
        wsRef.current = null;
      };
    } catch {
      setWsStatusMsg('WebSocket initialization failed. Verify local bridge address.');
    }
  }, [wsUrl, recording.channelNames, recording.nChannels]);

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  // Keyboard shortcuts (Space, F4, ArrowLeft, ArrowRight)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditable =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (isEditable) return;

      if (e.code === 'Space' && activeTab === 'workstation') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.key === 'F4') {
        e.preventDefault();
        setRailCollapsed((c) => !c);
      } else if (e.key === 'ArrowLeft' && loopMode === 'open_loop') {
        e.preventDefault();
        const next = Math.max(0, Math.floor(sampleFloatRef.current - 16));
        sampleFloatRef.current = next;
        setCurrentSample(next);
      } else if (e.key === 'ArrowRight' && loopMode === 'open_loop') {
        e.preventDefault();
        const next = Math.min(recording.nSamples - 1, Math.floor(sampleFloatRef.current + 16));
        sampleFloatRef.current = next;
        setCurrentSample(next);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, loopMode, recording.nSamples]);

  const handleExportCsv = () => {
    const csv = exportFilteredCsv(recording);
    triggerTextFileDownload('neuromap_filtered_eeg.csv', csv, 'text/csv;charset=utf-8');
  };

  const handleExportBids = () => {
    const json = exportBidsMetadataJson(recording, decoderId);
    triggerTextFileDownload(
      'sub-01_task-motorimagery_eeg.json',
      json,
      'application/json;charset=utf-8'
    );
  };

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden bg-[#F8F9FA] text-[#1F1F1F] dark:bg-[#131314] dark:text-[#E3E3E3]"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragOver(false);
        const file = e.dataTransfer.files?.[0];
        if (file) {
          void loadUploadedFile(file);
        }
      }}
    >
      {/* Hidden File Input for Open EEG File */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".edf,.edf+,.bdf,.csv,.txt"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void loadUploadedFile(f);
          e.target.value = '';
        }}
      />

      {/* Top Navigation Bar */}
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        isDark={isDark}
        onToggleTheme={() => setIsDark((d) => !d)}
        onTriggerFileOpen={() => fileInputRef.current?.click()}
        wsConnected={wsConnected}
      />

      {/* Optional File Error Banner */}
      {bannerError && (
        <div className="flex items-center justify-between gap-3 border-b border-[#EA4335]/30 bg-[#FCE8E6] px-4 py-2 text-xs text-[#C5221F] dark:bg-[#EA4335]/15 dark:text-[#F28B82]">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{bannerError}</span>
          </div>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="rounded p-0.5 hover:bg-black/5 dark:hover:bg-white/10"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Drift Guard Non-Blocking Alert Bar when SQI < 70 */}
      {activeTab === 'workstation' &&
        driftStatus.sqiAlertActive &&
        !driftAlertDismissed &&
        driftStatus.alertMessage && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#FBBC04]/40 bg-[#FEF7E0] px-4 py-1.5 text-xs text-[#B06000] dark:border-[#FBBF24]/25 dark:bg-[#FBBF24]/10 dark:text-[#FDD663]">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span className="font-medium">Drift Guard:</span>
              <span>{driftStatus.alertMessage}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleManualRefitIca}
                className="rounded-md bg-white/80 px-2.5 py-0.5 text-[11px] font-semibold text-[#1F1F1F] hover:bg-white dark:bg-[#282A2C] dark:text-[#E3E3E3] dark:hover:bg-[#35373A]"
              >
                Refit FastICA
              </button>
              <button
                type="button"
                onClick={handleTriggerAiRetune}
                className="rounded-md bg-[#1A73E8] px-2.5 py-0.5 text-[11px] font-semibold text-white hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314]"
              >
                AI Filter Re-Tune
              </button>
              <button
                type="button"
                onClick={() => setDriftAlertDismissed(true)}
                aria-label="Dismiss Drift Guard notice"
                className="rounded p-0.5 hover:bg-black/5 dark:hover:bg-white/10"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

      {/* Drag & Drop Overlay */}
      {isDragOver && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-[#1A73E8]/15 backdrop-blur-xs">
          <div className="rounded-2xl border-2 border-dashed border-[#1A73E8] bg-white px-8 py-6 text-center shadow-lg dark:border-[#8AB4F8] dark:bg-[#1E1F20]">
            <p className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              Drop EEG Recording (.edf or .csv)
            </p>
            <p className="mt-1 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
              Loads immediately into Open-Loop visualization, AI Filter Advisor, and UniversalBrain decoding
            </p>
          </div>
        </div>
      )}

      {/* Main Content Area */}
      {activeTab === 'workstation' && (
        <main className="flex min-h-0 flex-1 flex-col gap-3 p-3">
          {/* Primary 3-Zone Workstation Grid */}
          <div className="flex min-h-0 flex-1 gap-3">
            {/* Left Collapsible Signal Control Rail */}
            <LeftControlRail
              collapsed={railCollapsed}
              onToggleCollapse={() => setRailCollapsed((c) => !c)}
              loopMode={loopMode}
              onChangeLoopMode={(m) => {
                setLoopMode(m);
                if (m === 'closed_loop_sim') setIsPlaying(true);
              }}
              sourceName={recording.sourceName}
              sfreq={recording.sfreq}
              nChannels={recording.nChannels}
              wsConnected={wsConnected}
              onOpenBridgeTab={() => setActiveTab('bridge')}
              onTriggerFileOpen={() => fileInputRef.current?.click()}
              onLoadPhysioNet={handleLoadPhysioNet}
              gainUv={gainUv}
              onChangeGainUv={setGainUv}
              windowSec={windowSec}
              onChangeWindowSec={setWindowSec}
              vmaxUv={vmaxUv}
              onChangeVmaxUv={setVmaxUv}
              filterConfig={recording.filterConfig}
              onApplyFilterConfig={handleApplyFilterConfig}
              showRawOverlay={showRawOverlay}
              onToggleRawOverlay={setShowRawOverlay}
              icaEnabled={recording.icaEnabled}
              onToggleIca={handleToggleIca}
              icaPreset={recording.icaPreset}
              onChangeIcaPreset={handleChangeIcaPreset}
              artifactGating={artifactGating}
              onToggleArtifactGating={setArtifactGating}
              onExportCsv={handleExportCsv}
              onExportBids={handleExportBids}
            />

            {/* Center Stage: 2D/3D Brain Viewport + Waveforms/PSD Tray */}
            <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
              <BrainViewport
                recording={recording}
                voltagesUv={currentVoltagesUv}
                prediction={prediction}
                selectedChannels={selectedChannels}
                vmaxUv={vmaxUv}
                sqiStatusMap={sqiReport?.statusMap ?? {}}
                isDark={isDark}
                onToggleChannel={handleToggleChannel}
                onSelectAll={handleSelectAllChannels}
                onClearSelection={handleClearChannels}
              />

              <SignalsTray
                recording={recording}
                currentSample={currentSample}
                selectedChannels={selectedChannels}
                gainUv={gainUv}
                windowSec={windowSec}
                showRawOverlay={showRawOverlay}
                psdResult={psdResult}
                previewFilter={previewFilter}
                onClearPreviewFilter={() => setPreviewFilter(null)}
                isDark={isDark}
              />
            </div>

            {/* Right Intelligence Panel: UniversalBrain Decoder + Drift/NF + AI Filter Advisor */}
            <RightIntelligencePanel
              activeTab={rightPanelTab}
              onChangeTab={setRightPanelTab}
              aiRetuneNonce={aiRetuneNonce}
              decoderId={decoderId}
              onChangeDecoder={setDecoderId}
              prediction={prediction}
              smoothedScore={smoothedScore}
              decodedLog={decodedLog}
              onClearLog={() => setDecodedLog([])}
              sqiReport={sqiReport}
              psdResult={psdResult}
              sfreq={recording.sfreq}
              nChannels={recording.nChannels}
              sourceName={recording.sourceName}
              filterConfig={recording.filterConfig}
              icaEnabled={recording.icaEnabled}
              icaPreset={recording.icaPreset}
              previewFilterId={previewFilter?.id ?? null}
              onTogglePreviewFilter={(rec) =>
                setPreviewFilter(
                  rec
                    ? {
                        id: rec.id,
                        title: rec.title,
                        config: {
                          lowHz: rec.lowHz,
                          highHz: rec.highHz,
                          notchHz: rec.notchHz,
                        },
                      }
                    : null
                )
              }
              onApplyRecommendation={handleApplyAiRecommendation}
              wsConnected={wsConnected}
              onOpenBridgeTab={() => setActiveTab('bridge')}
              eaCalibration={eaCalibration}
              onOpenCalibrationModal={() => setCalibrationModalOpen(true)}
              driftStatus={driftStatus}
              nfProtocol={nfProtocol}
              onChangeNfProtocol={handleChangeNfProtocol}
              nfThreshold={nfThreshold}
              onChangeNfThreshold={setNfThreshold}
              autoRefitIcaOnLowSqi={autoRefitIcaOnLowSqi}
              onToggleAutoRefitIca={setAutoRefitIcaOnLowSqi}
              onManualRefitIca={handleManualRefitIca}
              onTriggerAiRetune={handleTriggerAiRetune}
              onResetDriftBaseline={() => {
                setDriftStatus(createInitialDriftState());
                setDriftAlertDismissed(false);
              }}
              isDark={isDark}
            />
          </div>

          {/* Bottom Material 3 Transport & GFP Event Scrubber */}
          <TransportDock
            recording={recording}
            currentSample={currentSample}
            isPlaying={isPlaying}
            speed={speed}
            loopMode={loopMode}
            isDark={isDark}
            onTogglePlay={() => setIsPlaying((p) => !p)}
            onStepSample={(delta) => {
              const next = Math.max(
                0,
                Math.min(recording.nSamples - 1, Math.floor(sampleFloatRef.current + delta))
              );
              sampleFloatRef.current = next;
              setCurrentSample(next);
            }}
            onSeekSample={(sample) => {
              const clamped = Math.max(0, Math.min(recording.nSamples - 1, sample));
              sampleFloatRef.current = clamped;
              setCurrentSample(clamped);
            }}
            onChangeSpeed={setSpeed}
          />
        </main>
      )}

      {activeTab === 'bridge' && (
        <LocalBridgeView
          wsUrl={wsUrl}
          onChangeWsUrl={setWsUrl}
          wsConnected={wsConnected}
          wsStatusMsg={wsStatusMsg}
          wsFramesReceived={wsFramesReceived}
          lastBridgeText={lastBridgeText}
          onConnectWs={handleConnectWs}
          onDisconnectWs={handleDisconnectWs}
          onReturnToWorkstation={() => setActiveTab('workstation')}
        />
      )}

      {activeTab === 'benchmarks' && (
        <BenchmarksView onReturnToWorkstation={() => setActiveTab('workstation')} />
      )}

      {/* Cross-Subject EA + 10-Trial Few-Shot Rapid Calibration Modal */}
      <RapidCalibrationModal
        open={calibrationModalOpen}
        onClose={() => setCalibrationModalOpen(false)}
        channelNames={recording.channelNames}
        sfreq={recording.sfreq}
        hasRecordingEvents={recording.events.length >= 4}
        currentModel={eaCalibration}
        getLiveWindow={getLiveCalibrationWindow}
        onRunInstantOpenLoop={handleRunInstantOpenLoopCalibration}
        onApplyModel={(model) => {
          streamEpochRef.current += 1;
          setEaCalibration(model);
        }}
      />
    </div>
  );
};

export default App;
