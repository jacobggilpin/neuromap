import React, { useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  Download,
  Plug,
  Terminal,
  Unplug,
} from 'lucide-react';
import {
  ANTIGRAVITY_PASTE_PROMPT,
  NEUROMAP_LOCAL_BRIDGE_PY,
  REQUIREMENTS_BRIDGE_TXT,
  SETUP_LOCAL_DECODER_SH,
  triggerTextFileDownload,
} from '../core/localBridgeKit';

interface LocalBridgeViewProps {
  wsUrl: string;
  onChangeWsUrl: (url: string) => void;
  wsConnected: boolean;
  wsStatusMsg: string;
  wsFramesReceived: number;
  lastBridgeText: string | null;
  onConnectWs: () => void;
  onDisconnectWs: () => void;
  onReturnToWorkstation: () => void;
}

type CodeArtifactKey = 'bridge' | 'setup' | 'reqs';

export const LocalBridgeView: React.FC<LocalBridgeViewProps> = ({
  wsUrl,
  onChangeWsUrl,
  wsConnected,
  wsStatusMsg,
  wsFramesReceived,
  lastBridgeText,
  onConnectWs,
  onDisconnectWs,
  onReturnToWorkstation,
}) => {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeArtifact, setActiveArtifact] = useState<CodeArtifactKey>('bridge');

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // Fallback ignored if clipboard blocked in iframe
    }
  };

  const artifacts: Record<
    CodeArtifactKey,
    { filename: string; label: string; content: string; desc: string }
  > = {
    bridge: {
      filename: 'neuromap_local_bridge.py',
      label: 'neuromap_local_bridge.py',
      content: NEUROMAP_LOCAL_BRIDGE_PY,
      desc: 'FastAPI WebSocket server running Meta FAIR universal-brain + local Ollama + MNE EDF / LSL streaming on port 8765.',
    },
    setup: {
      filename: 'setup_local_decoder.sh',
      label: 'setup_local_decoder.sh',
      content: SETUP_LOCAL_DECODER_SH,
      desc: 'One-command setup script installing Ollama, pulling llama3.2:3b, creating .venv-neuromap, and verifying universal-brain.',
    },
    reqs: {
      filename: 'requirements-bridge.txt',
      label: 'requirements-bridge.txt',
      content: REQUIREMENTS_BRIDGE_TXT,
      desc: 'Pinned Python dependencies for PyTorch, universal-brain, MNE-Python, FastAPI, Uvicorn, and optional LSL/BrainFlow.',
    },
  };

  const currentArt = artifacts[activeArtifact];

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6">
      <div className="mx-auto max-w-5xl space-y-6">
        {/* Page Header */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-bold tracking-tight text-[#1F1F1F] dark:text-[#E3E3E3]">
              Local Ollama + Meta UniversalBrain Bridge
            </h1>
            <p className="mt-1 max-w-2xl text-sm text-[#5F6368] dark:text-[#9AA0A6]">
              Run Meta FAIR&apos;s open-source <code className="font-mono">universal-brain</code>{' '}
              encoder and a local Ollama model directly on your machine via Google Antigravity, then
              stream real-time neural decodings into the Neuromap workstation over WebSocket.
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

        {/* 1. Live WebSocket Connector */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                1. Connect Local Bridge WebSocket
              </h2>
              <p className="mt-0.5 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
                {wsStatusMsg}
                {wsConnected && ` · ${wsFramesReceived} packets received`}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <input
                type="text"
                value={wsUrl}
                onChange={(e) => onChangeWsUrl(e.target.value)}
                disabled={wsConnected}
                aria-label="Local Bridge WebSocket URL"
                className="w-64 rounded-lg border border-[#DADCE0] bg-[#F8F9FA] px-3 py-1.5 font-mono text-xs text-[#1F1F1F] focus:border-[#1A73E8] focus:outline-none disabled:opacity-60 dark:border-[#3C4043] dark:bg-[#131314] dark:text-[#E3E3E3] dark:focus:border-[#8AB4F8]"
              />
              {wsConnected ? (
                <button
                  type="button"
                  onClick={onDisconnectWs}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#EA4335] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#D93025]"
                >
                  <Unplug className="h-3.5 w-3.5" />
                  Disconnect
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onConnectWs}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#1A73E8] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
                >
                  <Plug className="h-3.5 w-3.5" />
                  Connect Local Bridge
                </button>
              )}
            </div>
          </div>

          {lastBridgeText && (
            <div className="mt-3 rounded-xl bg-[#F8F9FA] px-3.5 py-2.5 text-xs text-[#1F1F1F] dark:bg-[#131314] dark:text-[#E3E3E3]">
              <span className="font-mono text-[10.5px] font-semibold text-[#188038] uppercase dark:text-[#81C995]">
                Latest Local Bridge Decode:{' '}
              </span>
              {lastBridgeText}
            </div>
          )}
        </section>

        {/* 2. Paste-Ready Google Antigravity Prompt */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                2. Paste-Ready Prompt for Google Antigravity
              </h2>
              <p className="mt-0.5 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
                Paste this prompt directly into Google Antigravity in your local repo to install
                Ollama, pull <code className="font-mono">llama3.2:3b</code>, install Meta{' '}
                <code className="font-mono">universal-brain</code>, and launch the bridge.
              </p>
            </div>
            <button
              type="button"
              onClick={() => copyText('antigravity', ANTIGRAVITY_PASTE_PROMPT)}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#1A73E8] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
            >
              {copiedId === 'antigravity' ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  Copied Prompt
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy Antigravity Prompt
                </>
              )}
            </button>
          </div>

          <pre className="mt-3 max-h-60 overflow-auto rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-4 font-mono text-xs leading-relaxed whitespace-pre-wrap text-[#1F1F1F] dark:border-[#2D2E30] dark:bg-[#131314] dark:text-[#E3E3E3]">
            {ANTIGRAVITY_PASTE_PROMPT}
          </pre>
        </section>

        {/* 3. Terminal Quick-Start Commands */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="mb-3 flex items-center gap-2">
            <Terminal className="h-4 w-4 text-[#1A73E8] dark:text-[#8AB4F8]" />
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
              3. Quick-Start Local CLI Commands
            </h2>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            {[
              {
                id: 'cmd-open',
                title: 'Open-Loop: Decode a Downloaded EDF File',
                cmd: 'python neuromap_local_bridge.py --source file --edf subject01.edf --ubm-size base --ollama-model llama3.2:3b',
              },
              {
                id: 'cmd-closed',
                title: 'Closed-Loop: Live LSL Headset or Sim Stream',
                cmd: 'python neuromap_local_bridge.py --source synthetic --ubm-size base --ollama-model llama3.2:3b',
              },
            ].map((item) => (
              <div
                key={item.id}
                className="rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-3.5 dark:border-[#2D2E30] dark:bg-[#131314]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[#1F1F1F] dark:text-[#E3E3E3]">
                    {item.title}
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText(item.id, item.cmd)}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[#1A73E8] hover:bg-[#E8F0FE] dark:text-[#8AB4F8] dark:hover:bg-[#282A2C]"
                  >
                    {copiedId === item.id ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                    {copiedId === item.id ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-[#5F6368] dark:text-[#9AA0A6]">
                  {item.cmd}
                </pre>
              </div>
            ))}
          </div>
        </section>

        {/* 4. Downloadable Local Code Kit */}
        <section className="rounded-2xl border border-[#DADCE0] bg-white p-5 dark:border-[#3C4043] dark:bg-[#1E1F20]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#1F1F1F] dark:text-[#E3E3E3]">
                4. Local Bridge Source Files
              </h2>
              <p className="mt-0.5 text-xs text-[#5F6368] dark:text-[#9AA0A6]">
                {currentArt.desc}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => copyText(activeArtifact, currentArt.content)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#DADCE0] px-3 py-1.5 text-xs font-medium text-[#1F1F1F] hover:bg-[#F1F3F4] dark:border-[#3C4043] dark:text-[#E3E3E3] dark:hover:bg-[#282A2C]"
              >
                {copiedId === activeArtifact ? (
                  <Check className="h-3.5 w-3.5 text-[#188038] dark:text-[#81C995]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedId === activeArtifact ? 'Copied' : 'Copy File'}
              </button>
              <button
                type="button"
                onClick={() => triggerTextFileDownload(currentArt.filename, currentArt.content)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#1A73E8] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
              >
                <Download className="h-3.5 w-3.5" />
                Download {currentArt.filename}
              </button>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap gap-1.5 border-b border-[#E8EAED] pb-2 dark:border-[#2D2E30]">
            {(['bridge', 'setup', 'reqs'] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setActiveArtifact(k)}
                className={`rounded-lg px-3 py-1.5 font-mono text-xs font-medium transition-colors ${
                  activeArtifact === k
                    ? 'bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                    : 'text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C]/60 dark:hover:text-[#E3E3E3]'
                }`}
              >
                {artifacts[k].label}
              </button>
            ))}
          </div>

          <pre className="mt-3 max-h-[380px] overflow-auto rounded-xl border border-[#E8EAED] bg-[#F8F9FA] p-4 font-mono text-[11.5px] leading-relaxed text-[#1F1F1F] dark:border-[#2D2E30] dark:bg-[#131314] dark:text-[#E3E3E3]">
            {currentArt.content}
          </pre>
        </section>
      </div>
    </div>
  );
};
