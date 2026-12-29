import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === 'production';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

interface FilterTelemetryPayload {
  sfreq: number;
  nChannels: number;
  sourceName: string;
  taskGoal: string;
  currentFilters: {
    lowHz: number;
    highHz: number;
    notchHz: number;
    icaEnabled: boolean;
    icaPreset: string;
  };
  sqi: {
    aggregateSqi: number;
    goodCount: number;
    warnCount: number;
    badCount: number;
    activeFlags: string[];
    maxLineNoiseRatio: number;
    maxEmgRatio: number;
    maxBlinkKurtosis: number;
    badChannels: string[];
  };
  bandPowers: {
    delta: number;
    theta: number;
    alphaMu: number;
    beta: number;
    gamma: number;
  };
}

function clampFinite(val: unknown, min: number, max: number, fallback: number): number {
  const n = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function validateTelemetry(body: unknown): FilterTelemetryPayload | null {
  if (!body || typeof body !== 'object') return null;
  const raw = body as Record<string, unknown>;
  const cf = (raw.currentFilters && typeof raw.currentFilters === 'object'
    ? raw.currentFilters
    : {}) as Record<string, unknown>;
  const sq = (raw.sqi && typeof raw.sqi === 'object' ? raw.sqi : {}) as Record<string, unknown>;
  const bp = (raw.bandPowers && typeof raw.bandPowers === 'object'
    ? raw.bandPowers
    : {}) as Record<string, unknown>;

  const sfreq = clampFinite(raw.sfreq, 32, 2048, 160);
  const nyq = sfreq * 0.5;

  return {
    sfreq,
    nChannels: Math.round(clampFinite(raw.nChannels, 1, 256, 64)),
    sourceName: String(raw.sourceName ?? 'EEG Session').slice(0, 120),
    taskGoal: String(raw.taskGoal ?? 'Motor Imagery (mu/beta)').slice(0, 120),
    currentFilters: {
      lowHz: clampFinite(cf.lowHz, 0.1, nyq - 2, 1.0),
      highHz: clampFinite(cf.highHz, 2, nyq - 1, 40.0),
      notchHz: clampFinite(cf.notchHz, 0, nyq - 1, 60.0),
      icaEnabled: Boolean(cf.icaEnabled),
      icaPreset: String(cf.icaPreset ?? 'Ocular / Blinks (IC0)').slice(0, 80),
    },
    sqi: {
      aggregateSqi: clampFinite(sq.aggregateSqi, 0, 100, 85),
      goodCount: Math.round(clampFinite(sq.goodCount, 0, 256, 60)),
      warnCount: Math.round(clampFinite(sq.warnCount, 0, 256, 4)),
      badCount: Math.round(clampFinite(sq.badCount, 0, 256, 0)),
      activeFlags: Array.isArray(sq.activeFlags)
        ? sq.activeFlags.slice(0, 12).map((f) => String(f).slice(0, 32))
        : [],
      maxLineNoiseRatio: clampFinite(sq.maxLineNoiseRatio, 0, 1, 0.05),
      maxEmgRatio: clampFinite(sq.maxEmgRatio, 0, 10, 0.2),
      maxBlinkKurtosis: clampFinite(sq.maxBlinkKurtosis, -3, 100, 2.0),
      badChannels: Array.isArray(sq.badChannels)
        ? sq.badChannels.slice(0, 16).map((c) => String(c).slice(0, 16))
        : [],
    },
    bandPowers: {
      delta: clampFinite(bp.delta, 0, 100, 20),
      theta: clampFinite(bp.theta, 0, 100, 20),
      alphaMu: clampFinite(bp.alphaMu, 0, 100, 25),
      beta: clampFinite(bp.beta, 0, 100, 25),
      gamma: clampFinite(bp.gamma, 0, 100, 10),
    },
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'neuromap-server' });
  });

  app.post('/api/ai/recommend-filters', async (req, res) => {
    const telemetry = validateTelemetry(req.body);
    if (!telemetry) {
      return res.status(400).json({ error: 'Invalid EEG telemetry payload.' });
    }

    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error:
          'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
      });
    }

    const nyq = telemetry.sfreq * 0.5;
    const maxSafeHigh = Math.max(10, Math.floor(nyq - 2));
    const prompt = [
      'Analyze this live EEG recording telemetry and recommend 3 distinct, scientifically grounded DSP filter & ICA pipelines ranked from best overall match to alternative trade-offs.',
      `Sampling rate: ${telemetry.sfreq} Hz (Nyquist: ${nyq.toFixed(1)} Hz; all highHz and notchHz MUST be strictly below ${maxSafeHigh} Hz).`,
      `Channel count: ${telemetry.nChannels} | Source: ${telemetry.sourceName}`,
      `Primary decoding goal: ${telemetry.taskGoal}`,
      `Current active filters: Bandpass ${telemetry.currentFilters.lowHz}–${telemetry.currentFilters.highHz} Hz, Notch ${telemetry.currentFilters.notchHz} Hz, FastICA ${telemetry.currentFilters.icaEnabled ? `ON (${telemetry.currentFilters.icaPreset})` : 'OFF'}.`,
      `Signal Quality (SQI): ${telemetry.sqi.aggregateSqi.toFixed(1)}/100 (Good=${telemetry.sqi.goodCount}, Warn=${telemetry.sqi.warnCount}, Bad=${telemetry.sqi.badCount}).`,
      `Detected artifact metrics: Active flags=[${telemetry.sqi.activeFlags.join(', ') || 'None'}], Max 60Hz line-noise ratio=${(telemetry.sqi.maxLineNoiseRatio * 100).toFixed(1)}%, Max EMG (30-50Hz/8-30Hz) ratio=${telemetry.sqi.maxEmgRatio.toFixed(2)}, Max blink kurtosis=${telemetry.sqi.maxBlinkKurtosis.toFixed(2)}, Bad channels=[${telemetry.sqi.badChannels.join(', ') || 'None'}].`,
      `Relative PSD Band Powers: Delta=${telemetry.bandPowers.delta.toFixed(1)}%, Theta=${telemetry.bandPowers.theta.toFixed(1)}%, Alpha/Mu=${telemetry.bandPowers.alphaMu.toFixed(1)}%, Beta=${telemetry.bandPowers.beta.toFixed(1)}%, Gamma=${telemetry.bandPowers.gamma.toFixed(1)}%.`,
      'Valid icaPreset values are strictly one of: "Ocular / Blinks (IC0)", "Ocular + Saccades (IC0, IC1)", "Aggressive EOG + EMG (IC0, IC1, IC2)".',
      'Keep rationales concise, empirical, and directly tied to the measured telemetry numbers.',
    ].join('\n');

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction:
          'You are a senior clinical neurophysiologist and BCI signal processing engineer specializing in EEG DSP, FastICA artifact rejection, Motor Imagery (mu/beta ERD), and Meta UniversalBrain preprocessing. Always return valid JSON matching the exact schema.',
        input: prompt,
        generation_config: {
          thinking_level: 'low',
        },
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              diagnosisSummary: {
                type: 'string',
                description:
                  '1-2 sentence diagnostic summary of the current EEG signal quality and dominant noise sources.',
              },
              recommendations: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    id: { type: 'string' },
                    title: { type: 'string' },
                    targetUseCase: { type: 'string' },
                    lowHz: { type: 'number' },
                    highHz: { type: 'number' },
                    notchHz: { type: 'number' },
                    icaEnabled: { type: 'boolean' },
                    icaPreset: { type: 'string' },
                    expectedSnrGainDb: { type: 'number' },
                    rationale: { type: 'string' },
                    tradeoff: { type: 'string' },
                  },
                  required: [
                    'id',
                    'title',
                    'targetUseCase',
                    'lowHz',
                    'highHz',
                    'notchHz',
                    'icaEnabled',
                    'icaPreset',
                    'expectedSnrGainDb',
                    'rationale',
                    'tradeoff',
                  ],
                },
              },
            },
            required: ['diagnosisSummary', 'recommendations'],
          },
        },
      });

      const text = interaction.output_text?.trim();
      if (!text) {
        return res.status(502).json({ error: 'Empty response from Gemini filter advisor.' });
      }
      const parsed = JSON.parse(text) as {
        diagnosisSummary: string;
        recommendations: Array<{
          id: string;
          title: string;
          targetUseCase: string;
          lowHz: number;
          highHz: number;
          notchHz: number;
          icaEnabled: boolean;
          icaPreset: string;
          expectedSnrGainDb: number;
          rationale: string;
          tradeoff: string;
        }>;
      };

      const validPresets = new Set([
        'Ocular / Blinks (IC0)',
        'Ocular + Saccades (IC0, IC1)',
        'Aggressive EOG + EMG (IC0, IC1, IC2)',
      ]);

      const sanitized = (parsed.recommendations || []).slice(0, 4).map((rec, idx) => {
        const low = clampFinite(rec.lowHz, 0.2, Math.min(20, maxSafeHigh - 4), 1.0);
        const high = clampFinite(rec.highHz, low + 2, maxSafeHigh, Math.min(40, maxSafeHigh));
        const notch = clampFinite(rec.notchHz, 45, Math.min(65, maxSafeHigh), Math.min(60, maxSafeHigh));
        return {
          id: String(rec.id || `rec-${idx + 1}`),
          title: String(rec.title || 'Recommended DSP Preset'),
          targetUseCase: String(rec.targetUseCase || telemetry.taskGoal),
          lowHz: Number(low.toFixed(1)),
          highHz: Number(high.toFixed(1)),
          notchHz: Number(notch.toFixed(1)),
          icaEnabled: Boolean(rec.icaEnabled),
          icaPreset: validPresets.has(rec.icaPreset) ? rec.icaPreset : 'Ocular / Blinks (IC0)',
          expectedSnrGainDb: Number(clampFinite(rec.expectedSnrGainDb, 0, 24, 4.5).toFixed(1)),
          rationale: String(rec.rationale || ''),
          tradeoff: String(rec.tradeoff || ''),
        };
      });

      return res.json({
        diagnosisSummary: String(parsed.diagnosisSummary || ''),
        recommendations: sanitized,
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unknown Gemini API error';
      console.error('[Neuromap AI Filter Advisor Error]', msg);
      return res.status(502).json({
        error: `AI Filter Advisor request failed: ${msg}`,
      });
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[Neuromap] Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[Neuromap] Failed to start server:', err);
  process.exit(1);
});
