export const STANDARD_64_CHANNELS: string[] = [
  'Fp1', 'Fpz', 'Fp2',
  'AF7', 'AF3', 'AFz', 'AF4', 'AF8',
  'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
  'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8',
  'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
  'T9', 'T10',
  'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8',
  'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
  'PO7', 'PO3', 'POz', 'PO4', 'PO8',
  'O1', 'Oz', 'O2',
  'Iz',
];

export const DEFAULT_SELECTED_CHANNELS: string[] = ['Fp1', 'C3', 'Cz', 'C4', 'O1'];

export const LEFT_MOTOR_ROI: string[] = ['C3', 'FC3', 'CP3', 'C1'];
export const RIGHT_MOTOR_ROI: string[] = ['C4', 'FC4', 'CP4', 'C2'];

export const PALETTE_COLORS: string[] = [
  '#4285F4', '#34A853', '#FBBC04', '#EA4335', '#00ACC1', '#AB47BC',
  '#26A69A', '#FF7043', '#5C6BC0', '#EC407A', '#66BB6A', '#29B6F6',
  '#FFA726', '#8D6E63', '#7E57C2', '#26C6DA', '#9CCC65', '#EF5350',
  '#42A5F5', '#FFCA28', '#78909C', '#D4E157', '#FF8A65', '#BA68C8',
];

export interface EventStyle {
  name: string;
  bgDark: string;
  bgLight: string;
  border: string;
  text: string;
}

export const EVENT_COLOR_MAP: Record<string, EventStyle> = {
  T0: {
    name: 'Rest',
    bgDark: 'rgba(138, 180, 248, 0.14)',
    bgLight: 'rgba(26, 115, 232, 0.12)',
    border: '#4285F4',
    text: '#8AB4F8',
  },
  T1: {
    name: 'Left Fist',
    bgDark: 'rgba(52, 211, 153, 0.20)',
    bgLight: 'rgba(13, 148, 136, 0.16)',
    border: '#10B981',
    text: '#34D399',
  },
  T2: {
    name: 'Right Fist',
    bgDark: 'rgba(251, 191, 36, 0.20)',
    bgLight: 'rgba(217, 119, 6, 0.16)',
    border: '#F59E0B',
    text: '#FBBF24',
  },
};

export interface StimulusEvent {
  eventId: string;
  label: string;
  startTime: number;
  endTime: number;
  startSample: number;
  endSample: number;
}

export const MONTAGE_2D_COORDS: Record<string, [number, number]> = {
  Fp1: [-0.30, 0.85], Fpz: [0.00, 0.88], Fp2: [0.30, 0.85],
  AF7: [-0.60, 0.70], AF3: [-0.35, 0.68], AFz: [0.00, 0.70], AF4: [0.35, 0.68], AF8: [0.60, 0.70],
  F7: [-0.75, 0.50], F5: [-0.52, 0.48], F3: [-0.32, 0.47], F1: [-0.12, 0.46],
  Fz: [0.00, 0.46], F2: [0.12, 0.46], F4: [0.32, 0.47], F6: [0.52, 0.48], F8: [0.75, 0.50],
  FT7: [-0.85, 0.25], FC5: [-0.62, 0.24], FC3: [-0.38, 0.24], FC1: [-0.15, 0.24],
  FCz: [0.00, 0.24], FC2: [0.15, 0.24], FC4: [0.38, 0.24], FC6: [0.62, 0.24], FT8: [0.85, 0.25],
  T7: [-0.90, 0.00], C5: [-0.68, 0.00], C3: [-0.45, 0.00], C1: [-0.20, 0.00],
  Cz: [0.00, 0.00], C2: [0.20, 0.00], C4: [0.45, 0.00], C6: [0.68, 0.00], T8: [0.90, 0.00],
  T9: [-0.96, -0.12], T10: [0.96, -0.12],
  TP7: [-0.85, -0.25], CP5: [-0.62, -0.24], CP3: [-0.38, -0.24], CP1: [-0.15, -0.24],
  CPz: [0.00, -0.24], CP2: [0.15, -0.24], CP4: [0.38, -0.24], CP6: [0.62, -0.24], TP8: [0.85, -0.25],
  P7: [-0.75, -0.50], P5: [-0.52, -0.48], P3: [-0.32, -0.47], P1: [-0.12, -0.46],
  Pz: [0.00, -0.46], P2: [0.12, -0.46], P4: [0.32, -0.47], P6: [0.52, -0.48], P8: [0.75, -0.50],
  PO7: [-0.60, -0.70], PO3: [-0.35, -0.68], POz: [0.00, -0.70], PO4: [0.35, -0.68], PO8: [0.60, -0.70],
  O1: [-0.30, -0.85], Oz: [0.00, -0.88], O2: [0.30, -0.85], Iz: [0.00, -0.96],
};

// Classic 10-20 aliases so uploaded consumer/clinical EDFs normalize smoothly
const CHANNEL_ALIASES: Record<string, string> = {
  T3: 'T7',
  T4: 'T8',
  T5: 'P7',
  T6: 'P8',
  A1: 'T9',
  A2: 'T10',
  M1: 'T9',
  M2: 'T10',
};

const CANONICAL_UPPER_MAP = new Map<string, string>(
  STANDARD_64_CHANNELS.map((ch) => [ch.toUpperCase(), ch])
);

export function normalizeChannelName(raw: string): string {
  let cleaned = raw
    .trim()
    .replace(/^EEG\s+/i, '')
    .replace(/[-_](REF|LE|AR|AVG|M1|M2|A1|A2)$/i, '')
    .replace(/\.+$/g, '')
    .trim();
  const upper = cleaned.toUpperCase();
  if (CANONICAL_UPPER_MAP.has(upper)) {
    return CANONICAL_UPPER_MAP.get(upper)!;
  }
  if (CHANNEL_ALIASES[upper]) {
    return CHANNEL_ALIASES[upper];
  }
  return cleaned || raw.trim();
}

export const BILATERAL_PAIRS: Array<[string, string]> = [
  ['Fp1', 'Fp2'], ['AF7', 'AF8'], ['AF3', 'AF4'], ['F7', 'F8'], ['F5', 'F6'],
  ['F3', 'F4'], ['F1', 'F2'], ['FT7', 'FT8'], ['FC5', 'FC6'], ['FC3', 'FC4'],
  ['FC1', 'FC2'], ['T7', 'T8'], ['C5', 'C6'], ['C3', 'C4'], ['C1', 'C2'],
  ['T9', 'T10'], ['TP7', 'TP8'], ['CP5', 'CP6'], ['CP3', 'CP4'], ['CP1', 'CP2'],
  ['P7', 'P8'], ['P5', 'P6'], ['P3', 'P4'], ['P1', 'P2'], ['PO7', 'PO8'],
  ['PO3', 'PO4'], ['O1', 'O2'],
];

export const MIDLINE_CHANNELS: string[] = [
  'Fpz', 'AFz', 'Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'POz', 'Oz', 'Iz',
];

export const ICA_PRESETS = [
  'Ocular / Blinks (IC0)',
  'Ocular + Saccades (IC0, IC1)',
  'Aggressive EOG + EMG (IC0, IC1, IC2)',
] as const;

export type IcaPreset = (typeof ICA_PRESETS)[number];

// Unified Coolwarm Diverging LUT (256 x RGBA):
// -V Deep Blue (#1E88E5) -> Cyan (#00E5FF) -> Neutral 0V (#1B202C) -> Coral (#FF6E40) -> +V Crimson (#E53935)
const COLORMAP_STOPS = [0.0, 0.25, 0.5, 0.75, 1.0];
const COLORMAP_RGBA: Array<[number, number, number, number]> = [
  [30, 136, 229, 245],
  [0, 229, 255, 232],
  [27, 32, 44, 215],
  [255, 110, 64, 232],
  [229, 57, 53, 245],
];

function buildLut256(stops: number[], colors: Array<[number, number, number, number]>): Uint8Array {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let seg = 0;
    while (seg < stops.length - 2 && t > stops[seg + 1]) {
      seg++;
    }
    const localT = (t - stops[seg]) / Math.max(1e-6, stops[seg + 1] - stops[seg]);
    const c0 = colors[seg];
    const c1 = colors[seg + 1];
    lut[i * 4 + 0] = Math.round(c0[0] + (c1[0] - c0[0]) * localT);
    lut[i * 4 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * localT);
    lut[i * 4 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * localT);
    lut[i * 4 + 3] = Math.round(c0[3] + (c1[3] - c0[3]) * localT);
  }
  return lut;
}

export const UNIFIED_LUT_256 = buildLut256(COLORMAP_STOPS, COLORMAP_RGBA);

export function sampleCoolwarmRgb01(norm: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, norm));
  const idx = Math.round(clamped * 255) * 4;
  return [
    UNIFIED_LUT_256[idx] / 255,
    UNIFIED_LUT_256[idx + 1] / 255,
    UNIFIED_LUT_256[idx + 2] / 255,
  ];
}

// Verified 10-Subject PhysioNet EEGMMIDB Run-Wise Leaderboard (from Neuromap benchmarks/eegmmidb_leaderboard.json)
export interface DecoderBenchmarkSummary {
  name: string;
  decoderId: string;
  meanAccPct: number;
  stdAccPct: number;
  meanItr: number;
  stdItr: number;
  meanKappa: number;
  meanBrier: number;
  medLatencyMs: number;
  subjectAccs: number[];
}

export const EEGMMIDB_LEADERBOARD: DecoderBenchmarkSummary[] = [
  {
    name: 'Riemannian TS (no EA)',
    decoderId: 'riemannian_ts',
    meanAccPct: 66.0,
    stdAccPct: 14.97,
    meanItr: 4.6,
    stdItr: 6.01,
    meanKappa: 0.307,
    meanBrier: 0.451,
    medLatencyMs: 5.07,
    subjectAccs: [75.6, 91.1, 55.6, 71.1, 53.3, 44.4, 88.9, 68.9, 57.8, 53.3],
  },
  {
    name: 'CSP+LDA',
    decoderId: 'csp_lda',
    meanAccPct: 65.33,
    stdAccPct: 14.31,
    meanItr: 4.37,
    stdItr: 6.99,
    meanKappa: 0.299,
    meanBrier: 0.589,
    medLatencyMs: 1.34,
    subjectAccs: [60.0, 91.1, 55.6, 51.1, 62.2, 53.3, 93.3, 62.2, 55.6, 68.9],
  },
  {
    name: 'Riemannian TS + EA',
    decoderId: 'riemannian_ts_ea',
    meanAccPct: 63.56,
    stdAccPct: 14.17,
    meanItr: 3.71,
    stdItr: 5.8,
    meanKappa: 0.259,
    meanBrier: 0.453,
    medLatencyMs: 5.59,
    subjectAccs: [66.7, 91.1, 51.1, 64.4, 48.9, 51.1, 86.7, 66.7, 53.3, 55.6],
  },
  {
    name: 'FBCSP (9-band)',
    decoderId: 'fbcsp',
    meanAccPct: 59.33,
    stdAccPct: 12.65,
    meanItr: 2.45,
    stdItr: 5.7,
    meanKappa: 0.172,
    meanBrier: 0.793,
    medLatencyMs: 8.15,
    subjectAccs: [66.7, 62.2, 46.7, 51.1, 60.0, 55.6, 93.3, 53.3, 51.1, 53.3],
  },
];
