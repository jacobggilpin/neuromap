import {
  EVENT_COLOR_MAP,
  normalizeChannelName,
  StimulusEvent,
} from './config';

export interface ParsedEEGFile {
  sourceName: string;
  format: 'EDF' | 'CSV';
  sfreq: number;
  channelNames: string[];
  rawChannels: Float32Array[]; // Each channel in microvolts (µV)
  nSamples: number;
  duration: number;
  events: StimulusEvent[];
}

const MAX_FILE_BYTES = 120 * 1024 * 1024; // 120 MB safety guard
const MAX_SAMPLES_PER_CH = 120_000; // Cap ~12.5 min @ 160 Hz to keep browser responsive

function readAscii(bytes: Uint8Array, start: number, len: number): string {
  let out = '';
  const end = Math.min(bytes.length, start + len);
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out.trim();
}

/**
 * Pure TypeScript Binary EDF / EDF+ Parser
 * Reads standard 256-byte EDF header + ns*256 channel headers + interleaved 16-bit int data records.
 */
export function parseEDFBuffer(buffer: ArrayBuffer, fileName: string): ParsedEEGFile {
  if (buffer.byteLength > MAX_FILE_BYTES) {
    throw new Error('EDF file exceeds 120 MB browser limit.');
  }
  if (buffer.byteLength < 512) {
    throw new Error('Invalid EDF file: file is too small to contain an EDF header.');
  }

  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  const headerBytes = parseInt(readAscii(bytes, 184, 8), 10);
  const numRecordsRaw = parseInt(readAscii(bytes, 236, 8), 10);
  const recordDuration = parseFloat(readAscii(bytes, 244, 8));
  const numSignals = parseInt(readAscii(bytes, 252, 4), 10);

  if (
    !Number.isFinite(headerBytes) ||
    !Number.isFinite(numSignals) ||
    numSignals <= 0 ||
    numSignals > 256
  ) {
    throw new Error('Malformed EDF header: invalid channel or header byte count.');
  }
  if (!Number.isFinite(recordDuration) || recordDuration <= 0) {
    throw new Error('Malformed EDF header: invalid data record duration.');
  }

  const labels: string[] = [];
  const physDims: string[] = [];
  const physMins: number[] = [];
  const physMaxs: number[] = [];
  const digMins: number[] = [];
  const digMaxs: number[] = [];
  const samplesPerRecord: number[] = [];

  const ns = numSignals;
  let offset = 256;
  for (let i = 0; i < ns; i++) labels.push(readAscii(bytes, offset + i * 16, 16));
  offset += ns * 16; // transducer
  offset += ns * 80;
  for (let i = 0; i < ns; i++) physDims.push(readAscii(bytes, offset + i * 8, 8));
  offset += ns * 8;
  for (let i = 0; i < ns; i++) physMins.push(parseFloat(readAscii(bytes, offset + i * 8, 8)) || -100);
  offset += ns * 8;
  for (let i = 0; i < ns; i++) physMaxs.push(parseFloat(readAscii(bytes, offset + i * 8, 8)) || 100);
  offset += ns * 8;
  for (let i = 0; i < ns; i++) digMins.push(parseFloat(readAscii(bytes, offset + i * 8, 8)) || -32768);
  offset += ns * 8;
  for (let i = 0; i < ns; i++) digMaxs.push(parseFloat(readAscii(bytes, offset + i * 8, 8)) || 32767);
  offset += ns * 8;
  offset += ns * 80; // prefiltering
  for (let i = 0; i < ns; i++) {
    samplesPerRecord.push(parseInt(readAscii(bytes, offset + i * 8, 8), 10) || 0);
  }

  const bytesPerRecord = samplesPerRecord.reduce((acc, s) => acc + s * 2, 0);
  if (bytesPerRecord <= 0) {
    throw new Error('Malformed EDF file: zero samples per record.');
  }

  const availableDataBytes = Math.max(0, buffer.byteLength - headerBytes);
  const maxRecordsInBuffer = Math.floor(availableDataBytes / bytesPerRecord);
  const totalRecords =
    numRecordsRaw > 0 ? Math.min(numRecordsRaw, maxRecordsInBuffer) : maxRecordsInBuffer;

  if (totalRecords <= 0) {
    throw new Error('EDF file contains no readable data records.');
  }

  // Identify EEG channels vs EDF Annotations
  const eegIndices: number[] = [];
  let annIndex = -1;
  for (let i = 0; i < ns; i++) {
    if (/annotation/i.test(labels[i])) {
      annIndex = i;
    } else if (samplesPerRecord[i] > 0) {
      eegIndices.push(i);
    }
  }

  if (eegIndices.length === 0) {
    throw new Error('No EEG signal channels found in EDF file.');
  }

  const primarySpr = samplesPerRecord[eegIndices[0]];
  const sfreq = primarySpr / recordDuration;
  const maxRecsByCap = Math.max(1, Math.floor(MAX_SAMPLES_PER_CH / Math.max(1, primarySpr)));
  const recsToRead = Math.min(totalRecords, maxRecsByCap);
  const nSamples = recsToRead * primarySpr;

  // Keep channels matching primary sampling rate (up to 64 channels)
  const keptIndices = eegIndices
    .filter((idx) => samplesPerRecord[idx] === primarySpr)
    .slice(0, 64);

  const channelNames = keptIndices.map((idx) => normalizeChannelName(labels[idx]));
  const rawChannels = keptIndices.map(() => new Float32Array(nSamples));

  const gains = keptIndices.map((idx) => {
    const digSpan = digMaxs[idx] - digMins[idx] || 1;
    const physSpan = physMaxs[idx] - physMins[idx] || 1;
    const dim = physDims[idx].toLowerCase();
    // Convert mV -> µV or V -> µV automatically
    let unitScale = 1.0;
    if (dim === 'v' || dim === 'volt' || dim === 'volts') unitScale = 1e6;
    else if (dim === 'mv') unitScale = 1e3;
    return {
      slope: (physSpan / digSpan) * unitScale,
      offset: (physMins[idx] - (physSpan / digSpan) * digMins[idx]) * unitScale,
    };
  });

  const events: StimulusEvent[] = [];
  const keptIndexToOutIdx = new Map<number, number>();
  keptIndices.forEach((sigIdx, outIdx) => keptIndexToOutIdx.set(sigIdx, outIdx));

  let cursor = headerBytes;
  for (let r = 0; r < recsToRead; r++) {
    for (let sigIdx = 0; sigIdx < ns; sigIdx++) {
      const spr = samplesPerRecord[sigIdx];
      const sigBytes = spr * 2;
      if (cursor + sigBytes > buffer.byteLength) break;

      const outIdx = keptIndexToOutIdx.get(sigIdx);
      if (outIdx !== undefined) {
        const dest = rawChannels[outIdx];
        const { slope, offset: off } = gains[outIdx];
        const baseSample = r * spr;
        for (let s = 0; s < spr; s++) {
          const dig = view.getInt16(cursor + s * 2, true);
          dest[baseSample + s] = dig * slope + off;
        }
      } else if (sigIdx === annIndex) {
        // Basic EDF+ TAL annotation parser for T0/T1/T2 or custom markers
        const talStr = readAscii(bytes, cursor, sigBytes);
        const matches = talStr.matchAll(/([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x14\x00]+)/g);
        for (const m of matches) {
          const onset = parseFloat(m[1]);
          const dur = m[2] ? parseFloat(m[2]) : 3.5;
          const desc = m[3].trim();
          if (Number.isFinite(onset) && desc && onset < recsToRead * recordDuration) {
            const eid = EVENT_COLOR_MAP[desc] ? desc : desc.startsWith('T1') ? 'T1' : desc.startsWith('T2') ? 'T2' : 'T0';
            events.push({
              eventId: eid,
              label: EVENT_COLOR_MAP[eid]?.name || desc,
              startTime: Math.max(0, onset),
              endTime: Math.min(recsToRead * recordDuration, onset + Math.max(0.5, dur)),
              startSample: Math.max(0, Math.round(onset * sfreq)),
              endSample: Math.min(nSamples, Math.round((onset + Math.max(0.5, dur)) * sfreq)),
            });
          }
        }
      }
      cursor += sigBytes;
    }
  }

  const duration = nSamples / sfreq;
  return {
    sourceName: fileName,
    format: 'EDF',
    sfreq,
    channelNames,
    rawChannels,
    nSamples,
    duration,
    events: events.length > 0 ? events : generateFallbackEvents(duration, sfreq),
  };
}

/**
 * Pure TypeScript CSV EEG Parser
 * Supports Neuromap exported CSVs, OpenBCI CSVs, and generic headered multi-channel CSVs.
 */
export function parseCSVText(text: string, fileName: string): ParsedEEGFile {
  if (text.length > MAX_FILE_BYTES) {
    throw new Error('CSV file exceeds 120 MB browser limit.');
  }

  const rawLines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('%') && !l.startsWith('#'));

  if (rawLines.length < 16) {
    throw new Error('CSV file has too few rows to form an EEG recording (need at least 16 rows).');
  }

  const delimiter = rawLines[0].includes('\t') ? '\t' : ',';
  const firstCols = rawLines[0].split(delimiter).map((s) => s.trim());
  const hasHeader = firstCols.some((c) => Number.isNaN(Number(c)));
  const headerCols = hasHeader
    ? firstCols
    : firstCols.map((_, i) => `Ch${i + 1}`);

  const dataStartRow = hasHeader ? 1 : 0;
  const maxRows = Math.min(rawLines.length - dataStartRow, MAX_SAMPLES_PER_CH);

  let timeColIdx = -1;
  const signalColIndices: number[] = [];
  const channelNames: string[] = [];

  headerCols.forEach((col, idx) => {
    const lower = col.toLowerCase();
    if (
      lower === 'time' ||
      lower === 'time_sec' ||
      lower === 'timestamp' ||
      lower === 't'
    ) {
      timeColIdx = idx;
      return;
    }
    if (
      lower === 'sample' ||
      lower === 'sample_index' ||
      lower === 'index' ||
      lower === 'marker' ||
      lower === 'event'
    ) {
      return;
    }
    if (signalColIndices.length < 64) {
      signalColIndices.push(idx);
      channelNames.push(normalizeChannelName(col));
    }
  });

  if (signalColIndices.length === 0) {
    throw new Error('No numeric EEG channel columns found in CSV file.');
  }

  const rawChannels = signalColIndices.map(() => new Float32Array(maxRows));
  let firstT = NaN;
  let lastT = NaN;
  let peakAbs = 0;

  for (let r = 0; r < maxRows; r++) {
    const parts = rawLines[dataStartRow + r].split(delimiter);
    if (timeColIdx >= 0 && parts[timeColIdx] !== undefined) {
      const tv = parseFloat(parts[timeColIdx]);
      if (Number.isFinite(tv)) {
        if (Number.isNaN(firstT)) firstT = tv;
        lastT = tv;
      }
    }
    for (let c = 0; c < signalColIndices.length; c++) {
      const v = parseFloat(parts[signalColIndices[c]] ?? '0');
      const finiteV = Number.isFinite(v) ? v : 0;
      rawChannels[c][r] = finiteV;
      const a = Math.abs(finiteV);
      if (a > peakAbs) peakAbs = a;
    }
  }

  // Auto-detect Volts -> microvolts if amplitudes look like raw Volts (< 0.01)
  if (peakAbs > 0 && peakAbs < 0.01) {
    for (let c = 0; c < rawChannels.length; c++) {
      const arr = rawChannels[c];
      for (let i = 0; i < arr.length; i++) arr[i] *= 1e6;
    }
  }

  let sfreq = 160.0;
  if (Number.isFinite(firstT) && Number.isFinite(lastT) && lastT > firstT) {
    const est = (maxRows - 1) / (lastT - firstT);
    if (est >= 32 && est <= 2048) {
      sfreq = Math.round(est);
    }
  }

  const duration = maxRows / sfreq;
  return {
    sourceName: fileName,
    format: 'CSV',
    sfreq,
    channelNames,
    rawChannels,
    nSamples: maxRows,
    duration,
    events: generateFallbackEvents(duration, sfreq),
  };
}

export function generateFallbackEvents(duration: number, sfreq: number): StimulusEvent[] {
  const events: StimulusEvent[] = [];
  const cycle: Array<[string, number]> = [
    ['T0', 4.0],
    ['T1', 4.0],
    ['T0', 4.0],
    ['T2', 4.0],
  ];
  let currT = Math.min(2.0, duration * 0.05);
  let idx = 0;
  while (currT < duration - 2.0) {
    const [eid, dur] = cycle[idx % cycle.length];
    const endT = Math.min(duration, currT + dur);
    events.push({
      eventId: eid,
      label: EVENT_COLOR_MAP[eid]?.name ?? eid,
      startTime: currT,
      endTime: endT,
      startSample: Math.floor(currT * sfreq),
      endSample: Math.floor(endT * sfreq),
    });
    currT += dur;
    idx++;
  }
  return events;
}
