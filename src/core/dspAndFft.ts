// Zero-phase IIR Biquad Butterworth Bandpass + Notch DSP & Fast Radix-2 FFT PSD Engine

export interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

export interface DspFilterConfig {
  lowHz: number;
  highHz: number;
  notchHz: number;
}

export interface PsdResult {
  freqs: Float32Array;
  powerDb: Float32Array;
  powerLinear: Float32Array;
  bandPowersPct: {
    delta: number;
    theta: number;
    alphaMu: number;
    beta: number;
    gamma: number;
  };
  peakFreqHz: number;
}

export function designHighpassBiquad(cutoffHz: number, sfreq: number, q = Math.SQRT1_2): BiquadCoeffs {
  const w0 = (2 * Math.PI * cutoffHz) / sfreq;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: (1 + cosW0) / 2 / a0,
    b1: -(1 + cosW0) / a0,
    b2: (1 + cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

export function designLowpassBiquad(cutoffHz: number, sfreq: number, q = Math.SQRT1_2): BiquadCoeffs {
  const w0 = (2 * Math.PI * cutoffHz) / sfreq;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: (1 - cosW0) / 2 / a0,
    b1: (1 - cosW0) / a0,
    b2: (1 - cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

export function designNotchBiquad(notchHz: number, sfreq: number, q = 25.0): BiquadCoeffs {
  const w0 = (2 * Math.PI * notchHz) / sfreq;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: 1 / a0,
    b1: (-2 * cosW0) / a0,
    b2: 1 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

function applyBiquadForward(input: Float32Array, out: Float32Array, c: BiquadCoeffs): void {
  const n = input.length;
  let x1 = input[0];
  let x2 = input[0];
  let y1 = input[0];
  let y2 = input[0];
  const { b0, b1, b2, a1, a2 } = c;
  for (let i = 0; i < n; i++) {
    const x0 = input[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    out[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
}

function applyBiquadReverse(input: Float32Array, out: Float32Array, c: BiquadCoeffs): void {
  const n = input.length;
  let x1 = input[n - 1];
  let x2 = input[n - 1];
  let y1 = input[n - 1];
  let y2 = input[n - 1];
  const { b0, b1, b2, a1, a2 } = c;
  for (let i = n - 1; i >= 0; i--) {
    const x0 = input[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    out[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
}

export function zeroPhaseFilterChannel(
  raw: Float32Array,
  sfreq: number,
  cfg: DspFilterConfig
): Float32Array {
  const n = raw.length;
  if (n < 8) return new Float32Array(raw);
  const nyq = sfreq * 0.5;

  // Remove channel DC mean first to eliminate edge ringing
  let mean = 0;
  for (let i = 0; i < n; i++) mean += raw[i];
  mean /= n;

  const bufA = new Float32Array(n);
  const bufB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = raw[i] - mean;
    bufA[i] = Number.isFinite(v) ? v : 0;
  }

  const sections: BiquadCoeffs[] = [];
  if (cfg.lowHz > 0.05 && cfg.lowHz < nyq - 0.5) {
    sections.push(designHighpassBiquad(cfg.lowHz, sfreq));
  }
  if (cfg.highHz > cfg.lowHz + 0.5 && cfg.highHz < nyq - 0.5) {
    sections.push(designLowpassBiquad(cfg.highHz, sfreq));
  }
  if (cfg.notchHz > 1.0 && cfg.notchHz < nyq - 0.5) {
    sections.push(designNotchBiquad(cfg.notchHz, sfreq, 22.0));
  }

  for (const sec of sections) {
    applyBiquadForward(bufA, bufB, sec);
    applyBiquadReverse(bufB, bufA, sec);
  }
  return bufA;
}

// Evaluate theoretical zero-phase magnitude-squared response |H(f)|^4 for AI filter before/after preview
function biquadMagSq(c: BiquadCoeffs, freqHz: number, sfreq: number): number {
  const w = (2 * Math.PI * freqHz) / sfreq;
  const cw = Math.cos(w);
  const sw = Math.sin(w);
  const c2w = Math.cos(2 * w);
  const s2w = Math.sin(2 * w);
  const numRe = c.b0 + c.b1 * cw + c.b2 * c2w;
  const numIm = -c.b1 * sw - c.b2 * s2w;
  const denRe = 1 + c.a1 * cw + c.a2 * c2w;
  const denIm = -c.a1 * sw - c.a2 * s2w;
  const numSq = numRe * numRe + numIm * numIm;
  const denSq = Math.max(1e-12, denRe * denRe + denIm * denIm);
  return numSq / denSq;
}

export function computeFilterTransferGain(
  freqs: Float32Array,
  sfreq: number,
  cfg: DspFilterConfig
): Float32Array {
  const nyq = sfreq * 0.5;
  const sections: BiquadCoeffs[] = [];
  if (cfg.lowHz > 0.05 && cfg.lowHz < nyq - 0.5) {
    sections.push(designHighpassBiquad(cfg.lowHz, sfreq));
  }
  if (cfg.highHz > cfg.lowHz + 0.5 && cfg.highHz < nyq - 0.5) {
    sections.push(designLowpassBiquad(cfg.highHz, sfreq));
  }
  if (cfg.notchHz > 1.0 && cfg.notchHz < nyq - 0.5) {
    sections.push(designNotchBiquad(cfg.notchHz, sfreq, 22.0));
  }

  const out = new Float32Array(freqs.length);
  for (let i = 0; i < freqs.length; i++) {
    let g = 1.0;
    for (const sec of sections) {
      const m2 = biquadMagSq(sec, freqs[i], sfreq);
      g *= m2 * m2; // Forward + backward zero-phase squares |H|^2 -> |H|^4 power gain
    }
    out[i] = Math.max(1e-5, Math.min(1.5, g));
  }
  return out;
}

// Fast in-place Cooley-Tukey Radix-2 FFT
export function fftRadix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    const wStepRe = Math.cos(step);
    const wStepIm = Math.sin(step);
    for (let i = 0; i < n; i += size) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < half; k++) {
        const idxA = i + k;
        const idxB = idxA + half;
        const tRe = wRe * re[idxB] - wIm * im[idxB];
        const tIm = wRe * im[idxB] + wIm * re[idxB];
        re[idxB] = re[idxA] - tRe;
        im[idxB] = im[idxA] - tIm;
        re[idxA] += tRe;
        im[idxA] += tIm;
        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }
}

export function computeRealSpectrum(
  signal: Float32Array | Float64Array,
  sfreq: number
): { freqs: Float32Array; power: Float32Array } {
  const len = signal.length;
  let nfft = 64;
  while (nfft < len && nfft < 1024) nfft <<= 1;
  if (nfft > len && nfft > 64) {
    // Zero-pad cleanly to next power of 2
  }
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);

  let mean = 0;
  for (let i = 0; i < len; i++) mean += signal[i];
  mean /= Math.max(1, len);

  const count = Math.min(len, nfft);
  let winNorm = 0;
  for (let i = 0; i < count; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, count - 1)));
    re[i] = (signal[i] - mean) * w;
    winNorm += w * w;
  }

  fftRadix2(re, im);

  const nBins = (nfft >> 1) + 1;
  const freqs = new Float32Array(nBins);
  const power = new Float32Array(nBins);
  const scale = 2.0 / Math.max(1e-9, sfreq * winNorm);

  for (let k = 0; k < nBins; k++) {
    freqs[k] = (k * sfreq) / nfft;
    const magSq = re[k] * re[k] + im[k] * im[k];
    power[k] = magSq * scale;
  }
  return { freqs, power };
}

export function computeMultiChannelPsd(
  channels: Float32Array[],
  sfreq: number
): PsdResult {
  if (channels.length === 0 || channels[0].length < 8) {
    return {
      freqs: new Float32Array([0, 10, 20, 40]),
      powerDb: new Float32Array([-20, -20, -20, -20]),
      powerLinear: new Float32Array([0.01, 0.01, 0.01, 0.01]),
      bandPowersPct: { delta: 20, theta: 20, alphaMu: 25, beta: 25, gamma: 10 },
      peakFreqHz: 10.0,
    };
  }

  let freqs: Float32Array = new Float32Array(0);
  let accum: Float32Array = new Float32Array(0);

  for (let c = 0; c < channels.length; c++) {
    const spec = computeRealSpectrum(channels[c], sfreq);
    if (c === 0) {
      freqs = spec.freqs;
      accum = new Float32Array(spec.power.length);
    }
    for (let k = 0; k < accum.length; k++) {
      accum[k] += spec.power[k];
    }
  }

  const invC = 1 / channels.length;
  const powerDb = new Float32Array(accum.length);
  let delta = 0;
  let theta = 0;
  let alphaMu = 0;
  let beta = 0;
  let gamma = 0;
  let peakPow = -1;
  let peakFreqHz = 10.0;

  for (let k = 0; k < accum.length; k++) {
    const p = accum[k] * invC;
    accum[k] = p;
    powerDb[k] = 10 * Math.log10(Math.max(1e-6, p));
    const f = freqs[k];
    if (f >= 0.5 && f < 4.0) delta += p;
    else if (f >= 4.0 && f < 8.0) theta += p;
    else if (f >= 8.0 && f <= 12.5) alphaMu += p;
    else if (f > 12.5 && f <= 30.0) beta += p;
    else if (f > 30.0 && f <= 50.0) gamma += p;

    if (f >= 1.5 && f <= 45.0 && p > peakPow) {
      peakPow = p;
      peakFreqHz = f;
    }
  }

  const total = Math.max(1e-9, delta + theta + alphaMu + beta + gamma);
  return {
    freqs,
    powerDb,
    powerLinear: accum,
    bandPowersPct: {
      delta: (delta / total) * 100,
      theta: (theta / total) * 100,
      alphaMu: (alphaMu / total) * 100,
      beta: (beta / total) * 100,
      gamma: (gamma / total) * 100,
    },
    peakFreqHz,
  };
}
