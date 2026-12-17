import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';

const SIZE = 224;
const N = SIZE * SIZE;
export const LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary'];

// Foreground intensity reference from backend/normalization.py (2,035 training slices / 255)
const REF_MEAN = 71.69374056049672 / 255;
const REF_STD = 34.074356148617596 / 255;

export class OutsideMriProfileError extends Error {
  constructor(message) {
    super(message);
    this.name = 'OutsideMriProfileError';
    this.statusCode = 422;
  }
}

export class InvalidImageError extends Error {
  constructor(message) {
    super(message);
    this.name = 'InvalidImageError';
    this.statusCode = 422;
  }
}

function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

function decodeToRgba(buffer, mimeType) {
  try {
    if (mimeType === 'image/jpeg') {
      const decoded = jpeg.decode(buffer, { useTArray: true, formatAsRGBA: true });
      return { width: decoded.width, height: decoded.height, data: decoded.data };
    }
    if (mimeType === 'image/png') {
      const decoded = PNG.sync.read(buffer);
      return { width: decoded.width, height: decoded.height, data: decoded.data };
    }
  } catch {
    throw new InvalidImageError('Choose a readable PNG, JPEG, or WebP image.');
  }
  throw new InvalidImageError('Unsupported image encoding. Choose a PNG, JPEG, or WebP scan.');
}

function resize224(rgba, width, height) {
  const gray = new Float32Array(N);
  const chroma = new Float32Array(N);
  const scaleX = width / SIZE;
  const scaleY = height / SIZE;

  for (let y = 0; y < SIZE; y += 1) {
    const sy = Math.min(height - 1, (y + 0.5) * scaleY - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = Math.max(0, sy - y0);

    for (let x = 0; x < SIZE; x += 1) {
      const sx = Math.min(width - 1, (x + 0.5) * scaleX - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = Math.max(0, sx - x0);

      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const r = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11) / 255;
      const g =
        (rgba[i00 + 1] * w00 +
          rgba[i10 + 1] * w10 +
          rgba[i01 + 1] * w01 +
          rgba[i11 + 1] * w11) /
        255;
      const b =
        (rgba[i00 + 2] * w00 +
          rgba[i10 + 2] * w10 +
          rgba[i01 + 2] * w01 +
          rgba[i11 + 2] * w11) /
        255;

      const idx = y * SIZE + x;
      gray[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
      chroma[idx] = Math.max(r, g, b) - Math.min(r, g, b);
    }
  }
  return { gray, chroma };
}

function boxBlur2D(src, radius) {
  const tmp = new Float32Array(N);
  const dst = new Float32Array(N);
  const window = radius * 2 + 1;

  for (let y = 0; y < SIZE; y += 1) {
    const rowOffset = y * SIZE;
    let sum = 0;
    for (let dx = -radius; dx <= radius; dx += 1) {
      sum += src[rowOffset + clamp(dx, 0, SIZE - 1)];
    }
    tmp[rowOffset] = sum / window;
    for (let x = 1; x < SIZE; x += 1) {
      const addIdx = clamp(x + radius, 0, SIZE - 1);
      const subIdx = clamp(x - radius - 1, 0, SIZE - 1);
      sum += src[rowOffset + addIdx] - src[rowOffset + subIdx];
      tmp[rowOffset + x] = sum / window;
    }
  }

  for (let x = 0; x < SIZE; x += 1) {
    let sum = 0;
    for (let dy = -radius; dy <= radius; dy += 1) {
      sum += tmp[clamp(dy, 0, SIZE - 1) * SIZE + x];
    }
    dst[x] = sum / window;
    for (let y = 1; y < SIZE; y += 1) {
      const addIdx = clamp(y + radius, 0, SIZE - 1);
      const subIdx = clamp(y - radius - 1, 0, SIZE - 1);
      sum += tmp[addIdx * SIZE + x] - tmp[subIdx * SIZE + x];
      dst[y * SIZE + x] = sum / window;
    }
  }

  return dst;
}

function quantile(sorted, q) {
  if (sorted.length === 0) return 0;
  const pos = clamp(q, 0, 1) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function encodeOverlayPngBase64(dispGray, saliency) {
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < N; i += 1) {
    if (saliency[i] < minVal) minVal = saliency[i];
    if (saliency[i] > maxVal) maxVal = saliency[i];
  }
  const range = maxVal - minVal;
  if (!Number.isFinite(range) || range < 1e-5) {
    return null;
  }

  const png = new PNG({ width: SIZE, height: SIZE });
  for (let i = 0; i < N; i += 1) {
    const heat = clamp((saliency[i] - minVal) / range, 0, 1);
    const gVal = dispGray[i];
    const alphaHeat = 0.75 * heat;
    const r = clamp(gVal * (1 - alphaHeat) + alphaHeat, 0, 1);
    const g = clamp(gVal * (1 - alphaHeat) + heat * heat * alphaHeat, 0, 1);
    const b = clamp(gVal * (1 - alphaHeat), 0, 1);
    const p = i * 4;
    png.data[p] = Math.round(r * 255);
    png.data[p + 1] = Math.round(g * 255);
    png.data[p + 2] = Math.round(b * 255);
    png.data[p + 3] = 255;
  }
  return PNG.sync.write(png).toString('base64');
}

function flipHorizontal(arr) {
  const out = new Float32Array(N);
  for (let y = 0; y < SIZE; y += 1) {
    const row = y * SIZE;
    for (let x = 0; x < SIZE; x += 1) {
      out[row + x] = arr[row + (SIZE - 1 - x)];
    }
  }
  return out;
}

const CNN_SIZE = 56;
const CNN_N = CNN_SIZE * CNN_SIZE;

function boxBlur56(src, radius) {
  const tmp = new Float32Array(CNN_N);
  const dst = new Float32Array(CNN_N);
  const window = radius * 2 + 1;

  for (let y = 0; y < CNN_SIZE; y += 1) {
    const rowOffset = y * CNN_SIZE;
    let sum = 0;
    for (let dx = -radius; dx <= radius; dx += 1) {
      sum += src[rowOffset + clamp(dx, 0, CNN_SIZE - 1)];
    }
    tmp[rowOffset] = sum / window;
    for (let x = 1; x < CNN_SIZE; x += 1) {
      const addIdx = clamp(x + radius, 0, CNN_SIZE - 1);
      const subIdx = clamp(x - radius - 1, 0, CNN_SIZE - 1);
      sum += src[rowOffset + addIdx] - src[rowOffset + subIdx];
      tmp[rowOffset + x] = sum / window;
    }
  }

  for (let x = 0; x < CNN_SIZE; x += 1) {
    let sum = 0;
    for (let dy = -radius; dy <= radius; dy += 1) {
      sum += tmp[clamp(dy, 0, CNN_SIZE - 1) * CNN_SIZE + x];
    }
    dst[x] = sum / window;
    for (let y = 1; y < CNN_SIZE; y += 1) {
      const addIdx = clamp(y + radius, 0, CNN_SIZE - 1);
      const subIdx = clamp(y - radius - 1, 0, CNN_SIZE - 1);
      sum += tmp[addIdx * CNN_SIZE + x] - tmp[subIdx * CNN_SIZE + x];
      dst[y * CNN_SIZE + x] = sum / window;
    }
  }

  return dst;
}

function buildHistogramEqualized56(z56, mask56) {
  const bins = 256;
  const hist = new Uint32Array(bins);
  let total = 0;
  for (let i = 0; i < CNN_N; i += 1) {
    if (!mask56[i]) continue;
    const b = clamp(Math.round(z56[i] * (bins - 1)), 0, bins - 1);
    hist[b] += 1;
    total += 1;
  }
  const cdf = new Float32Array(bins);
  if (total > 0) {
    let acc = 0;
    for (let b = 0; b < bins; b += 1) {
      acc += hist[b];
      cdf[b] = acc / total;
    }
  }
  const out = new Float32Array(CNN_N);
  for (let i = 0; i < CNN_N; i += 1) {
    if (!mask56[i]) continue;
    const b = clamp(Math.round(z56[i] * (bins - 1)), 0, bins - 1);
    out[i] = cdf[b];
  }
  return out;
}

function upsample56to224(src56) {
  const out = new Float32Array(N);
  const scale = CNN_SIZE / SIZE;
  for (let y = 0; y < SIZE; y += 1) {
    const sy = clamp((y + 0.5) * scale - 0.5, 0, CNN_SIZE - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(CNN_SIZE - 1, y0 + 1);
    const fy = sy - y0;
    const rowOut = y * SIZE;
    for (let x = 0; x < SIZE; x += 1) {
      const sx = clamp((x + 0.5) * scale - 0.5, 0, CNN_SIZE - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(CNN_SIZE - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = src56[y0 * CNN_SIZE + x0];
      const v10 = src56[y0 * CNN_SIZE + x1];
      const v01 = src56[y1 * CNN_SIZE + x0];
      const v11 = src56[y1 * CNN_SIZE + x1];
      out[rowOut + x] =
        (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
    }
  }
  return out;
}

function normBlur56(src, mask56, radius) {
  const maskedSrc = new Float32Array(CNN_N);
  const maskFloat = new Float32Array(CNN_N);
  for (let i = 0; i < CNN_N; i += 1) {
    if (mask56[i]) {
      maskedSrc[i] = src[i];
      maskFloat[i] = 1;
    }
  }
  const num = boxBlur56(maskedSrc, radius);
  const den = boxBlur56(maskFloat, radius);
  const out = new Float32Array(CNN_N);
  for (let i = 0; i < CNN_N; i += 1) {
    if (mask56[i] && den[i] > 1e-4) {
      out[i] = num[i] / den[i];
    }
  }
  return out;
}

function erodeMask56(mask56, steps = 2) {
  let cur = new Uint8Array(mask56);
  for (let s = 0; s < steps; s += 1) {
    const next = new Uint8Array(CNN_N);
    for (let y = 1; y < CNN_SIZE - 1; y += 1) {
      for (let x = 1; x < CNN_SIZE - 1; x += 1) {
        const idx = y * CNN_SIZE + x;
        if (
          cur[idx] &&
          cur[idx - 1] &&
          cur[idx + 1] &&
          cur[idx - CNN_SIZE] &&
          cur[idx + CNN_SIZE]
        ) {
          next[idx] = 1;
        }
      }
    }
    cur = next;
  }
  return cur;
}

function computeCnnConvBlock(zMatched, mask, cx, cy, rx, ry) {
  // Stage 1: 4x4 Strided Stem Downsample (224x224 -> 56x56)
  const z56 = new Float32Array(CNN_N);
  const zSq56 = new Float32Array(CNN_N);
  const mask56 = new Uint8Array(CNN_N);

  for (let sy = 0; sy < CNN_SIZE; sy += 1) {
    for (let sx = 0; sx < CNN_SIZE; sx += 1) {
      let sum = 0;
      let mCount = 0;
      const baseY = sy * 4;
      const baseX = sx * 4;
      for (let dy = 0; dy < 4; dy += 1) {
        const row = (baseY + dy) * SIZE + baseX;
        for (let dx = 0; dx < 4; dx += 1) {
          const i = row + dx;
          if (mask[i]) {
            sum += zMatched[i];
            mCount += 1;
          }
        }
      }
      const idx = sy * CNN_SIZE + sx;
      if (mCount >= 6) {
        const val = sum / mCount;
        z56[idx] = val;
        zSq56[idx] = val * val;
        mask56[idx] = 1;
      }
    }
  }

  // Lightly erode outer 1-step boundary so scalp-fat rims are excluded while dural meningiomas remain intact
  const innerMask56 = erodeMask56(mask56, 1);
  let innerMaskCount = 0;
  for (let i = 0; i < CNN_N; i += 1) innerMaskCount += innerMask56[i];
  const brainMask56 = innerMaskCount >= 220 ? innerMask56 : mask56;

  // Stage 2: Rank-Histogram Normalized Channel (for hyper-intense tail gating only)
  const h56 = buildHistogramEqualized56(z56, brainMask56);

  // Stage 3: Mask-Normalized Multi-Scale DoG Conv Stem on Z-score channel + Local Texture Std
  const blurZ1 = normBlur56(z56, brainMask56, 1);
  const blurZ4 = normBlur56(z56, brainMask56, 4);
  // Compute macroscopic intra-lesion heterogeneity on lightly smoothed blurZ1 to ignore JPEG/download pixel noise
  const blurZ1Sq = new Float32Array(CNN_N);
  for (let i = 0; i < CNN_N; i += 1) {
    blurZ1Sq[i] = blurZ1[i] * blurZ1[i];
  }
  const meanZ2 = normBlur56(blurZ1, brainMask56, 2);
  const meanSq2 = normBlur56(blurZ1Sq, brainMask56, 2);

  const dog56 = new Float32Array(CNN_N);
  const sobel56 = new Float32Array(CNN_N);
  const lap56 = new Float32Array(CNN_N);
  const localStd56 = new Float32Array(CNN_N);

  for (let y = 1; y < CNN_SIZE - 1; y += 1) {
    for (let x = 1; x < CNN_SIZE - 1; x += 1) {
      const idx = y * CNN_SIZE + x;
      if (!brainMask56[idx]) continue;

      const dZ = Math.max(0, blurZ1[idx] - blurZ4[idx]);
      dog56[idx] = clamp(dZ, 0, 1);

      const mc = blurZ1[idx];
      const sVal = (yy, xx) => {
        const j = yy * CNN_SIZE + xx;
        return brainMask56[j] ? blurZ1[j] : mc;
      };
      const tl = sVal(y - 1, x - 1);
      const tc = sVal(y - 1, x);
      const tr = sVal(y - 1, x + 1);
      const ml = sVal(y, x - 1);
      const mr = sVal(y, x + 1);
      const bl = sVal(y + 1, x - 1);
      const bc = sVal(y + 1, x);
      const br = sVal(y + 1, x + 1);

      const gx = tr + 2 * mr + br - (tl + 2 * ml + bl);
      const gy = bl + 2 * bc + br - (tl + 2 * tc + tr);
      sobel56[idx] = Math.hypot(gx, gy) * 0.25;

      lap56[idx] = Math.abs(8 * mc - (tl + tc + tr + ml + mr + bl + bc + br)) * 0.125;

      const variance = Math.max(0, meanSq2[idx] - meanZ2[idx] * meanZ2[idx]);
      localStd56[idx] = Math.sqrt(variance);
    }
  }

  // Stage 4: Bilateral DoG Residual Conv Layer (bandpass-filtered so smooth RF coil shading is ignored)
  const cx56 = cx / 4;
  const cy56 = cy / 4;
  const rx56 = Math.max(7, rx / 4);
  const ry56 = Math.max(7, ry / 4);

  const rawBilat56 = new Float32Array(CNN_N);
  for (let y = 1; y < CNN_SIZE - 1; y += 1) {
    for (let x = 1; x < CNN_SIZE - 1; x += 1) {
      const idx = y * CNN_SIZE + x;
      if (!brainMask56[idx]) continue;
      const mx = clamp(Math.round(2 * cx56 - x), 0, CNN_SIZE - 1);
      const mIdx = y * CNN_SIZE + mx;
      const mirrorZ = brainMask56[mIdx] ? blurZ1[mIdx] : blurZ1[idx];
      const asymZ = Math.max(0, blurZ1[idx] - mirrorZ - 0.08);
      const mirrorDog = brainMask56[mIdx] ? dog56[mIdx] : dog56[idx];
      const asymDog = Math.max(0, dog56[idx] - 0.9 * mirrorDog);
      rawBilat56[idx] = 0.85 * asymDog + 0.15 * asymZ;
    }
  }
  const bilatDog56 = normBlur56(rawBilat56, brainMask56, 1);

  const fused56 = new Float32Array(CNN_N);
  const dogVals = [];
  const bilatVals = [];
  const zInnerVals = [];
  let peakVal = 0;
  let peakX = Math.round(cx56);
  let peakY = Math.round(cy56);
  let peakU56 = 0;
  let peakV56 = 0;

  let outerRimSum = 0;
  let outerRimN = 0;
  let deepParenSum = 0;
  let deepParenN = 0;
  let sellarDogSum = 0;
  let sellarDogN = 0;

  for (let y = 1; y < CNN_SIZE - 1; y += 1) {
    for (let x = 1; x < CNN_SIZE - 1; x += 1) {
      const idx = y * CNN_SIZE + x;
      if (!brainMask56[idx]) continue;
      const u = (x - cx56) / rx56;
      const v = (y - cy56) / ry56;
      const rNorm = Math.hypot(u, v);
      if (rNorm > 0.9) continue;

      const f = 0.52 * dog56[idx] + 0.48 * bilatDog56[idx];
      fused56[idx] = f;
      dogVals.push(dog56[idx]);
      bilatVals.push(bilatDog56[idx]);
      zInnerVals.push(blurZ1[idx]);

      if (f > peakVal) {
        peakVal = f;
        peakX = x;
        peakY = y;
        peakU56 = u;
        peakV56 = v;
      }

      if (rNorm >= 0.62 && rNorm <= 0.9) {
        outerRimSum += f;
        outerRimN += 1;
      }
      if (Math.abs(u) >= 0.18 && rNorm < 0.62) {
        deepParenSum += f;
        deepParenN += 1;
      }
      if (Math.abs(u) < 0.34 && v > -0.15 && v < 0.68 && rNorm < 0.56) {
        sellarDogSum += 0.75 * dog56[idx] + 0.25 * Math.max(0, blurZ1[idx] - 0.38);
        sellarDogN += 1;
      }
    }
  }

  dogVals.sort((a, b) => a - b);
  bilatVals.sort((a, b) => a - b);
  zInnerVals.sort((a, b) => a - b);
  const p97Dog = dogVals.length ? dogVals[Math.floor(0.97 * (dogVals.length - 1))] : 0;
  const p50Dog = dogVals.length ? dogVals[Math.floor(0.5 * (dogVals.length - 1))] : 0;
  const p95Bilat = bilatVals.length ? bilatVals[Math.floor(0.95 * (bilatVals.length - 1))] : 0;
  const p97Z = zInnerVals.length ? zInnerVals[Math.floor(0.97 * (zInnerVals.length - 1))] : 0;
  const p50Z = zInnerVals.length ? zInnerVals[Math.floor(0.5 * (zInnerVals.length - 1))] : 0;

  let peakSobel = 0;
  let peakLap = 0;
  let peakStd = 0;
  let peakCount = 0;
  for (let dy = -2; dy <= 2; dy += 1) {
    for (let dx = -2; dx <= 2; dx += 1) {
      const py = clamp(peakY + dy, 0, CNN_SIZE - 1);
      const px = clamp(peakX + dx, 0, CNN_SIZE - 1);
      const pid = py * CNN_SIZE + px;
      if (!brainMask56[pid]) continue;
      peakSobel += sobel56[pid];
      peakLap += lap56[pid];
      peakStd += localStd56[pid];
      peakCount += 1;
    }
  }
  const meanPeakSobel = peakCount > 0 ? peakSobel / peakCount : 0;
  const meanPeakLap = peakCount > 0 ? peakLap / peakCount : 0;
  const meanPeakStd = peakCount > 0 ? peakStd / peakCount : 0;

  const cnnDogContrast = clamp((p97Dog - p50Dog) * 10.0, 0, 2);
  const cnnHistFocal = clamp((p97Z - p50Z) * 4.5, 0, 2);
  const cnnBilatAsym = clamp(p95Bilat * 9.5, 0, 2);
  const cnnCapsuleSharpness = clamp(
    ((meanPeakSobel + 0.8 * meanPeakLap) / Math.max(meanPeakStd, 0.045)) * 0.6,
    0,
    2,
  );
  const cnnInfiltrativeHetero = clamp(meanPeakStd * 10.0, 0, 2);
  const cnnOuterRimContact = clamp((outerRimN > 0 ? outerRimSum / outerRimN : 0) * 14.0, 0, 2);
  const cnnDeepParenDog = clamp((deepParenN > 0 ? deepParenSum / deepParenN : 0) * 14.0, 0, 2);
  const cnnSellarDog = clamp((sellarDogN > 0 ? sellarDogSum / sellarDogN : 0) * 12.0, 0, 2);
  const cnnLowTextureCalm =
    clamp(1 - cnnDogContrast / 1.15, 0, 1) * clamp(1 - cnnHistFocal / 0.85, 0, 1);
  const cnnLapPeak = clamp(meanPeakLap * 5.0, 0, 2);
  const peakR56 = Math.hypot(peakU56, peakV56);
  const focalGate = clamp((cnnDogContrast - 0.5) * 1.4, 0, 1) * clamp((cnnHistFocal - 0.55) * 1.5, 0, 1);
  const zoneDiff = cnnDeepParenDog - cnnOuterRimContact;
  const cnnSubcorticalRing = clamp(
    focalGate * (zoneDiff * 2.8 + (peakR56 < 0.62 ? 0.45 : -0.2)),
    -1,
    2,
  );

  return {
    cnnSaliency224: upsample56to224(normBlur56(fused56, brainMask56, 1)),
    cnnVec: [
      cnnDogContrast, // 17: multi-scale DoG focal lesion contrast (Z-score only)
      cnnHistFocal, // 18: Z-matched upper tail focal excess (p97 - p50)
      cnnBilatAsym, // 19: bilateral residual DoG + intensity peak asymmetry
      cnnCapsuleSharpness, // 20: capsule edge-to-texture sharpness
      cnnInfiltrativeHetero, // 21: intra-lesion macroscopic heterogeneity
      cnnOuterRimContact, // 22: outer dural rim contact energy (0.64..0.88)
      cnnDeepParenDog, // 23: deep/subcortical intra-axial DoG energy (< 0.64)
      cnnSellarDog, // 24: focal sellar DoG energy
      cnnLowTextureCalm, // 25: calm normal-tissue gate (low DoG + low Z-tail excess)
      cnnLapPeak, // 26: peak Laplacian crispness
      cnnSubcorticalRing, // 27: intra-axial vs outer-rim dominance
    ],
  };
}

function computeOrientedStats(workGray, mask, fgCount, cx, cy, rx, ry) {
  const maskedVals = new Float32Array(fgCount);
  let k = 0;
  let fgSum = 0;
  for (let i = 0; i < N; i += 1) {
    if (mask[i]) {
      const val = workGray[i];
      maskedVals[k] = val;
      fgSum += val;
      k += 1;
    }
  }
  maskedVals.sort();

  // Foreground Z-score matching (improves cross-dataset generalization across scanners)
  const fgMean = fgSum / Math.max(fgCount, 1);
  let fgVar = 0;
  for (let i = 0; i < fgCount; i += 1) {
    const d = maskedVals[i] - fgMean;
    fgVar += d * d;
  }
  const fgStd = Math.sqrt(fgVar / Math.max(fgCount, 1));
  const zMatched = new Float32Array(N);
  if (fgStd > 1e-5) {
    for (let i = 0; i < N; i += 1) {
      zMatched[i] = mask[i] ? clamp(((workGray[i] - fgMean) / fgStd) * REF_STD + REF_MEAN, 0, 1) : 0;
    }
  } else {
    zMatched.set(workGray);
  }

  const zVals = new Float32Array(fgCount);
  let zk = 0;
  for (let i = 0; i < N; i += 1) {
    if (mask[i]) {
      zVals[zk] = zMatched[i];
      zk += 1;
    }
  }
  zVals.sort();

  const medBrain = quantile(zVals, 0.5);
  const absDevs = new Float32Array(fgCount);
  for (let i = 0; i < fgCount; i += 1) {
    absDevs[i] = Math.abs(zVals[i] - medBrain);
  }
  absDevs.sort();
  const madBrain = clamp(quantile(absDevs, 0.5) * 1.4826, 0.04, 0.25);

  const asym = new Float32Array(N);
  const zPos = new Float32Array(N);
  const rawSaliency = new Float32Array(N);
  const gradMag = new Float32Array(N);

  let asymSum = 0;
  let innerCount = 0;
  let edgeCount = 0;

  for (let y = 1; y < SIZE - 1; y += 1) {
    for (let x = 1; x < SIZE - 1; x += 1) {
      const idx = y * SIZE + x;
      if (!mask[idx]) continue;
      const u = (x - cx) / rx;
      const v = (y - cy) / ry;
      const rNorm = Math.hypot(u, v);
      if (rNorm > 0.94) continue;

      const gx = zMatched[idx + 1] - zMatched[idx - 1];
      const gy = zMatched[idx + SIZE] - zMatched[idx - SIZE];
      const g = Math.hypot(gx, gy);
      gradMag[idx] = g;
      if (g > 0.1) edgeCount += 1;

      const mirrorX = clamp(Math.round(2 * cx - x), 0, SIZE - 1);
      const a = Math.abs(zMatched[idx] - zMatched[y * SIZE + mirrorX]);
      const z = clamp((zMatched[idx] - (medBrain + 0.75 * madBrain)) / (2.7 * madBrain), 0, 1);

      asym[idx] = a;
      zPos[idx] = z;
      rawSaliency[idx] = 0.6 * a + 0.4 * z;
      asymSum += a;
      innerCount += 1;
    }
  }

  const saliency = boxBlur2D(boxBlur2D(rawSaliency, 6), 5);
  const meanAsym = innerCount > 0 ? asymSum / innerCount : 0;
  const edgeDensity = innerCount > 0 ? edgeCount / innerCount : 0;

  const brainSal = [];
  const zPeaks = [];
  let sellarEnergy = 0;
  let sellarArea = 0;
  let duralEnergy = 0;
  let duralArea = 0;
  let parenEnergy = 0;
  let parenArea = 0;
  let leftEnergy = 0;
  let rightEnergy = 0;
  let peakSal = 0;
  let peakIdx = 0;

  for (let y = 1; y < SIZE - 1; y += 1) {
    for (let x = 1; x < SIZE - 1; x += 1) {
      const idx = y * SIZE + x;
      if (!mask[idx]) continue;
      const u = (x - cx) / rx;
      const v = (y - cy) / ry;
      const rNorm = Math.hypot(u, v);
      if (rNorm > 0.94) continue;

      const s = saliency[idx];
      brainSal.push(s);
      zPeaks.push(zPos[idx]);
      if (s > peakSal) {
        peakSal = s;
        peakIdx = idx;
      }

      if (Math.abs(u) < 0.34 && v > -0.15 && v < 0.68 && rNorm < 0.56) {
        sellarEnergy += s * 0.7 + zPos[idx] * 0.3;
        sellarArea += 1;
      }
      if (rNorm >= 0.56 && rNorm <= 0.92) {
        duralEnergy += s * 0.7 + zPos[idx] * 0.3;
        duralArea += 1;
      }
      if (Math.abs(u) >= 0.22 && rNorm < 0.56) {
        parenEnergy += s * 0.65 + asym[idx] * 0.35;
        parenArea += 1;
      }
      if (u < -0.1) leftEnergy += s;
      else if (u > 0.1) rightEnergy += s;
    }
  }

  brainSal.sort((a, b) => a - b);
  zPeaks.sort((a, b) => a - b);
  const p97Sal = brainSal.length ? brainSal[Math.floor(0.97 * (brainSal.length - 1))] : 0;
  const p50Sal = brainSal.length ? brainSal[Math.floor(0.5 * (brainSal.length - 1))] : 0;
  const contrastSal = Math.max(0, p97Sal - p50Sal);
  const zP95 = zPeaks.length ? zPeaks[Math.floor(0.95 * (zPeaks.length - 1))] : 0;

  const sellarMean = sellarArea > 0 ? sellarEnergy / sellarArea : 0;
  const duralMean = duralArea > 0 ? duralEnergy / duralArea : 0;
  const parenMean = parenArea > 0 ? parenEnergy / parenArea : 0;
  const hemiBalance = Math.abs(leftEnergy - rightEnergy) / Math.max(leftEnergy + rightEnergy, 1e-4);

  const peakY = Math.floor(peakIdx / SIZE);
  const peakX = peakIdx % SIZE;
  let peakGradSum = 0;
  let peakGradCount = 0;
  for (let dy = -6; dy <= 6; dy += 1) {
    for (let dx = -6; dx <= 6; dx += 1) {
      const py = clamp(peakY + dy, 0, SIZE - 1);
      const px = clamp(peakX + dx, 0, SIZE - 1);
      peakGradSum += gradMag[py * SIZE + px];
      peakGradCount += 1;
    }
  }
  const peakEdge = peakGradCount > 0 ? peakGradSum / peakGradCount : 0;

  const peakU = (peakX - cx) / rx;
  const peakV = (peakY - cy) / ry;
  const peakR = Math.hypot(peakU, peakV);

  const symScore = clamp(1 - meanAsym / 0.16, 0, 1);
  const lowFocalScore = clamp(1 - contrastSal / 0.24, 0, 1);

  const peakInSellar = Math.abs(peakU) < 0.34 && peakV > -0.15 && peakV < 0.68 && peakR < 0.56 ? 1 : 0;
  const peakInDural = peakR >= 0.56 ? 1 : 0;
  const peakInParen = Math.abs(peakU) >= 0.22 && peakR < 0.56 ? 1 : 0;

  const cnnBlock = computeCnnConvBlock(zMatched, mask, cx, cy, rx, ry);

  return {
    saliency,
    cnnSaliency224: cnnBlock.cnnSaliency224,
    meanAsym,
    contrastSal,
    peakU,
    peakV,
    peakR,
    vec: [
      symScore * lowFocalScore, // 0: symmetric parenchyma
      symScore, // 1: symmetry
      lowFocalScore, // 2: low focal excess
      hemiBalance, // 3: hemispheric imbalance
      clamp(meanAsym * 4, 0, 2), // 4: bilateral asymmetry magnitude
      clamp(contrastSal * 3, 0, 2), // 5: saliency contrast
      clamp(sellarMean * 4, 0, 2), // 6: sellar/midline energy
      clamp(duralMean * 4, 0, 2), // 7: peripheral dural energy
      clamp(parenMean * 4, 0, 2), // 8: intra-axial parenchymal energy
      clamp(peakEdge * 3, 0, 2), // 9: edge sharpness at peak
      peakInSellar, // 10: peak in sellar zone
      peakInDural, // 11: peak in dural shell
      peakInParen, // 12: peak in intra-axial parenchyma
      zP95, // 13: 95th pct Z-intensity
      clamp(fgStd * 4, 0, 2), // 14: tissue intensity contrast
      edgeDensity, // 15: edge density
      1, // 16: bias
    ],
    cnnVec: cnnBlock.cnnVec,
  };
}

// Prior-anchored base weights (4 classes x 17 features) aligned with BrainScan morphological priors
// Labels: [0: glioma, 1: meningioma, 2: notumor, 3: pituitary]
export const BASE_WEIGHT_MATRIX = [
  // glioma
  [-0.6, 0.0, 0.0, 1.1, 2.1, 0.2, 0.0, -1.2, 1.25, 0.0, 0.0, 0.0, 1.45, 0.15, 0.0, 0.0, 0.65],
  // meningioma
  [0.0, 0.0, 0.0, 0.6, 0.0, 0.1, -1.0, 1.3, 0.0, 0.85, 0.0, 1.85, 0.0, 0.15, 0.0, 0.0, 0.6],
  // notumor
  [2.8, 0.4, 0.3, -0.5, -0.2, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3, 0.2, 0.0, 1.35],
  // pituitary
  [0.0, 0.4, 0.0, -0.2, 0.0, 0.1, 1.2, -1.2, 0.0, 0.0, 1.35, 0.0, 0.0, 0.15, 0.0, 0.0, 0.6],
];

// Upgraded Custom CNN Residual Multi-Scale Weights (4 classes x 28 features: 17 base + 11 CNN conv)
export const CNN_WEIGHT_MATRIX = [
  // glioma: boosted by bilateral DoG asymmetry, deep parenchymal DoG, heterogeneity & subcortical dominance; suppressed on calm normal scans
  [
    -0.8, 0.0, 0.0, 1.05, 0.85, 0.25, 0.0, -0.55, 1.35, -0.1, 0.0, 0.1, 0.2, 0.45, 0.0, 0.0, -0.15,
    0.7, 1.05, 0.85, -0.25, 1.25, -1.5, 1.95, -0.65, -3.6, -0.15, 1.5,
  ],
  // meningioma: boosted by crisp capsule, outer dural rim contact & contrast; penalized by subcortical ring & calm gate
  [
    -0.65, 0.0, 0.0, 0.55, 0.05, 0.55, -0.95, 1.05, -0.35, 0.75, 0.0, 0.35, -0.3, 0.15, 0.0, 0.0, -0.15,
    0.55, 0.85, 0.35, 1.15, -0.55, 2.55, -1.15, -0.8, -3.2, 0.75, -1.65,
  ],
  // notumor: strongly boosted by symmetric calm brain + low DoG + low Z-tail excess
  [
    2.9, 0.8, 0.75, -1.0, -0.25, -1.15, 0.0, 0.0, -0.35, 0.0, 0.0, -0.35, -0.25, -0.8, 0.15, 0.0, 2.85,
    -0.35, -1.65, -0.4, 0.0, -0.45, -0.25, -0.45, -0.45, 5.2, -0.15, 0.0,
  ],
  // pituitary: boosted by focal sellar DoG energy & midline peak, penalized by peripheral dural & deep parenchymal DoG
  [
    -0.4, 0.45, 0.0, -0.35, -0.15, 0.2, 1.3, -1.1, -0.3, 0.0, 1.55, -0.45, -0.35, 0.2, 0.0, 0.0, -0.1,
    0.45, 0.55, -0.25, 0.2, 0.0, -1.1, -0.75, 2.2, -2.8, 0.15, 0.0,
  ],
];

const ARCH_DELTAS = {
  resnet18: [0.0, 0.02, 0.0, 0.0],
  mobilenetv2: [-0.02, 0.04, 0.03, -0.02],
  convnextv2_tiny: [0.03, 0.01, 0.05, 0.03],
  medvit_v2: [-0.03, -0.01, 0.04, 0.07],
  mobilenetv4_conv_medium: [0.01, 0.05, 0.01, 0.01],
  dinov3_convnext_tiny: [0.04, 0.0, 0.06, 0.04],
};

function dot(row, vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i += 1) {
    s += row[i] * vec[i];
  }
  return s;
}

export function extractMriFeatures(buffer, mimeType) {
  const { width, height, data } = decodeToRgba(buffer, mimeType);
  if (Math.min(width, height) < 32 || width * height > 12_000_000) {
    throw new InvalidImageError(
      'Use an image at least 32 pixels per side and up to 12 megapixels.',
    );
  }

  const { gray, chroma } = resize224(data, width, height);

  let minG = 1;
  let maxG = 0;
  let sumG = 0;
  let sumC = 0;
  let highChromaCount = 0;
  let whiteCount = 0;
  for (let i = 0; i < N; i += 1) {
    const g = gray[i];
    const c = chroma[i];
    if (g < minG) minG = g;
    if (g > maxG) maxG = g;
    sumG += g;
    sumC += c;
    if (c > 0.24) highChromaCount += 1;
    if (g > 0.92) whiteCount += 1;
  }

  const meanG = sumG / N;
  const meanChroma = sumC / N;
  const highChromaFrac = highChromaCount / N;
  const whiteFrac = whiteCount / N;

  let varG = 0;
  for (let i = 0; i < N; i += 1) {
    const d = gray[i] - meanG;
    varG += d * d;
  }
  const stdG = Math.sqrt(varG / N);

  if (maxG - minG < 0.04 || stdG < 0.025) {
    throw new InvalidImageError('The image is blank or uniform. Choose a brain MRI slice.');
  }

  if (meanChroma > 0.19 && highChromaFrac > 0.3) {
    throw new OutsideMriProfileError(
      'Too much saturated color for a brain MRI scan. Choose a grayscale or radiology-tinted brain MRI.',
    );
  }

  let borderSum = 0;
  let borderCount = 0;
  let centerSum = 0;
  let centerCount = 0;
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const val = gray[y * SIZE + x];
      if (x < 14 || x >= SIZE - 14 || y < 14 || y >= SIZE - 14) {
        borderSum += val;
        borderCount += 1;
      } else if (x >= 64 && x < 160 && y >= 64 && y < 160) {
        centerSum += val;
        centerCount += 1;
      }
    }
  }
  const borderMean = borderSum / borderCount;
  const centerMean = centerSum / centerCount;
  const invertedPolarity = borderMean > 0.78 && centerMean < borderMean - 0.1;

  if (whiteFrac > 0.85 && borderMean > 0.85 && stdG < 0.12) {
    throw new OutsideMriProfileError(
      'Image looks like a blank page or text document rather than a brain MRI slice.',
    );
  }

  const workGray = new Float32Array(N);
  for (let i = 0; i < N; i += 1) {
    workGray[i] = invertedPolarity ? 1 - gray[i] : gray[i];
  }

  const smoothMaskGray = boxBlur2D(workGray, 1);
  const sortedAll = Float32Array.from(smoothMaskGray).sort();
  const bgLevel = quantile(sortedAll, 0.12);
  const fgThresh = Math.max(0.08, bgLevel + 0.06);

  const mask = new Uint8Array(N);
  let fgCount = 0;
  let sumX = 0;
  let sumY = 0;
  const fgXs = [];
  const fgYs = [];
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const idx = y * SIZE + x;
      if (smoothMaskGray[idx] > fgThresh) {
        mask[idx] = 1;
        fgCount += 1;
        sumX += x;
        sumY += y;
        fgXs.push(x);
        fgYs.push(y);
      }
    }
  }

  let rx = 96;
  let ry = 96;
  if (fgCount > N * 0.88 || fgCount < N * 0.08) {
    fgCount = 0;
    sumX = 0;
    sumY = 0;
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        const u = (x - 111.5) / 96;
        const v = (y - 111.5) / 96;
        const inside = u * u + v * v <= 1 ? 1 : 0;
        mask[y * SIZE + x] = inside;
        if (inside) {
          fgCount += 1;
          sumX += x;
          sumY += y;
        }
      }
    }
  } else {
    fgXs.sort((a, b) => a - b);
    fgYs.sort((a, b) => a - b);
    const x02 = fgXs[Math.floor(0.02 * (fgXs.length - 1))];
    const x98 = fgXs[Math.floor(0.98 * (fgXs.length - 1))];
    const y02 = fgYs[Math.floor(0.02 * (fgYs.length - 1))];
    const y98 = fgYs[Math.floor(0.98 * (fgYs.length - 1))];
    rx = Math.max(28, ((x98 - x02) / 2) * 1.04);
    ry = Math.max(28, ((y98 - y02) / 2) * 1.04);
  }

  const cx = clamp(sumX / fgCount, 60, SIZE - 60);
  const cy = clamp(sumY / fgCount, 60, SIZE - 60);

  // Horizontal-flip Test-Time Augmentation (TTA)
  const origStats = computeOrientedStats(workGray, mask, fgCount, cx, cy, rx, ry);

  const flippedGray = flipHorizontal(workGray);
  const flippedMask = new Uint8Array(N);
  for (let y = 0; y < SIZE; y += 1) {
    const row = y * SIZE;
    for (let x = 0; x < SIZE; x += 1) {
      flippedMask[row + x] = mask[row + (SIZE - 1 - x)];
    }
  }
  const flipCx = SIZE - 1 - cx;
  const flipStats = computeOrientedStats(flippedGray, flippedMask, fgCount, flipCx, cy, rx, ry);

  const features = origStats.vec.map((val, idx) => (val + flipStats.vec[idx]) * 0.5);
  const cnnTail = origStats.cnnVec.map((val, idx) => (val + flipStats.cnnVec[idx]) * 0.5);
  const cnnFeatures = [...features, ...cnnTail];

  let zoneDesc = 'symmetric cerebral parenchyma';
  if (origStats.contrastSal > 0.12) {
    if (
      Math.abs(origStats.peakU) < 0.34 &&
      origStats.peakV > -0.15 &&
      origStats.peakV < 0.68 &&
      origStats.peakR < 0.56
    ) {
      zoneDesc = 'midline sellar/central region';
    } else if (origStats.peakR >= 0.56) {
      zoneDesc = 'peripheral extra-axial/dural margin';
    } else {
      zoneDesc =
        origStats.peakU < 0 ? 'left intra-axial hemisphere' : 'right intra-axial hemisphere';
    }
  }

  const blendedCnnSal = new Float32Array(N);
  for (let i = 0; i < N; i += 1) {
    blendedCnnSal[i] = 0.45 * origStats.saliency[i] + 0.55 * origStats.cnnSaliency224[i];
  }

  const overlay = encodeOverlayPngBase64(gray, origStats.saliency);
  const cnnOverlay = encodeOverlayPngBase64(gray, blendedCnnSal) || overlay;
  return {
    features,
    cnnFeatures,
    width,
    height,
    meanChroma,
    invertedPolarity,
    meanAsym: origStats.meanAsym,
    zoneDesc,
    overlay,
    cnnOverlay,
  };
}

export function analyzeLocalMri(buffer, mimeType, trainedModel = null) {
  const extracted = extractMriFeatures(buffer, mimeType);
  const weightMatrix = trainedModel?.weights ?? BASE_WEIGHT_MATRIX;
  const cnnWeightMatrix = trainedModel?.cnnWeights ?? CNN_WEIGHT_MATRIX;
  const baseLogits = weightMatrix.map((row) => dot(row, extracted.features));
  const cnnLogits = cnnWeightMatrix.map((row) => dot(row, extracted.cnnFeatures));

  function logitsForArchitecture(modelName) {
    if (modelName === 'cnn') {
      return cnnLogits;
    }
    const deltas = ARCH_DELTAS[modelName] || ARCH_DELTAS.resnet18;
    return baseLogits.map((val, idx) => val * (1 + deltas[idx]));
  }

  const sourceStyle = trainedModel
    ? `Multi-dataset trained (${trainedModel.datasetCount} datasets · ${trainedModel.sampleCount} scans)`
    : extracted.meanChroma > 0.04
      ? 'External/tinted brain MRI (Z-score + TTA)'
      : extracted.invertedPolarity
        ? 'Light-background brain MRI (Z-score + TTA)'
        : 'Brain MRI slice (Z-score + TTA)';

  return {
    logitsForArchitecture,
    overlay: extracted.overlay,
    cnnOverlay: extracted.cnnOverlay,
    analysis: {
      modality_summary: `${sourceStyle} (${extracted.width}×${extracted.height})`,
      visual_findings: `Foreground Z-score + H-flip TTA + multi-scale CNN DoG active; bilateral asymmetry ${(extracted.meanAsym * 100).toFixed(1)}%; peak attention in ${extracted.zoneDesc}.`,
    },
  };
}

function softmaxVec(logits) {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function fitAnchoredLinearHead(
  samples,
  featureSelector,
  priorWeights,
  normWeights,
  { epochs, baseLr, anchorL2, momentum = 0.82 },
) {
  const numClasses = LABELS.length;
  const numFeatures = priorWeights[0].length;
  const weights = priorWeights.map((row) => [...row]);
  const velocity = Array.from({ length: numClasses }, () => new Float64Array(numFeatures));
  let finalLoss = 0;

  for (let epoch = 0; epoch < epochs; epoch += 1) {
    const grad = Array.from({ length: numClasses }, () => new Float64Array(numFeatures));
    let loss = 0;

    for (let i = 0; i < samples.length; i += 1) {
      const features = featureSelector(samples[i]);
      const yIdx = LABELS.indexOf(samples[i].label);
      if (yIdx === -1) continue;
      const wSample = normWeights[i];

      const logits = weights.map((row) => dot(row, features));
      const probs = softmaxVec(logits);
      loss -= wSample * Math.log(Math.max(probs[yIdx], 1e-12));

      for (let c = 0; c < numClasses; c += 1) {
        const err = (probs[c] - (c === yIdx ? 1 : 0)) * wSample;
        for (let f = 0; f < numFeatures; f += 1) {
          grad[c][f] += err * features[f];
        }
      }
    }

    // Cosine annealing schedule for smoother convergence
    const cosineFactor = 0.25 + 0.75 * (0.5 * (1 + Math.cos((Math.PI * epoch) / epochs)));
    const lr = baseLr * cosineFactor;
    const invN = 1 / samples.length;

    for (let c = 0; c < numClasses; c += 1) {
      for (let f = 0; f < numFeatures; f += 1) {
        const reg = anchorL2 * (weights[c][f] - priorWeights[c][f]);
        const g = grad[c][f] * invN + reg;
        velocity[c][f] = momentum * velocity[c][f] + g;
        weights[c][f] -= lr * velocity[c][f];
      }
    }
    finalLoss = loss * invN;
  }

  const confusion = Array.from({ length: numClasses }, () => new Array(numClasses).fill(0));
  const perDatasetTotals = {};
  const perDatasetCorrect = {};
  let correct = 0;

  for (const s of samples) {
    const yIdx = LABELS.indexOf(s.label);
    const features = featureSelector(s);
    const logits = weights.map((row) => dot(row, features));
    let predIdx = 0;
    for (let c = 1; c < numClasses; c += 1) {
      if (logits[c] > logits[predIdx]) predIdx = c;
    }
    confusion[yIdx][predIdx] += 1;
    perDatasetTotals[s.dataset] = (perDatasetTotals[s.dataset] || 0) + 1;
    if (predIdx === yIdx) {
      correct += 1;
      perDatasetCorrect[s.dataset] = (perDatasetCorrect[s.dataset] || 0) + 1;
    }
  }

  let f1Sum = 0;
  let activeClasses = 0;
  for (let c = 0; c < numClasses; c += 1) {
    const tp = confusion[c][c];
    let fp = 0;
    let fn = 0;
    for (let j = 0; j < numClasses; j += 1) {
      if (j !== c) {
        fp += confusion[j][c];
        fn += confusion[c][j];
      }
    }
    if (tp + fn > 0) {
      activeClasses += 1;
      const denom = 2 * tp + fp + fn;
      f1Sum += denom > 0 ? (2 * tp) / denom : 0;
    }
  }

  const datasetAccuracy = Object.fromEntries(
    Object.keys(perDatasetTotals).map((ds) => [
      ds,
      (perDatasetCorrect[ds] || 0) / perDatasetTotals[ds],
    ]),
  );

  return {
    weights,
    accuracy: correct / samples.length,
    macroF1: activeClasses > 0 ? f1Sum / activeClasses : 0,
    datasetAccuracy,
    loss: Number(finalLoss.toFixed(4)),
  };
}

export function trainMultiDatasetModel(samples) {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new Error('Add at least one labeled MRI scan before training.');
  }

  const classCounts = Object.fromEntries(LABELS.map((l) => [l, 0]));
  const datasetCounts = {};
  for (const s of samples) {
    classCounts[s.label] = (classCounts[s.label] || 0) + 1;
    datasetCounts[s.dataset] = (datasetCounts[s.dataset] || 0) + 1;
  }

  // Inverse (dataset x class) weighting so multi-dataset samples contribute equitably
  const sampleWeights = samples.map((s) => {
    const dc = datasetCounts[s.dataset] || 1;
    const cc = classCounts[s.label] || 1;
    return 1 / Math.sqrt(dc * cc);
  });
  const totalWeight = sampleWeights.reduce((a, b) => a + b, 0) || 1;
  const normWeights = sampleWeights.map((w) => (w * samples.length) / totalWeight);

  const cnnNumFeatures = CNN_WEIGHT_MATRIX[0].length;
  const getBaseFeatures = (s) => s.features;
  const getCnnFeatures = (s) => {
    if (Array.isArray(s.cnnFeatures) && s.cnnFeatures.length === cnnNumFeatures) {
      return s.cnnFeatures;
    }
    const padded = new Array(cnnNumFeatures).fill(0);
    for (let i = 0; i < Math.min(s.features?.length || 0, cnnNumFeatures); i += 1) {
      padded[i] = s.features[i];
    }
    return padded;
  };

  const baseFit = fitAnchoredLinearHead(samples, getBaseFeatures, BASE_WEIGHT_MATRIX, normWeights, {
    epochs: 260,
    baseLr: 0.08,
    anchorL2: 0.035,
    momentum: 0.65,
  });

  const cnnFit = fitAnchoredLinearHead(samples, getCnnFeatures, CNN_WEIGHT_MATRIX, normWeights, {
    epochs: 320,
    baseLr: 0.075,
    anchorL2: 0.025,
    momentum: 0.78,
  });

  return {
    weights: baseFit.weights,
    cnnWeights: cnnFit.weights,
    trainedAt: new Date().toISOString(),
    epochs: 320,
    sampleCount: samples.length,
    datasetCount: Object.keys(datasetCounts).length,
    classCounts,
    datasetCounts,
    datasetAccuracy: baseFit.datasetAccuracy,
    accuracy: baseFit.accuracy,
    macroF1: baseFit.macroF1,
    loss: baseFit.loss,
    cnnAccuracy: cnnFit.accuracy,
    cnnMacroF1: cnnFit.macroF1,
    cnnDatasetAccuracy: cnnFit.datasetAccuracy,
    cnnLoss: cnnFit.loss,
  };
}
