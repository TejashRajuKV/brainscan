const maxBytes = 10 * 1024 * 1024;
const pngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
const pixelChunks = new Set(['IHDR', 'PLTE', 'IDAT', 'IEND', 'tRNS']);

export function stripPngMetadata(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (!pngSignature.every((byte, index) => bytes[index] === byte)) throw new Error('Invalid PNG.');
  const parts = [bytes.subarray(0, 8)];
  for (let offset = 8; offset + 12 <= bytes.length;) {
    const length = view.getUint32(offset);
    const end = offset + 12 + length;
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
    if (end > bytes.length) throw new Error('Incomplete PNG.');
    if (['acTL', 'fcTL', 'fdAT'].includes(type)) throw new Error('Choose a single-frame image.');
    if (pixelChunks.has(type)) parts.push(bytes.subarray(offset, end));
    else if (type[0] === type[0].toUpperCase()) throw new Error('Unsupported PNG format.');
    if (type === 'IEND') return new Blob(parts, { type: 'image/png' });
    offset = end;
  }
  throw new Error('Incomplete PNG.');
}

export async function cleanScan(file) {
  if (file.size > maxBytes) throw new Error('Choose images up to 10 MB each.');
  const bytes = new Uint8Array(await file.arrayBuffer());
  const isPng = pngSignature.every((byte, index) => bytes[index] === byte);
  const isJpeg = bytes[0] === 255 && bytes[1] === 216;
  if (!isPng && !isJpeg) throw new Error('Choose a PNG or JPEG image.');
  const source = isPng ? stripPngMetadata(bytes) : new Blob([bytes], { type: 'image/jpeg' });
  const bitmap = await createImageBitmap(source);
  try {
    if (Math.min(bitmap.width, bitmap.height) < 16 || bitmap.width * bitmap.height > 16_000_000) {
      throw new Error('Choose an image at least 16 × 16 pixels and at most 16 megapixels.');
    }
    if (isPng) return source; // Keep the original pixel stream, including 16-bit samples.
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    canvas.getContext('2d').drawImage(bitmap, 0, 0);
    const pixels = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (!pixels) throw new Error('The JPEG could not be encoded.');
    const clean = stripPngMetadata(new Uint8Array(await pixels.arrayBuffer()));
    if (clean.size > maxBytes) throw new Error('The metadata-free image exceeds 10 MB.');
    return clean;
  } finally {
    bitmap.close();
  }
}

export function predictionCsv(rows) {
  const classes = [...new Set(rows.flatMap((row) => row.classes ?? []))];
  const fields = ['name', 'dataset_track', 'model_id', 'predicted', 'confidence', 'calibrated', 'low_confidence', 'abstained', 'error'];
  if (rows.some((row) => 'tumour_presence' in row)) fields.push('tumour_presence');
  const quote = (value) => {
    let text = String(value ?? '');
    if (/^[\s]*[=+\-@\t\r\n]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  };
  return [
    [...fields, ...classes.map((name) => 'prob_' + name)].join(','),
    ...rows.map((row) => [
      ...fields.map((field) => quote(row.abstained && ['predicted', 'confidence'].includes(field) ? '' : row[field])),
      ...classes.map((name) => quote(row.abstained ? '' : row.probabilities?.[row.classes?.indexOf(name)])),
    ].join(',')),
  ].join('\r\n');
}
