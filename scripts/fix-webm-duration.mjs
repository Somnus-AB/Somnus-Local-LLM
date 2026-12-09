// Adds the missing Duration to a WebM recorded in a browser (MediaRecorder leaves it out, so players show 0:00 and
// can't seek well). Usage: node scripts/fix-webm-duration.mjs <in.webm> <out.webm> <seconds>
// Get the seconds from the browser: load the video, set currentTime = 1e9, then read video.duration.
// Only the Segment Info element changes; MediaRecorder writes the Segment with an unknown size and no SeekHead, so
// nothing else points at byte offsets. The script refuses files where that is not the case.
import fs from 'node:fs';

const [input, output, secondsArg] = process.argv.slice(2);
const seconds = Number(secondsArg);
if (!input || !output || !(seconds > 0)) {
  console.error('usage: node scripts/fix-webm-duration.mjs <in.webm> <out.webm> <seconds>');
  process.exit(2);
}

const buf = fs.readFileSync(input);

/** Reads an EBML element id (keeps the length marker bits). */
function readId(pos) {
  const first = buf[pos];
  let len = 1;
  while (len <= 4 && !(first & (0x80 >> (len - 1)))) len++;
  if (len > 4) throw new Error(`bad element id at ${pos}`);
  let id = 0;
  for (let i = 0; i < len; i++) id = id * 256 + buf[pos + i];
  return { id, len };
}

/** Reads an EBML size (vint); `unknown` when all value bits are 1. */
function readSize(pos) {
  const first = buf[pos];
  let len = 1;
  while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++;
  if (len > 8) throw new Error(`bad size at ${pos}`);
  let value = first & (0xff >> len);
  let allOnes = value === 0xff >> len;
  for (let i = 1; i < len; i++) {
    value = value * 256 + buf[pos + i];
    if (buf[pos + i] !== 0xff) allOnes = false;
  }
  return { value, len, unknown: allOnes };
}

function size8(n) {
  const b = Buffer.alloc(8);
  b[0] = 0x01;
  b.writeUIntBE(n, 2, 6);
  return b;
}

const EBML = 0x1a45dfa3;
const SEGMENT = 0x18538067;
const SEEKHEAD = 0x114d9b74;
const INFO = 0x1549a966;
const TIMECODE_SCALE = 0x2ad7b1;
const DURATION = 0x4489;

let pos = 0;
const head = readId(pos);
if (head.id !== EBML) throw new Error('not a WebM/EBML file');
const headSize = readSize(pos + head.len);
pos += head.len + headSize.len + headSize.value;

const seg = readId(pos);
if (seg.id !== SEGMENT) throw new Error('no Segment after the EBML header');
const segSize = readSize(pos + seg.len);
if (!segSize.unknown) throw new Error('the Segment has a fixed size; this simple fixer only handles MediaRecorder files');
let child = pos + seg.len + segSize.len;

for (;;) {
  const el = readId(child);
  const sz = readSize(child + el.len);
  const bodyStart = child + el.len + sz.len;
  if (el.id === SEEKHEAD) throw new Error('the file has a SeekHead (byte offsets would move); use ffmpeg instead');
  if (el.id === INFO) {
    let scale = 1_000_000;
    let p = bodyStart;
    const end = bodyStart + sz.value;
    while (p < end) {
      const c = readId(p);
      const cs = readSize(p + c.len);
      const v = p + c.len + cs.len;
      if (c.id === DURATION) throw new Error('the file already has a Duration');
      if (c.id === TIMECODE_SCALE) scale = buf.readUIntBE(v, cs.value);
      p = v + cs.value;
    }
    const duration = Buffer.alloc(11);
    duration.writeUInt16BE(DURATION, 0);
    duration[2] = 0x88; // size 8
    duration.writeDoubleBE((seconds * 1e9) / scale, 3);
    const body = Buffer.concat([buf.subarray(bodyStart, end), duration]);
    const idBytes = buf.subarray(child, child + el.len);
    const out = Buffer.concat([buf.subarray(0, child), idBytes, size8(body.length), body, buf.subarray(end)]);
    fs.writeFileSync(output, out);
    console.log(`Duration ${seconds}s written (${out.length} bytes) → ${output}`);
    break;
  }
  if (sz.unknown) throw new Error('reached an element of unknown size before Info');
  child = bodyStart + sz.value;
}
