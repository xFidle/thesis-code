import { type Box, type Size, area, unproject } from './geometry';

export const INPUT = { width: 320, height: 320 };
const CHANNELS = 5;
const CONF = 0.25;
const IOU = 0.45;

type Candidate = { box: Box; score: number };

function iou(a: Box, b: Box) {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  const overlap = Math.max(0, width) * Math.max(0, height);
  return overlap / (area(a) + area(b) - overlap);
}

export function toBoxes(output: Float32Array, photo: Size): Box[] {
  const anchors = output.length / CHANNELS;
  const channel = (c: number, i: number) => output[c * anchors + i];

  const candidates: Candidate[] = [];
  for (let i = 0; i < anchors; i++) {
    const score = channel(4, i);
    if (score < CONF) continue;
    const width = channel(2, i) * INPUT.width;
    const height = channel(3, i) * INPUT.height;
    const x = channel(0, i) * INPUT.width - width / 2;
    const y = channel(1, i) * INPUT.height - height / 2;
    candidates.push({ score, box: unproject({ x, y, width, height }, photo, INPUT) });
  }

  const kept: Box[] = [];
  for (const { box } of candidates.sort((a, b) => b.score - a.score)) {
    if (kept.every((other) => iou(other, box) <= IOU)) kept.push(box);
  }
  return kept;
}
