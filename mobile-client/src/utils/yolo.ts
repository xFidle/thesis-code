import { type Box, type Size, fit } from './geometry';

export const INPUT = { width: 320, height: 320 };
const CONF = 0.25;
const IOU = 0.45;

type Candidate = { box: Box; score: number };

const area = (box: Box) => box.width * box.height;

function iou(a: Box, b: Box) {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  const overlap = Math.max(0, width) * Math.max(0, height);
  return overlap / (area(a) + area(b) - overlap);
}

export function toBoxes(output: Float32Array, photo: Size): Box[] {
  const anchors = output.length / 5;
  const frame = fit(photo, INPUT);
  const scale = frame.width / photo.width;
  const channel = (c: number, i: number) => output[c * anchors + i];
  const toPhotoX = (x: number) =>
    Math.min(Math.max((x * INPUT.width - frame.x) / scale, 0), photo.width);
  const toPhotoY = (y: number) =>
    Math.min(Math.max((y * INPUT.height - frame.y) / scale, 0), photo.height);

  const candidates: Candidate[] = [];
  for (let i = 0; i < anchors; i++) {
    const score = channel(4, i);
    if (score < CONF) continue;
    const left = toPhotoX(channel(0, i) - channel(2, i) / 2);
    const top = toPhotoY(channel(1, i) - channel(3, i) / 2);
    const right = toPhotoX(channel(0, i) + channel(2, i) / 2);
    const bottom = toPhotoY(channel(1, i) + channel(3, i) / 2);
    candidates.push({ score, box: { x: left, y: top, width: right - left, height: bottom - top } });
  }

  const kept: Box[] = [];
  for (const { box } of candidates.sort((a, b) => b.score - a.score)) {
    if (kept.every((other) => iou(other, box) <= IOU)) kept.push(box);
  }
  return kept.sort((a, b) => area(b) - area(a));
}
