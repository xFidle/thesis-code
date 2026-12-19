export type Size = { width: number; height: number };
export type Box = Size & { x: number; y: number };

export const area = (box: Box) => box.width * box.height;

const clamp = (value: number, max: number) => Math.min(Math.max(value, 0), max);

export function fit(content: Size, frame: Size): Box {
  const scale = Math.min(frame.width / content.width, frame.height / content.height);
  const width = content.width * scale;
  const height = content.height * scale;
  return { x: (frame.width - width) / 2, y: (frame.height - height) / 2, width, height };
}

export function unproject(box: Box, content: Size, frame: Size): Box {
  const placed = fit(content, frame);
  const scale = placed.width / content.width;
  const x = clamp((box.x - placed.x) / scale, content.width);
  const y = clamp((box.y - placed.y) / scale, content.height);
  return {
    x,
    y,
    width: clamp((box.x + box.width - placed.x) / scale, content.width) - x,
    height: clamp((box.y + box.height - placed.y) / scale, content.height) - y,
  };
}

export function project(box: Box, content: Size, frame: Size): Box {
  const placed = fit(content, frame);
  const scale = placed.width / content.width;
  return {
    x: placed.x + box.x * scale,
    y: placed.y + box.y * scale,
    width: box.width * scale,
    height: box.height * scale,
  };
}
