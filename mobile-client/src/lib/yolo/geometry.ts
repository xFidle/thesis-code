export type Size = { width: number; height: number };
export type Box = Size & { x: number; y: number };

export function fit(content: Size, frame: Size): Box {
  const scale = Math.min(frame.width / content.width, frame.height / content.height);
  const width = content.width * scale;
  const height = content.height * scale;
  return { x: (frame.width - width) / 2, y: (frame.height - height) / 2, width, height };
}

export function project(box: Box, content: Size, frame: Size): Box {
  const area = fit(content, frame);
  const scale = area.width / content.width;
  return {
    x: area.x + box.x * scale,
    y: area.y + box.y * scale,
    width: box.width * scale,
    height: box.height * scale,
  };
}
