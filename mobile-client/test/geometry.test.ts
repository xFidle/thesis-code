import { project, unproject } from '@/lib/yolo/geometry';

describe('unproject', () => {
  it('maps a box drawn on a letterboxed frame back to photo pixels, clamped to the photo', () => {
    const box = { x: 40, y: 40, width: 60, height: 40 };
    const photo = { width: 400, height: 200 };
    const frame = { width: 200, height: 200 };

    expect(unproject(box, photo, frame)).toEqual({ x: 80, y: 0, width: 120, height: 60 });
  });
});

describe('project', () => {
  it('places a box of a wide photo inside a letterboxed frame', () => {
    const box = { x: 100, y: 50, width: 200, height: 100 };
    const photo = { width: 400, height: 200 };
    const frame = { width: 200, height: 200 };

    expect(project(box, photo, frame)).toEqual({ x: 50, y: 75, width: 100, height: 50 });
  });

  it('places a box of a tall photo inside a pillarboxed frame', () => {
    const box = { x: 0, y: 300, width: 300, height: 300 };
    const photo = { width: 300, height: 600 };
    const frame = { width: 400, height: 200 };

    expect(project(box, photo, frame)).toEqual({ x: 150, y: 100, width: 100, height: 100 });
  });
});
