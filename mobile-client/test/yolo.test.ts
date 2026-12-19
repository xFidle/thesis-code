import { toBoxes } from '@/lib/yolo/yolo';

type Anchor = [cx: number, cy: number, width: number, height: number, score: number];

function output(...anchors: Anchor[]) {
  return Float32Array.from([0, 1, 2, 3, 4].flatMap((channel) => anchors.map((a) => a[channel])));
}

const photo = { width: 640, height: 480 };

describe('toBoxes', () => {
  it('maps confident anchors back to photo pixels and drops the rest', () => {
    const boxes = toBoxes(output([0.5, 0.5, 0.25, 0.25, 0.9], [0.2, 0.2, 0.1, 0.1, 0.1]), photo);

    expect(boxes).toEqual([{ x: 240, y: 160, width: 160, height: 160 }]);
  });

  it('collapses overlapping duplicates into the most confident one', () => {
    const boxes = toBoxes(
      output(
        [0.515625, 0.5, 0.25, 0.25, 0.8],
        [0.5, 0.5, 0.25, 0.25, 0.9],
        [0.125, 0.5, 0.125, 0.125, 0.5],
      ),
      photo,
    );

    expect(boxes).toEqual([
      { x: 240, y: 160, width: 160, height: 160 },
      { x: 40, y: 200, width: 80, height: 80 },
    ]);
  });

  it('clamps boxes reaching into the letterbox padding of a portrait photo', () => {
    const boxes = toBoxes(output([0.125, 0.5, 0.25, 0.125, 0.9]), { width: 480, height: 640 });

    expect(boxes).toEqual([{ x: 0, y: 280, width: 80, height: 80 }]);
  });

  it('orders boxes from the largest to the smallest', () => {
    const boxes = toBoxes(
      output([0.125, 0.5, 0.125, 0.125, 0.9], [0.5, 0.5, 0.25, 0.25, 0.6]),
      photo,
    );

    expect(boxes).toEqual([
      { x: 240, y: 160, width: 160, height: 160 },
      { x: 40, y: 200, width: 80, height: 80 },
    ]);
  });
});
