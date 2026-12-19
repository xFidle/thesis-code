import { type ComponentProps, useState } from 'react';
import { View } from 'react-native';

import { type Box, type Size, project } from '@/lib/yolo/geometry';

import { Image } from './image';

type BoxedImageProps = ComponentProps<typeof Image> & {
  source: string;
  size: Size;
  boxes: Box[];
};

export function BoxedImage({ size, boxes, className, ...props }: BoxedImageProps) {
  const [frame, setFrame] = useState<Size>();

  return (
    <View className={className} onLayout={(event) => setFrame(event.nativeEvent.layout)}>
      <Image {...props} contentFit="contain" className="flex-1" />
      {frame &&
        boxes
          .map((box) => project(box, size, frame))
          .map((area, i) => (
            <View
              key={i}
              pointerEvents="none"
              className="absolute rounded-sm border-2 border-primary"
              style={{ left: area.x, top: area.y, width: area.width, height: area.height }}
            />
          ))}
    </View>
  );
}
