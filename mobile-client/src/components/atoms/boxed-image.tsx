import { type ComponentProps, useState } from 'react';
import { View } from 'react-native';

import { type Box, type Size, project } from '@/lib/yolo/geometry';

import { Image } from './image';

type BoxedImageProps = ComponentProps<typeof Image> & { source: string; size: Size; box: Box };

export function BoxedImage({ size, box, className, ...props }: BoxedImageProps) {
  const [frame, setFrame] = useState<Size>();
  const area = frame && project(box, size, frame);

  return (
    <View className={className} onLayout={(event) => setFrame(event.nativeEvent.layout)}>
      <Image {...props} contentFit="contain" className="flex-1" />
      {area && (
        <View
          pointerEvents="none"
          className="absolute rounded-sm border-2 border-primary"
          style={{ left: area.x, top: area.y, width: area.width, height: area.height }}
        />
      )}
    </View>
  );
}
