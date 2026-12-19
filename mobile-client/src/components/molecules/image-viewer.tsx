import { Modal, StyleSheet } from 'react-native';
import {
  GestureDetector,
  GestureHandlerRootView,
  useExclusiveGestures,
  usePanGesture,
  usePinchGesture,
  useSimultaneousGestures,
  useTapGesture,
} from 'react-native-gesture-handler';
import Animated, {
  ReduceMotion,
  useAnimatedStyle,
  useSharedValue,
  withSpring,
} from 'react-native-reanimated';

import { BoxedImage } from '@/components/atoms/boxed-image';
import { Image } from '@/components/atoms/image';
import type { Box, Size } from '@/lib/yolo/geometry';

const SETTLE = { duration: 400, dampingRatio: 1, reduceMotion: ReduceMotion.System };
const ZOOM = 2.5;

type ImageViewerProps = { uri?: string; boxed?: { size: Size; boxes: Box[] }; onClose: () => void };

export function ImageViewer({ uri, boxed, onClose }: ImageViewerProps) {
  return (
    <Modal
      visible={uri !== undefined}
      transparent
      animationType="fade"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      {/* Modal content is a separate native tree, so gestures need their own root here. */}
      <GestureHandlerRootView style={StyleSheet.absoluteFill}>
        {uri && <ZoomableImage uri={uri} boxed={boxed} onClose={onClose} />}
      </GestureHandlerRootView>
    </Modal>
  );
}

function ZoomableImage({ uri, boxed, onClose }: ImageViewerProps & { uri: string }) {
  const scale = useSharedValue(1);
  const savedScale = useSharedValue(1);
  const x = useSharedValue(0);
  const y = useSharedValue(0);
  const savedX = useSharedValue(0);
  const savedY = useSharedValue(0);

  const reset = () => {
    'worklet';
    scale.set(withSpring(1, SETTLE));
    x.set(withSpring(0, SETTLE));
    y.set(withSpring(0, SETTLE));
    savedScale.set(1);
    savedX.set(0);
    savedY.set(0);
  };

  const pinch = usePinchGesture({
    onUpdate: (event) => {
      'worklet';
      scale.set(savedScale.get() * event.scale);
    },
    onDeactivate: () => {
      'worklet';
      if (scale.get() <= 1) reset();
      else savedScale.set(scale.get());
    },
  });

  const pan = usePanGesture({
    onUpdate: (event) => {
      'worklet';
      if (savedScale.get() <= 1) return;
      x.set(savedX.get() + event.translationX);
      y.set(savedY.get() + event.translationY);
    },
    onDeactivate: () => {
      'worklet';
      savedX.set(x.get());
      savedY.set(y.get());
    },
  });

  const doubleTap = useTapGesture({
    numberOfTaps: 2,
    onDeactivate: (event) => {
      'worklet';
      if (event.canceled) return;
      if (savedScale.get() > 1) return reset();
      scale.set(withSpring(ZOOM, SETTLE));
      savedScale.set(ZOOM);
    },
  });

  const tap = useTapGesture({
    runOnJS: true,
    onDeactivate: (event) => {
      if (!event.canceled) onClose();
    },
  });

  const gesture = useSimultaneousGestures(pinch, pan, useExclusiveGestures(doubleTap, tap));

  const style = useAnimatedStyle(() => ({
    transform: [{ translateX: x.get() }, { translateY: y.get() }, { scale: scale.get() }],
  }));

  return (
    <GestureDetector gesture={gesture}>
      <Animated.View className="flex-1 bg-black/90 pt-safe pb-safe">
        <Animated.View style={style} className="flex-1">
          {boxed ? (
            <BoxedImage
              source={uri}
              {...boxed}
              accessibilityLabel="Full-screen image"
              className="flex-1"
            />
          ) : (
            <Image
              source={uri}
              accessibilityLabel="Full-screen image"
              contentFit="contain"
              className="flex-1"
            />
          )}
        </Animated.View>
      </Animated.View>
    </GestureDetector>
  );
}
