import { Pressable } from 'react-native';
import Animated, { Easing, FadeInDown, FadeOutUp, ReduceMotion } from 'react-native-reanimated';

import { Icon } from '@/components/atoms/icon';
import { Text } from '@/components/atoms/text';

const EASE_OUT = Easing.bezier(0.23, 1, 0.32, 1);
const entering = FadeInDown.duration(250).easing(EASE_OUT).reduceMotion(ReduceMotion.System);
const exiting = FadeOutUp.duration(200).easing(EASE_OUT).reduceMotion(ReduceMotion.System);

type ToastProps = {
  message: string;
  onDismiss: () => void;
};

export function Toast({ message, onDismiss }: ToastProps) {
  return (
    <Animated.View
      entering={entering}
      exiting={exiting}
      pointerEvents="box-none"
      className="absolute inset-x-4 top-safe-offset-2"
    >
      <Pressable
        role="alert"
        aria-live="assertive"
        accessibilityHint="Dismisses the message"
        onPress={onDismiss}
        className="flex-row items-center gap-3 rounded-2xl border border-border bg-card px-4 py-3 shadow-lg active:opacity-80"
      >
        <Icon
          ios="exclamationmark.circle.fill"
          android="error"
          size={22}
          tintColorClassName="accent-destructive"
        />
        <Text className="flex-1 font-inter-medium text-base text-foreground">{message}</Text>
      </Pressable>
    </Animated.View>
  );
}
