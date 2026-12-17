import { Pressable } from 'react-native';

import { Icon } from './icon';

type PhotoButtonProps = { accessibilityLabel: string; onPress: () => void };

export function PhotoButton({ accessibilityLabel, onPress }: PhotoButtonProps) {
  return (
    <Pressable
      accessibilityRole="imagebutton"
      accessibilityLabel={accessibilityLabel}
      hitSlop={8}
      onPress={onPress}
      className="size-8.5 items-center justify-center rounded-xl border border-black bg-card active:opacity-70"
    >
      <Icon ios="photo" android="image" size={18} tintColorClassName="accent-primary" />
    </Pressable>
  );
}
