import { Pressable } from 'react-native';

import { Icon } from './icon';

type ConfirmButtonProps = { confirmed: boolean; disabled: boolean; onPress: () => void };

export function ConfirmButton({ confirmed, disabled, onPress }: ConfirmButtonProps) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={confirmed ? 'Confirmed as my set' : 'Confirm as my set'}
      accessibilityState={{ disabled, selected: confirmed }}
      disabled={disabled}
      onPress={onPress}
      hitSlop={6}
      className={`size-11 items-center justify-center rounded-full border-2 border-primary shadow-md active:opacity-70 ${confirmed ? 'bg-primary' : 'bg-card'} ${disabled && !confirmed ? 'opacity-40' : ''}`}
    >
      <Icon
        ios="checkmark"
        android="check"
        size={22}
        tintColorClassName={confirmed ? 'accent-primary-foreground' : 'accent-primary'}
      />
    </Pressable>
  );
}
