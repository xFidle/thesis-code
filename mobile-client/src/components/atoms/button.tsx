import type { PropsWithChildren } from 'react';
import { ActivityIndicator, Pressable } from 'react-native';

import { IconClassContext } from './icon';
import { TextClassContext } from './text';

const variants = {
  primary: {
    container: 'bg-primary',
    label: 'font-inter-medium text-lg text-primary-foreground',
    accent: 'accent-primary-foreground',
  },
  outline: {
    container: 'bg-background',
    label: 'font-inter-medium text-lg text-primary',
    accent: 'accent-primary',
  },
};

type ButtonProps = PropsWithChildren<{
  variant?: keyof typeof variants;
  loading?: boolean;
  disabled?: boolean;
  className?: string;
  onPress?: () => void;
}>;

export function Button({
  variant = 'primary',
  loading,
  disabled,
  className,
  onPress,
  children,
}: ButtonProps) {
  const styles = variants[variant];

  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: disabled || loading, busy: loading }}
      disabled={disabled || loading}
      onPress={onPress}
      className={`h-14 flex-row items-center justify-center gap-3 rounded-full border-2 border-primary px-8 active:opacity-80 ${styles.container} ${disabled ? 'opacity-60' : ''} ${className ?? ''}`}
    >
      {loading ? (
        <ActivityIndicator colorClassName={styles.accent} />
      ) : (
        <TextClassContext value={styles.label}>
          <IconClassContext value={styles.accent}>{children}</IconClassContext>
        </TextClassContext>
      )}
    </Pressable>
  );
}
