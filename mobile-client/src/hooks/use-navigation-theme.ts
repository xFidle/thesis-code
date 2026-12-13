import { type Theme } from 'expo-router';
import { useCSSVariable, useUniwind } from 'uniwind';

const font = (fontFamily: string, fontWeight: '400' | '500' | '600') => ({
  fontFamily,
  fontWeight,
});

export function useNavigationTheme(): Theme {
  const { theme } = useUniwind();
  const [background, foreground, border, primary] = useCSSVariable([
    '--color-background',
    '--color-foreground',
    '--color-border',
    '--color-primary',
  ]) as string[];

  return {
    dark: theme === 'dark',
    colors: {
      background,
      card: background,
      text: foreground,
      border,
      primary,
      notification: primary,
    },
    fonts: {
      regular: font('Inter_400Regular', '400'),
      medium: font('Inter_500Medium', '500'),
      bold: font('Inter_600SemiBold', '600'),
      heavy: font('Inter_600SemiBold', '600'),
    },
  };
}
