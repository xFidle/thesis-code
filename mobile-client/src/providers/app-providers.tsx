import {
  Inter_400Regular,
  Inter_500Medium,
  Inter_600SemiBold,
  Inter_700Bold,
  useFonts,
} from '@expo-google-fonts/inter';
import { ThemeProvider } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { type PropsWithChildren, useEffect } from 'react';
import { SafeAreaListener, SafeAreaProvider } from 'react-native-safe-area-context';
import { Uniwind } from 'uniwind';

import { useNavigationTheme } from '@/hooks/use-navigation-theme';

import { QueryProvider } from './query-provider';
import { ToastHost } from './toast-host';

SplashScreen.preventAutoHideAsync();

export function AppProviders({ children }: PropsWithChildren) {
  const navigationTheme = useNavigationTheme();
  const [fontsLoaded, fontError] = useFonts({
    Inter_400Regular,
    Inter_500Medium,
    Inter_600SemiBold,
    Inter_700Bold,
  });

  const ready = fontsLoaded || fontError !== null;
  useEffect(() => {
    if (ready) SplashScreen.hide();
  }, [ready]);
  if (!ready) return null;

  return (
    <SafeAreaProvider>
      <SafeAreaListener onChange={({ insets }) => Uniwind.updateInsets(insets)}>
        <QueryProvider>
          <ThemeProvider value={navigationTheme}>{children}</ThemeProvider>
        </QueryProvider>
        <ToastHost />
      </SafeAreaListener>
    </SafeAreaProvider>
  );
}
