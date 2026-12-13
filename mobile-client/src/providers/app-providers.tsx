import {
  Inter_400Regular,
  Inter_500Medium,
  Inter_600SemiBold,
  useFonts,
} from '@expo-google-fonts/inter';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ThemeProvider } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { type PropsWithChildren, useEffect } from 'react';
import { SafeAreaListener, SafeAreaProvider } from 'react-native-safe-area-context';
import { Uniwind } from 'uniwind';

import { useNavigationTheme } from '@/hooks/use-navigation-theme';

SplashScreen.preventAutoHideAsync();

const queryClient = new QueryClient();

export function AppProviders({ children }: PropsWithChildren) {
  const navigationTheme = useNavigationTheme();
  const [fontsLoaded, fontError] = useFonts({
    Inter_400Regular,
    Inter_500Medium,
    Inter_600SemiBold,
  });

  const ready = fontsLoaded || fontError !== null;
  useEffect(() => {
    if (ready) SplashScreen.hide();
  }, [ready]);
  if (!ready) return null;

  return (
    <SafeAreaProvider>
      <SafeAreaListener onChange={({ insets }) => Uniwind.updateInsets(insets)}>
        <QueryClientProvider client={queryClient}>
          <ThemeProvider value={navigationTheme}>{children}</ThemeProvider>
        </QueryClientProvider>
      </SafeAreaListener>
    </SafeAreaProvider>
  );
}
