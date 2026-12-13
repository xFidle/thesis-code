import { Stack } from 'expo-router/stack';

import { AppProviders } from '@/providers/app-providers';

import '../global.css';

export const unstable_settings = { anchor: '(tabs)' };

export default function RootLayout() {
  return (
    <AppProviders>
      <Stack>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="result" options={{ title: 'Results' }} />
      </Stack>
    </AppProviders>
  );
}
