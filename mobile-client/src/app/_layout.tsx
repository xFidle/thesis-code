import { Stack } from 'expo-router/stack';

import { AppProviders } from '@/providers/app-providers';

import '../global.css';

export const unstable_settings = { anchor: '(tabs)' };

export default function RootLayout() {
  return (
    <AppProviders>
      <Stack screenOptions={{ headerTitleAlign: 'center' }}>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="review" options={{ title: 'REVIEW' }} />
        <Stack.Screen name="result" options={{ title: 'RESULTS' }} />
        <Stack.Screen name="set" options={{ title: 'SET DETAILS' }} />
      </Stack>
    </AppProviders>
  );
}
