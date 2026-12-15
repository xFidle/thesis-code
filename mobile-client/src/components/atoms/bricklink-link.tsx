import { openBrowserAsync } from 'expo-web-browser';
import { Pressable } from 'react-native';

import { logo } from '@/assets/images/bricklink-logo.png';

import { Image } from './image';

// The wordmark is black, so it sits on a white pill to stay readable in dark mode.
export function BricklinkLink({ url }: { url: string }) {
  return (
    <Pressable
      accessibilityRole="link"
      accessibilityLabel="View on BrickLink"
      hitSlop={8}
      onPress={() => openBrowserAsync(url)}
      className="rounded-full border border-border bg-white px-3 py-2 active:opacity-70"
    >
      <Image source={logo} contentFit="contain" className="h-4 w-17.25" />
    </Pressable>
  );
}
