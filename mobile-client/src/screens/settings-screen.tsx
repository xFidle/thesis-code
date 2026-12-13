import { View } from 'react-native';
import { Uniwind, useUniwind } from 'uniwind';

import { Switch } from '@/components/atoms/switch';
import { Text } from '@/components/atoms/text';

export function SettingsScreen() {
  const { theme } = useUniwind();

  return (
    <View className="flex-1 bg-background pt-safe">
      <View className="m-4 flex-row items-center justify-between rounded-xl border border-border bg-card px-4 py-3">
        <Text className="font-inter-medium text-base text-foreground">Dark Mode</Text>
        <Switch
          accessibilityLabel="Dark mode"
          value={theme === 'dark'}
          onValueChange={(dark) => Uniwind.setTheme(dark ? 'dark' : 'light')}
        />
      </View>
    </View>
  );
}
