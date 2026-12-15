import { View } from 'react-native';

import { Text } from './text';

export function SetNumber({ no }: { no: string }) {
  return (
    <View className="rounded-lg bg-muted px-2 py-0.5">
      <Text className="font-inter-medium text-xs text-foreground">{no}</Text>
    </View>
  );
}
