import type { PropsWithChildren } from 'react';
import { View } from 'react-native';

import type { SinglePredictionResponse } from '@/api/types';
import { Icon } from '@/components/atoms/icon';
import { Image } from '@/components/atoms/image';
import { Text } from '@/components/atoms/text';

function badgeTone(percent: number) {
  if (percent >= 90) return { badge: 'bg-success-muted', text: 'text-success' };
  if (percent >= 75) return { badge: 'bg-warning-muted', text: 'text-warning' };
  return { badge: 'bg-destructive-muted', text: 'text-destructive' };
}

type SetCardProps = PropsWithChildren<{
  match: SinglePredictionResponse;
  selected?: boolean;
}>;

export function SetCard({ match: { prediction, bricklink }, selected, children }: SetCardProps) {
  const setNumber = prediction.label.split('_')[0];
  const percent = Math.round(prediction.similarity * 100);
  const tone = badgeTone(percent);

  return (
    <View
      className={`flex-row items-center gap-4 rounded-xl border bg-card p-4 ${selected ? 'border-primary' : 'border-border'}`}
    >
      <Image
        source={bricklink?.instruction.image_url}
        accessibilityLabel={bricklink ? `${bricklink.set.name} instructions` : undefined}
        contentFit="contain"
        className="h-16 w-24"
      />
      <View className="flex-1 gap-1">
        <Text className="font-inter-semibold text-lg text-foreground">
          {bricklink?.set.name ?? `Set ${setNumber}`}
        </Text>
        <View className="flex-row items-center gap-2">
          <Icon ios="number" android="tag" size={16} tintColorClassName="accent-muted-foreground" />
          <Text className="font-inter text-base text-foreground">{setNumber}</Text>
        </View>
        {children}
      </View>
      <View className={`self-start rounded-full px-3 py-1 ${tone.badge}`}>
        <Text className={`font-inter-semibold text-sm ${tone.text}`}>{percent}%</Text>
      </View>
    </View>
  );
}
