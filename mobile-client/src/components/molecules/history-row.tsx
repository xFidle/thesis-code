import { Pressable, View } from 'react-native';

import { Icon } from '@/components/atoms/icon';
import { Image } from '@/components/atoms/image';
import { PressableScale } from '@/components/atoms/pressable-scale';
import { Text } from '@/components/atoms/text';

type HistoryRowProps = {
  photo: string;
  title: string;
  date: string;
  confirmed: number;
  total: number;
  onPress: () => void;
  onDelete: () => void;
};

export function HistoryRow({
  photo,
  title,
  date,
  confirmed,
  total,
  onPress,
  onDelete,
}: HistoryRowProps) {
  const done = confirmed === total;

  return (
    <PressableScale
      accessibilityRole="button"
      accessibilityHint="Shows scan results"
      onPress={onPress}
      scaleTo={0.98}
      className="flex-row items-center gap-3 rounded-lg border border-edge bg-card p-3"
    >
      <Image source={photo} contentFit="cover" className="size-20 rounded-lg bg-muted" />
      <View className="flex-1 gap-1.5">
        <Text numberOfLines={2} className="font-inter-semibold text-base text-foreground">
          {title}
        </Text>
        <Text className="font-inter text-xs text-muted-foreground">{date}</Text>
        <View className="flex-row items-center gap-1">
          <Icon
            ios={done ? 'checkmark.circle.fill' : 'questionmark.circle.fill'}
            android={done ? 'check_circle' : 'help'}
            size={14}
            tintColorClassName={done ? 'accent-success' : 'accent-warning'}
          />
          <Text className={`font-inter-medium text-xs ${done ? 'text-success' : 'text-warning'}`}>
            {confirmed}/{total} confirmed
          </Text>
        </View>
      </View>
      <Pressable
        accessibilityRole="button"
        accessibilityLabel="Delete scan"
        hitSlop={8}
        onPress={onDelete}
        className="active:opacity-70"
      >
        <Icon ios="trash" android="delete" size={20} tintColorClassName="accent-primary" />
      </Pressable>
    </PressableScale>
  );
}
