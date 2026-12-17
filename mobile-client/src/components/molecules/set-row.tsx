import { Pressable, View } from 'react-native';

import type { Prediction, Quantiles, SetResponse } from '@/api/types';
import { BricklinkLink } from '@/components/atoms/bricklink-link';
import { Image } from '@/components/atoms/image';
import { MatchPercent } from '@/components/atoms/match-percent';
import { PhotoButton } from '@/components/atoms/photo-button';
import { PressableScale } from '@/components/atoms/pressable-scale';
import { ReleaseYear } from '@/components/atoms/release-year';
import { SetNumber } from '@/components/atoms/set-number';
import { Text } from '@/components/atoms/text';

type SetRowProps = {
  prediction: Prediction;
  quantiles: Quantiles;
  set?: SetResponse;
  image?: string;
  price?: string;
  confirmed: boolean;
  onPress: () => void;
  onImagePress: () => void;
  onReferencePress: () => void;
};

export function SetRow({
  prediction,
  quantiles,
  set,
  image,
  price,
  confirmed,
  onPress,
  onImagePress,
  onReferencePress,
}: SetRowProps) {
  return (
    <PressableScale
      accessibilityRole="button"
      accessibilityHint="Shows set details"
      onPress={onPress}
      scaleTo={0.98}
      className={`flex-row items-center gap-3 overflow-hidden rounded-lg border-edge bg-card p-3 ${confirmed ? 'border-2' : 'border'}`}
    >
      {confirmed && <View pointerEvents="none" className="absolute inset-0 bg-primary/5" />}
      <Pressable
        accessibilityRole="imagebutton"
        accessibilityLabel={set ? `${set.name} instructions, full screen` : undefined}
        disabled={!set}
        onPress={onImagePress}
        className="size-20 rounded-lg bg-muted p-2 active:opacity-70"
      >
        <Image source={image} contentFit="contain" transition={150} className="size-full" />
      </Pressable>
      <View className="flex-1 gap-1.5">
        <Text numberOfLines={2} className="font-inter-semibold text-base text-foreground">
          {set?.name ?? `Set ${prediction.set_no}`}
        </Text>
        <View className="flex-row items-center gap-2">
          <View className="-ml-2">
            <SetNumber no={set?.no ?? prediction.set_no} />
          </View>
          {set && <ReleaseYear year={set.year_released} size="xs" />}
        </View>
        <View className="flex-row items-center gap-2">
          <MatchPercent similarity={prediction.similarity} quantiles={quantiles} size="xs" />
          {price && <Text className="font-inter text-xs text-muted-foreground">{price}</Text>}
        </View>
      </View>
      <View className="items-end justify-end gap-2 self-stretch">
        <PhotoButton
          accessibilityLabel="Closest reference photo, full screen"
          onPress={onReferencePress}
        />
        {set && <BricklinkLink url={set.url} />}
      </View>
    </PressableScale>
  );
}
