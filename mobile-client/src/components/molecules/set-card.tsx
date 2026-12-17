import { useState } from 'react';
import { Pressable, View } from 'react-native';

import type { Prediction, Quantiles, SetResponse } from '@/api/types';
import { BricklinkLink } from '@/components/atoms/bricklink-link';
import { ConfirmButton } from '@/components/atoms/confirm-button';
import { Image } from '@/components/atoms/image';
import { MatchPercent } from '@/components/atoms/match-percent';
import { PhotoButton } from '@/components/atoms/photo-button';
import { PressableScale } from '@/components/atoms/pressable-scale';
import { ReleaseYear } from '@/components/atoms/release-year';
import { SetNumber } from '@/components/atoms/set-number';
import { SimilarityBar } from '@/components/atoms/similarity-bar';
import { Text } from '@/components/atoms/text';

type SetCardProps = {
  prediction: Prediction;
  quantiles: Quantiles;
  set?: SetResponse;
  image?: string;
  price?: string;
  confirmed: boolean;
  locked: boolean;
  onPress: () => void;
  onConfirm: () => void;
  onImagePress: () => void;
  onReferencePress: () => void;
};

export function SetCard({
  prediction,
  quantiles,
  set,
  image,
  price,
  confirmed,
  locked,
  onPress,
  onConfirm,
  onImagePress,
  onReferencePress,
}: SetCardProps) {
  const [aspectRatio, setAspectRatio] = useState(4 / 3);

  return (
    <PressableScale
      accessibilityRole="button"
      accessibilityHint="Shows set details"
      onPress={onPress}
      className={`overflow-hidden rounded-lg border-edge bg-card shadow-sm ${confirmed ? 'border-2' : 'border'}`}
    >
      {confirmed && <View pointerEvents="none" className="absolute inset-0 bg-primary/5" />}
      <Pressable
        accessibilityRole="imagebutton"
        accessibilityLabel={set ? `${set.name} instructions, full screen` : undefined}
        disabled={!set}
        onPress={onImagePress}
        className="bg-muted px-8 pt-14 pb-8"
      >
        <Image
          source={image}
          contentFit="contain"
          transition={150}
          onLoad={({ source }) => setAspectRatio(source.width / source.height)}
          style={{ aspectRatio }}
          className="w-full"
        />
      </Pressable>
      <SimilarityBar similarity={prediction.similarity} quantiles={quantiles} />
      {confirmed && (
        <View
          pointerEvents="none"
          className="absolute top-3 left-3 rounded-lg bg-primary px-3 py-1"
        >
          <Text className="font-inter-semibold text-sm text-primary-foreground">Your set</Text>
        </View>
      )}
      <View className="absolute top-3 right-3">
        <ConfirmButton confirmed={confirmed} disabled={locked} onPress={onConfirm} />
      </View>
      <View className="gap-2 px-4 pt-4 pb-3">
        <View className="flex-row items-center gap-2">
          <View className="-ml-2">
            <SetNumber no={set?.no ?? prediction.set_no} />
          </View>
          {set && <ReleaseYear year={set.year_released} />}
          <View className="ml-auto">
            <MatchPercent similarity={prediction.similarity} quantiles={quantiles} />
          </View>
        </View>
        <Text numberOfLines={2} className="font-inter-semibold text-xl text-foreground">
          {set?.name ?? `Set ${prediction.set_no}`}
        </Text>
      </View>
      <View className="mx-4 min-h-16 flex-row items-center justify-between gap-3 border-t border-border py-3">
        {price ? (
          <View className="shrink">
            <Text className="font-inter-semibold text-2xl text-foreground">{price}</Text>
          </View>
        ) : (
          <Text className="font-inter text-sm text-muted-foreground">
            {set ? 'No recent sales' : ' '}
          </Text>
        )}
        <View className="flex-row items-center gap-2">
          {set && <BricklinkLink url={set.url} />}
          <PhotoButton
            accessibilityLabel="Closest reference photo, full screen"
            onPress={onReferencePress}
          />
        </View>
      </View>
    </PressableScale>
  );
}
