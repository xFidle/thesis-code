import { useState } from 'react';
import { Pressable, View } from 'react-native';

import type { Prediction, SetResponse } from '@/api/types';
import { BricklinkLink } from '@/components/atoms/bricklink-link';
import { ConfirmButton } from '@/components/atoms/confirm-button';
import { Image } from '@/components/atoms/image';
import { SimilarityBadge } from '@/components/atoms/similarity-badge';
import { Text } from '@/components/atoms/text';

type SetCardProps = {
  prediction: Prediction;
  set?: SetResponse;
  image?: string;
  price?: string;
  confirmed: boolean;
  locked: boolean;
  onPress: () => void;
  onConfirm: () => void;
  onImagePress: () => void;
};

export function SetCard({
  prediction,
  set,
  image,
  price,
  confirmed,
  locked,
  onPress,
  onConfirm,
  onImagePress,
}: SetCardProps) {
  const [aspectRatio, setAspectRatio] = useState(4 / 3);

  return (
    <Pressable
      accessibilityRole="button"
      accessibilityHint="Shows set details"
      onPress={onPress}
      className={`rounded-3xl border-2 bg-card shadow-lg active:opacity-90 ${confirmed ? 'border-primary' : 'border-transparent'}`}
    >
      <Pressable
        accessibilityRole="imagebutton"
        accessibilityLabel={set ? `${set.name} instructions, full screen` : undefined}
        disabled={!set}
        onPress={onImagePress}
        className="overflow-hidden rounded-t-[22px] p-4"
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
      <View pointerEvents="box-none" className="absolute inset-x-3 top-3 flex-row justify-between">
        <SimilarityBadge similarity={prediction.similarity} />
        <ConfirmButton confirmed={confirmed} disabled={locked} onPress={onConfirm} />
      </View>
      <View className="gap-1 p-4">
        <Text numberOfLines={2} className="font-inter-semibold text-lg text-foreground">
          {set?.name ?? `Set ${prediction.set_no}`}
        </Text>
        <Text className="font-inter text-sm text-muted-foreground">
          {set ? `${set.no} · ${set.year_released}` : prediction.set_no}
        </Text>
        <View className="mt-2 min-h-9 flex-row items-center justify-between gap-3">
          <Text className="font-inter text-sm text-muted-foreground">
            {price && (
              <>
                Avg. sold{' '}
                <Text className="font-inter-semibold text-base text-foreground">{price}</Text>
              </>
            )}
          </Text>
          {set && <BricklinkLink url={set.url} />}
        </View>
      </View>
    </Pressable>
  );
}
