import { router } from 'expo-router';
import { useState } from 'react';
import { ScrollView } from 'react-native';

import type { Prediction } from '@/api/types';
import { Image } from '@/components/atoms/image';
import { Text } from '@/components/atoms/text';
import { ImageViewer } from '@/components/molecules/image-viewer';
import { SetCard } from '@/components/molecules/set-card';
import { useCutout, useSet } from '@/hooks/use-bricklink';
import { useConfirmSet, useScan } from '@/hooks/use-prediction';
import { formatPrice } from '@/utils/format-price';

type MatchRowProps = ReturnType<typeof useConfirmSet> & {
  scanId: string;
  prediction: Prediction;
  onImagePress: (uri: string) => void;
};

function MatchRow({ scanId, prediction, onImagePress, confirmed, locked, confirm }: MatchRowProps) {
  const { data: set } = useSet(prediction.set_no);
  const { data: image } = useCutout(set?.box_image_path);

  return (
    <SetCard
      prediction={prediction}
      set={set}
      image={image}
      price={set?.price ? formatPrice(set.price.avg, set.price.currency_code) : undefined}
      confirmed={confirmed === prediction.label}
      locked={locked}
      onConfirm={() =>
        confirm(prediction.label, set ? `${set.name} (${set.no})` : prediction.set_no)
      }
      onImagePress={() => image && onImagePress(image)}
      onPress={() =>
        router.push({ pathname: '/set', params: { scan: scanId, label: prediction.label } })
      }
    />
  );
}

type ResultScreenProps = { id: string };

export function ResultScreen({ id }: ResultScreenProps) {
  const { data: scan } = useScan(id);
  const confirmation = useConfirmSet(id);
  const [viewing, setViewing] = useState<string>();

  return (
    <ScrollView className="flex-1 bg-background" contentContainerClassName="gap-4 p-4">
      {scan && (
        <Image
          source={scan.photo}
          accessibilityLabel="Scanned photo"
          contentFit="contain"
          className="h-56 w-full rounded-xl bg-card"
        />
      )}
      <Text className="font-inter-medium text-base text-muted-foreground">
        {scan
          ? 'Tap a set for details, ✓ to confirm it'
          : 'This scan is no longer available. Go back and take a new photo.'}
      </Text>
      {scan?.prediction.predictions.map(({ prediction }) => (
        <MatchRow
          key={prediction.label}
          scanId={id}
          prediction={prediction}
          onImagePress={setViewing}
          {...confirmation}
        />
      ))}
      <ImageViewer uri={viewing} onClose={() => setViewing(undefined)} />
    </ScrollView>
  );
}
