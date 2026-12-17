import { router } from 'expo-router';
import { useState } from 'react';
import { Pressable, ScrollView } from 'react-native';

import { fileUrl } from '@/api';
import type { Prediction, Quantiles } from '@/api/types';
import { Image } from '@/components/atoms/image';
import { SectionTitle } from '@/components/atoms/section-title';
import { Text } from '@/components/atoms/text';
import { ImageViewer } from '@/components/molecules/image-viewer';
import { SetCard } from '@/components/molecules/set-card';
import { SetRow } from '@/components/molecules/set-row';
import { useCutout, useSet } from '@/hooks/use-bricklink';
import { useConfirmSet, useScan } from '@/hooks/use-prediction';
import { formatPrice } from '@/utils/format-price';

type MatchRowProps = ReturnType<typeof useConfirmSet> & {
  scanId: string;
  prediction: Prediction;
  quantiles: Quantiles;
  featured: boolean;
  onImagePress: (uri: string) => void;
};

function MatchRow({
  scanId,
  prediction,
  quantiles,
  featured,
  onImagePress,
  confirmed,
  locked,
  confirm,
}: MatchRowProps) {
  const { data: set } = useSet(prediction.set_no);
  const { data: image } = useCutout(set?.box_image_path);
  const price = set?.price;

  const props = {
    prediction,
    quantiles,
    set,
    image,
    price: price ? formatPrice(price.avg, price.currency_code) : undefined,
    confirmed: confirmed === prediction.label,
    onImagePress: () => image && onImagePress(image),
    onReferencePress: () => onImagePress(fileUrl(prediction.uri)),
    onPress: () =>
      router.push({ pathname: '/set', params: { scan: scanId, label: prediction.label } }),
  };

  if (!featured) return <SetRow {...props} />;

  return (
    <SetCard
      {...props}
      locked={locked}
      onConfirm={() =>
        confirm(prediction.label, set ? `${set.name} (${set.no})` : prediction.set_no)
      }
    />
  );
}

type ResultScreenProps = { id: string };

export function ResultScreen({ id }: ResultScreenProps) {
  const { data: scan } = useScan(id);
  const confirmation = useConfirmSet(id);
  const [viewing, setViewing] = useState<string>();
  const [best, ...others] = scan?.prediction.predictions ?? [];

  return (
    <ScrollView
      className="flex-1 bg-background"
      contentContainerClassName="gap-3 p-4 pb-safe-offset-4"
    >
      {scan ? (
        <>
          {best && (
            <>
              <SectionTitle>Best match</SectionTitle>
              <MatchRow
                scanId={id}
                prediction={best}
                quantiles={scan.prediction.quantiles}
                featured
                onImagePress={setViewing}
                {...confirmation}
              />
            </>
          )}
          {others.length > 0 && <SectionTitle>Other matches</SectionTitle>}
          {others.map((prediction) => (
            <MatchRow
              key={prediction.label}
              scanId={id}
              prediction={prediction}
              quantiles={scan.prediction.quantiles}
              featured={false}
              onImagePress={setViewing}
              {...confirmation}
            />
          ))}
          <SectionTitle>Your photo</SectionTitle>
          <Pressable
            accessibilityRole="imagebutton"
            accessibilityLabel="Scanned photo, full screen"
            onPress={() => setViewing(scan.photo)}
            className="active:opacity-70"
          >
            <Image
              source={scan.photo}
              contentFit="contain"
              className="h-56 w-full rounded-lg border border-edge bg-card"
            />
          </Pressable>
        </>
      ) : (
        <Text className="font-inter-medium text-base text-muted-foreground">
          This scan is no longer available. Go back and take a new photo.
        </Text>
      )}
      <ImageViewer uri={viewing} onClose={() => setViewing(undefined)} />
    </ScrollView>
  );
}
