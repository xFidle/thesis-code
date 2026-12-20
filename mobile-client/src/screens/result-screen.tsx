import { router } from 'expo-router';
import { useState } from 'react';
import { FlatList, Pressable, ScrollView, View, useWindowDimensions } from 'react-native';

import { fileUrl } from '@/api';
import type { Prediction, Quantiles } from '@/api/types';
import { BoxedImage } from '@/components/atoms/boxed-image';
import { SectionTitle } from '@/components/atoms/section-title';
import { Text } from '@/components/atoms/text';
import { ImageViewer } from '@/components/molecules/image-viewer';
import { SetCard } from '@/components/molecules/set-card';
import { SetRow } from '@/components/molecules/set-row';
import { useCutout, useSet } from '@/hooks/use-bricklink';
import { useConfirmSet, useScan } from '@/hooks/use-history';
import type { Scan } from '@/lib/history/scans';
import { formatPrice } from '@/utils/format-price';

type MatchRowProps = ReturnType<typeof useConfirmSet> & {
  scanId: string;
  detection: number;
  prediction: Prediction;
  quantiles: Quantiles;
  featured: boolean;
  onImagePress: (uri: string) => void;
};

function MatchRow({
  scanId,
  detection,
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
      router.push({
        pathname: '/set',
        params: { scan: scanId, detection, label: prediction.label },
      }),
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

function PageIndicator({ index, count }: { index: number; count: number }) {
  return (
    <View className="items-center gap-2">
      <Text className="font-inter-medium text-sm text-muted-foreground">
        Model {index + 1} of {count}
      </Text>
      <View className="flex-row gap-1.5">
        {Array.from({ length: count }, (_, i) => (
          <View
            key={i}
            className={`size-2 rounded-full ${i === index ? 'bg-primary' : 'bg-border'}`}
          />
        ))}
      </View>
    </View>
  );
}

function DetectionPage({ scan, index }: { scan: Scan; index: number }) {
  const confirmation = useConfirmSet(scan.id, index);
  const [viewing, setViewing] = useState<string>();
  const { box, predictions } = scan.detections[index];
  const [best, ...others] = predictions;
  const count = scan.detections.length;
  const boxed = { size: scan.size, boxes: [box] };

  const row = (prediction: Prediction, featured: boolean) => (
    <MatchRow
      key={prediction.label}
      scanId={scan.id}
      detection={index}
      prediction={prediction}
      quantiles={scan.quantiles}
      featured={featured}
      onImagePress={setViewing}
      {...confirmation}
    />
  );

  return (
    <ScrollView contentContainerClassName="gap-3 p-4 pb-safe-offset-4">
      {count > 1 && <PageIndicator index={index} count={count} />}
      {best && (
        <>
          <SectionTitle>Best match</SectionTitle>
          {row(best, true)}
        </>
      )}
      {others.length > 0 && <SectionTitle>Other matches</SectionTitle>}
      {others.map((prediction) => row(prediction, false))}
      <SectionTitle>Your photo</SectionTitle>
      <Pressable
        accessibilityRole="imagebutton"
        accessibilityLabel="Scanned photo, full screen"
        onPress={() => setViewing(scan.photo)}
        className="active:opacity-70"
      >
        <BoxedImage
          source={scan.photo}
          {...boxed}
          className="h-56 w-full overflow-hidden rounded-lg border border-edge bg-card"
        />
      </Pressable>
      <ImageViewer
        uri={viewing}
        boxed={viewing === scan.photo ? boxed : undefined}
        onClose={() => setViewing(undefined)}
      />
    </ScrollView>
  );
}

type ResultScreenProps = { id: string };

export function ResultScreen({ id }: ResultScreenProps) {
  const { data: scan } = useScan(id);
  const { width } = useWindowDimensions();

  if (!scan) {
    return (
      <View className="flex-1 bg-background p-4">
        <Text className="font-inter-medium text-base text-muted-foreground">
          This scan is no longer available. Go back and take a new photo.
        </Text>
      </View>
    );
  }

  return (
    <FlatList
      className="flex-1 bg-background"
      data={scan.detections}
      keyExtractor={(detection) => detection.image.id}
      renderItem={({ index }) => (
        <View style={{ width }}>
          <DetectionPage scan={scan} index={index} />
        </View>
      )}
      horizontal
      pagingEnabled
      showsHorizontalScrollIndicator={false}
    />
  );
}
