import { isAxiosError } from 'axios';
import { openBrowserAsync } from 'expo-web-browser';
import { type PropsWithChildren, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, View, useWindowDimensions } from 'react-native';

import { imageUrl } from '@/api';
import type { MinifigResponse, PriceResponse } from '@/api/types';
import { BricklinkLink } from '@/components/atoms/bricklink-link';
import { Button } from '@/components/atoms/button';
import { ConfirmButton } from '@/components/atoms/confirm-button';
import { Image } from '@/components/atoms/image';
import { SimilarityBadge } from '@/components/atoms/similarity-badge';
import { Text } from '@/components/atoms/text';
import { ImageViewer } from '@/components/molecules/image-viewer';
import { useCutout, useSetDetails } from '@/hooks/use-bricklink';
import { useConfirmSet, useScan } from '@/hooks/use-prediction';
import { formatPrice } from '@/utils/format-price';

function Tile({ title, children }: PropsWithChildren<{ title: string }>) {
  return (
    <View className="flex-1 gap-1 rounded-2xl bg-card p-4 shadow-md">
      <Text className="font-inter-medium text-sm text-muted-foreground">{title}</Text>
      {children}
    </View>
  );
}

type PriceTileProps = { title: string; price: PriceResponse | null; unit: string; empty: string };

function PriceTile({ title, price, unit, empty }: PriceTileProps) {
  return (
    <Tile title={title}>
      {price ? (
        <>
          <Text className="font-inter-semibold text-2xl text-foreground">
            {formatPrice(price.avg, price.currency_code)}
          </Text>
          <Text className="font-inter text-sm text-muted-foreground">
            {formatPrice(price.min, price.currency_code)} –{' '}
            {formatPrice(price.max, price.currency_code)}
          </Text>
          <Text className="font-inter text-sm text-muted-foreground">
            {price.quantity} {unit}
          </Text>
        </>
      ) : (
        <Text className="font-inter text-base text-muted-foreground">{empty}</Text>
      )}
    </Tile>
  );
}

function Minifig({ minifig }: { minifig: MinifigResponse }) {
  return (
    <Pressable
      accessibilityRole="link"
      onPress={() => openBrowserAsync(minifig.url)}
      className="w-1/3 p-1 active:opacity-70"
    >
      <View className="gap-1 rounded-2xl bg-card p-2 shadow-sm">
        <Image
          source={imageUrl(minifig.minifig_image_path)}
          contentFit="contain"
          className="aspect-square w-full rounded-xl bg-white"
        />
        <Text numberOfLines={2} className="font-inter text-xs text-foreground">
          {minifig.name}
        </Text>
        {minifig.quantity > 1 && (
          <Text className="font-inter-semibold text-xs text-primary">×{minifig.quantity}</Text>
        )}
      </View>
    </Pressable>
  );
}

type SetDetailsScreenProps = { scanId: string; label: string };

export function SetDetailsScreen({ scanId, label }: SetDetailsScreenProps) {
  const { width } = useWindowDimensions();
  const { data: scan } = useScan(scanId);
  const prediction = scan?.prediction.predictions.find(
    (p) => p.prediction.label === label,
  )?.prediction;
  const details = useSetDetails(prediction?.set_no);
  const { data: box } = useCutout(details.data?.box_image_path);
  const { confirmed, locked, confirm } = useConfirmSet(scanId);
  const [page, setPage] = useState(0);
  const [viewing, setViewing] = useState<string>();

  if (!prediction) return <Message text="This scan is no longer available." />;
  if (details.isPending)
    return <ActivityIndicator className="flex-1 bg-background" colorClassName="accent-primary" />;
  if (details.isError) {
    const status = isAxiosError(details.error) ? details.error.response?.status : undefined;
    return status === 404 || status === 503 ? (
      <Message text="Details unavailable for this set." />
    ) : (
      <Message text="Couldn't load set details.">
        <Button variant="outline" onPress={() => details.refetch()}>
          <Text>Retry</Text>
        </Button>
      </Message>
    );
  }

  const set = details.data;
  const images = [box, imageUrl(set.set_image_path)].filter((uri) => uri !== undefined);

  return (
    <ScrollView className="flex-1 bg-background" contentContainerClassName="gap-4 pb-safe-offset-4">
      <View className="bg-white">
        <ScrollView
          horizontal
          pagingEnabled
          showsHorizontalScrollIndicator={false}
          onMomentumScrollEnd={(e) => setPage(Math.round(e.nativeEvent.contentOffset.x / width))}
        >
          {images.map((uri) => (
            <Pressable
              key={uri}
              accessibilityRole="imagebutton"
              onPress={() => setViewing(uri)}
              style={{ width }}
            >
              <Image
                source={uri}
                contentFit="contain"
                className="m-4 h-64 opacity-100"
                style={{ mixBlendMode: 'multiply' }}
              />
            </Pressable>
          ))}
        </ScrollView>
        <View className="flex-row justify-center gap-2 pb-3">
          {images.map((uri, i) => (
            <View
              key={uri}
              className={`size-2 rounded-full ${i === page ? 'bg-primary' : 'bg-border'}`}
            />
          ))}
        </View>
      </View>

      <View className="gap-4 px-4">
        <View className="flex-row items-start gap-3">
          <View className="flex-1 gap-1">
            <Text className="font-inter-semibold text-2xl text-foreground">{set.name}</Text>
            <Text className="font-inter text-base text-muted-foreground">
              {set.no} · {set.year_released}
            </Text>
            <SimilarityBadge similarity={prediction.similarity} />
          </View>
          <ConfirmButton
            confirmed={confirmed === label}
            disabled={locked}
            onPress={() => confirm(label, `${set.name} (${set.no})`)}
          />
        </View>

        <View className="flex-row gap-3">
          <PriceTile
            title="Sold, last 6 months"
            price={set.price.sold}
            unit="sold"
            empty="No recent sales"
          />
          <PriceTile
            title="For sale now"
            price={set.price.stock}
            unit="listed"
            empty="None for sale"
          />
        </View>

        <View className="flex-row gap-3">
          <Tile title="Parts">
            <Text className="font-inter-semibold text-2xl text-foreground">{set.parts}</Text>
          </Tile>
          <Tile title="Minifigures">
            <Text className="font-inter-semibold text-2xl text-foreground">
              {set.minifigs.reduce((sum, m) => sum + m.quantity, 0)}
            </Text>
          </Tile>
        </View>

        {set.minifigs.length > 0 ? (
          <View className="-m-1 flex-row flex-wrap">
            {set.minifigs.map((minifig) => (
              <Minifig key={minifig.no} minifig={minifig} />
            ))}
          </View>
        ) : (
          <Text className="font-inter text-base text-muted-foreground">No minifigures</Text>
        )}

        <View className="items-center pt-2">
          <BricklinkLink url={set.url} />
        </View>
      </View>
      <ImageViewer uri={viewing} onClose={() => setViewing(undefined)} />
    </ScrollView>
  );
}

function Message({ text, children }: PropsWithChildren<{ text: string }>) {
  return (
    <View className="flex-1 items-center justify-center gap-4 bg-background p-6">
      <Text className="text-center font-inter-medium text-base text-muted-foreground">{text}</Text>
      {children}
    </View>
  );
}
