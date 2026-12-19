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
import { MatchPercent } from '@/components/atoms/match-percent';
import { ReleaseYear } from '@/components/atoms/release-year';
import { SectionTitle } from '@/components/atoms/section-title';
import { SetNumber } from '@/components/atoms/set-number';
import { SimilarityBar } from '@/components/atoms/similarity-bar';
import { Text } from '@/components/atoms/text';
import { ImageViewer } from '@/components/molecules/image-viewer';
import { useCutout, useSetDetails } from '@/hooks/use-bricklink';
import { useConfirmSet, useScan } from '@/hooks/use-prediction';
import { formatPrice } from '@/utils/format-price';

function Tile({ title, children }: PropsWithChildren<{ title: string }>) {
  return (
    <View className="flex-1 gap-1 rounded-lg border border-edge bg-card p-4 shadow-sm">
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
      <View className="gap-1 rounded-lg border border-edge bg-card p-2 shadow-sm">
        <Image
          source={imageUrl(minifig.minifig_image_path)}
          contentFit="contain"
          className="aspect-square w-full rounded-lg bg-white"
        />
        <Text numberOfLines={2} className="font-inter text-xs text-foreground">
          {minifig.name}
        </Text>
        {minifig.quantity > 1 && (
          <Text className="absolute top-3 right-3 font-inter-semibold text-xs text-primary">
            ×{minifig.quantity}
          </Text>
        )}
      </View>
    </Pressable>
  );
}

type SetDetailsScreenProps = { scanId: string; detection: number; label: string };

export function SetDetailsScreen({ scanId, detection, label }: SetDetailsScreenProps) {
  const { width } = useWindowDimensions();
  const { data: scan } = useScan(scanId);
  const prediction = scan?.detections[detection]?.predictions.find((p) => p.label === label);
  const quantiles = scan?.quantiles;
  const details = useSetDetails(prediction?.set_no);
  const { data: box } = useCutout(details.data?.box_image_path);
  const { confirmed, locked, confirm } = useConfirmSet(scanId, detection);
  const [page, setPage] = useState(0);
  const [galleryWidth, setGalleryWidth] = useState(width - 34);
  const [viewing, setViewing] = useState<string>();

  if (!prediction || !quantiles) return <Message text="This scan is no longer available." />;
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
  const isConfirmed = confirmed === label;

  return (
    <ScrollView
      className="flex-1 bg-background"
      contentContainerClassName="gap-3 p-4 pb-safe-offset-4"
    >
      <View
        className={`overflow-hidden rounded-lg border-edge bg-card shadow-sm ${isConfirmed ? 'border-2' : 'border'}`}
      >
        {isConfirmed && <View pointerEvents="none" className="absolute inset-0 bg-primary/5" />}
        <View
          className="bg-muted dark:bg-white"
          onLayout={(e) => setGalleryWidth(e.nativeEvent.layout.width)}
        >
          <ScrollView
            horizontal
            pagingEnabled
            showsHorizontalScrollIndicator={false}
            onMomentumScrollEnd={(e) =>
              setPage(Math.round(e.nativeEvent.contentOffset.x / galleryWidth))
            }
          >
            {images.map((uri) => (
              <Pressable
                key={uri}
                accessibilityRole="imagebutton"
                onPress={() => setViewing(uri)}
                style={{ width: galleryWidth }}
                className="px-6 pt-14 pb-4"
              >
                <Image
                  source={uri}
                  contentFit="contain"
                  className="h-60 opacity-100"
                  style={{ mixBlendMode: 'multiply' }}
                />
              </Pressable>
            ))}
          </ScrollView>
          <View className="flex-row justify-center gap-2 pb-3">
            {images.map((uri, i) => (
              <View
                key={uri}
                className={`size-2 rounded-full ${i === page ? 'bg-primary' : 'bg-foreground/15'}`}
              />
            ))}
          </View>
        </View>
        <SimilarityBar similarity={prediction.similarity} quantiles={quantiles} />
        {isConfirmed && (
          <View
            pointerEvents="none"
            className="absolute top-3 left-3 rounded-lg bg-primary px-3 py-1"
          >
            <Text className="font-inter-semibold text-sm text-primary-foreground">Your set</Text>
          </View>
        )}
        <View className="absolute top-3 right-3">
          <ConfirmButton
            confirmed={isConfirmed}
            disabled={locked}
            onPress={() => confirm(label, `${set.name} (${set.no})`)}
          />
        </View>
        <View className="gap-2 p-4">
          <View className="flex-row items-center gap-2">
            <View className="-ml-2">
              <SetNumber no={set.no} />
            </View>
            <ReleaseYear year={set.year_released} />
            <View className="ml-auto">
              <MatchPercent similarity={prediction.similarity} quantiles={quantiles} />
            </View>
          </View>
          <Text className="font-inter-semibold text-2xl text-foreground">{set.name}</Text>
        </View>
      </View>

      <SectionTitle>Details</SectionTitle>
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
        <Text className="font-inter text-sm text-muted-foreground">No minifigures</Text>
      )}

      <View className="items-center pt-2">
        <BricklinkLink url={set.url} />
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
