import { Pressable, ScrollView } from 'react-native';

import type { SinglePredictionResponse } from '@/api/types';
import { Image } from '@/components/atoms/image';
import { Text } from '@/components/atoms/text';
import { SetCard } from '@/components/molecules/set-card';
import { useAddLabel, useScan } from '@/hooks/use-prediction';

type MatchRowProps = {
  match: SinglePredictionResponse;
  confirmed: boolean;
  disabled: boolean;
  onConfirm: () => void;
};

function MatchRow({ match, confirmed, disabled, onConfirm }: MatchRowProps) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected: confirmed }}
      disabled={disabled}
      onPress={onConfirm}
      className="active:opacity-70"
    >
      <SetCard match={match} selected={confirmed}>
        {match.bricklink && (
          <Text className="font-inter text-sm text-muted-foreground">
            Avg. price {match.bricklink.price.avg_price} {match.bricklink.price.currency_code}
          </Text>
        )}
        {confirmed && (
          <Text className="font-inter-medium text-sm text-primary">This is my set</Text>
        )}
      </SetCard>
    </Pressable>
  );
}

type ResultScreenProps = { id: string };

export function ResultScreen({ id }: ResultScreenProps) {
  const { data: scan } = useScan(id);
  const addLabel = useAddLabel();
  const confirmed = addLabel.isError ? undefined : addLabel.variables?.label;

  return (
    <ScrollView className="flex-1 bg-background" contentContainerClassName="gap-3 p-4">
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
          ? 'Tap the set you scanned'
          : 'This scan is no longer available. Go back and take a new photo.'}
      </Text>
      {scan?.prediction.predictions.map((match) => (
        <MatchRow
          key={match.prediction.label}
          match={match}
          confirmed={confirmed === match.prediction.label}
          disabled={confirmed !== undefined}
          onConfirm={() => addLabel.mutate({ id, label: match.prediction.label })}
        />
      ))}
    </ScrollView>
  );
}
