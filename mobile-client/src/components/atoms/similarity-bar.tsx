import { View } from 'react-native';

type Cutoffs = { q10: number; q25: number };

export function similarityTone(similarity: number, { q10, q25 }: Cutoffs) {
  if (similarity >= q25)
    return { track: 'bg-success-muted', text: 'text-success', fill: 'bg-success' };
  if (similarity >= q10)
    return { track: 'bg-warning-muted', text: 'text-warning', fill: 'bg-warning' };
  return { track: 'bg-destructive-muted', text: 'text-destructive', fill: 'bg-destructive' };
}

type SimilarityBarProps = { similarity: number; quantiles: Cutoffs };

export function SimilarityBar({ similarity, quantiles }: SimilarityBarProps) {
  const tone = similarityTone(similarity, quantiles);
  return (
    <View className={`h-1 w-full ${tone.track}`}>
      <View
        className={`h-full rounded-r-sm ${tone.fill}`}
        style={{ width: `${Math.round(similarity * 100)}%` }}
      />
    </View>
  );
}
