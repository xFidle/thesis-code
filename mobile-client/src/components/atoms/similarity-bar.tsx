import { View } from 'react-native';

export function similarityTone(percent: number) {
  if (percent >= 90) return { track: 'bg-success-muted', text: 'text-success', fill: 'bg-success' };
  if (percent >= 75) return { track: 'bg-warning-muted', text: 'text-warning', fill: 'bg-warning' };
  return { track: 'bg-destructive-muted', text: 'text-destructive', fill: 'bg-destructive' };
}

export function SimilarityBar({ similarity }: { similarity: number }) {
  const percent = Math.round(similarity * 100);
  const tone = similarityTone(percent);
  return (
    <View className={`h-1 w-full ${tone.track}`}>
      <View className={`h-full rounded-r-sm ${tone.fill}`} style={{ width: `${percent}%` }} />
    </View>
  );
}
