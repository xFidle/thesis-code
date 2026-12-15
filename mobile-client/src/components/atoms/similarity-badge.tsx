import { View } from 'react-native';

import { Text } from './text';

function badgeTone(percent: number) {
  if (percent >= 90) return { badge: 'bg-success-muted', text: 'text-success' };
  if (percent >= 75) return { badge: 'bg-warning-muted', text: 'text-warning' };
  return { badge: 'bg-destructive-muted', text: 'text-destructive' };
}

export function SimilarityBadge({ similarity }: { similarity: number }) {
  const percent = Math.round(similarity * 100);
  const tone = badgeTone(percent);
  return (
    <View className={`self-start rounded-full px-3 py-1 ${tone.badge}`}>
      <Text className={`font-inter-semibold text-sm ${tone.text}`}>{percent}%</Text>
    </View>
  );
}
