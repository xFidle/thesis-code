import { similarityTone } from './similarity-bar';
import { Text } from './text';

type MatchPercentProps = { similarity: number; size?: 'sm' | 'xs' };

export function MatchPercent({ similarity, size = 'sm' }: MatchPercentProps) {
  const percent = Math.round(similarity * 100);
  return (
    <Text
      className={`font-inter-semibold ${size === 'sm' ? 'text-sm' : 'text-xs'} ${similarityTone(percent).text}`}
    >
      {percent}% match
    </Text>
  );
}
