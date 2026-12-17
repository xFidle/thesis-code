import { similarityTone } from './similarity-bar';
import { Text } from './text';

type MatchPercentProps = {
  similarity: number;
  quantiles: { q10: number; q25: number };
  size?: 'sm' | 'xs';
};

export function MatchPercent({ similarity, quantiles, size = 'sm' }: MatchPercentProps) {
  return (
    <Text
      className={`font-inter-semibold ${size === 'sm' ? 'text-sm' : 'text-xs'} ${similarityTone(similarity, quantiles).text}`}
    >
      {Math.round(similarity * 100)}% match
    </Text>
  );
}
