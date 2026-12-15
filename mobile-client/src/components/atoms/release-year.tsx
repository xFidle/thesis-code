import { View } from 'react-native';

import { Icon } from './icon';
import { Text } from './text';

const SIZES = {
  sm: { text: 'text-sm', icon: 14 },
  xs: { text: 'text-xs', icon: 12 },
};

type ReleaseYearProps = { year: number; size?: keyof typeof SIZES };

export function ReleaseYear({ year, size = 'sm' }: ReleaseYearProps) {
  const { text, icon } = SIZES[size];
  return (
    <View accessibilityLabel={`Released ${year}`} className="flex-row items-center gap-1">
      <Icon
        ios="clock"
        android="schedule"
        size={icon}
        tintColorClassName="accent-muted-foreground"
      />
      <Text className={`font-inter text-muted-foreground ${text}`}>{year}</Text>
    </View>
  );
}
