import { FlatList, View } from 'react-native';

import { history } from '@/api/fixtures';
import { Icon } from '@/components/atoms/icon';
import { Text } from '@/components/atoms/text';
import { SetCard } from '@/components/molecules/set-card';
import { formatDate } from '@/utils/format-date';

type HistoryEntryProps = { entry: (typeof history)[number] };

function HistoryEntry({ entry }: HistoryEntryProps) {
  return (
    <SetCard match={entry.match}>
      <View className="flex-row items-center gap-2">
        <Icon
          ios="calendar"
          android="calendar_today"
          size={16}
          tintColorClassName="accent-muted-foreground"
        />
        <Text className="font-inter text-sm text-muted-foreground">
          {formatDate(entry.createdAt)}
        </Text>
      </View>
    </SetCard>
  );
}

export function HistoryScreen() {
  return (
    <FlatList
      data={history}
      keyExtractor={(entry) => entry.image.id}
      className="flex-1 bg-background pt-safe"
      contentContainerClassName="gap-3 p-4"
      ListHeaderComponent={
        <Text className="font-inter text-sm text-muted-foreground">
          Previously identified {history.length} sets
        </Text>
      }
      renderItem={({ item }) => <HistoryEntry entry={item} />}
    />
  );
}
