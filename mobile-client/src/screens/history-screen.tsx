import { router } from 'expo-router';
import { FlatList, View } from 'react-native';

import { Button } from '@/components/atoms/button';
import { Icon } from '@/components/atoms/icon';
import { Text } from '@/components/atoms/text';
import { HistoryRow } from '@/components/molecules/history-row';
import { useSet } from '@/hooks/use-bricklink';
import { useDeleteScans, useHistory } from '@/hooks/use-history';
import type { Scan } from '@/lib/history/scans';

function ScanRow({ scan, onDelete }: { scan: Scan; onDelete: () => void }) {
  const setNo = scan.detections[0].predictions[0]?.set_no;
  const { data: set } = useSet(setNo);

  return (
    <HistoryRow
      photo={scan.photo}
      title={set?.name ?? `Set ${setNo}`}
      date={new Date(scan.createdAt).toLocaleString()}
      confirmed={scan.detections.filter((detection) => detection.image.label).length}
      total={scan.detections.length}
      onPress={() => router.push({ pathname: '/result', params: { id: scan.id } })}
      onDelete={onDelete}
    />
  );
}

export function HistoryScreen() {
  const { data, fetchNextPage, hasNextPage } = useHistory();
  const { deleteOne, deleteAll } = useDeleteScans();
  const scans = data?.pages.flat() ?? [];

  return (
    <View className="flex-1 bg-background">
      <FlatList
        data={scans}
        keyExtractor={(scan) => scan.id}
        renderItem={({ item }) => <ScanRow scan={item} onDelete={() => deleteOne(item)} />}
        onEndReached={() => hasNextPage && fetchNextPage()}
        contentContainerClassName="gap-3 p-4"
        ListEmptyComponent={
          <Text className="font-inter-medium text-base text-muted-foreground">No scans yet</Text>
        }
      />
      {scans.length > 0 && (
        <View className="px-4 pb-4">
          <Button variant="outline" onPress={deleteAll}>
            <Icon ios="trash" android="delete" size={22} />
            <Text>Delete all</Text>
          </Button>
        </View>
      )}
    </View>
  );
}
