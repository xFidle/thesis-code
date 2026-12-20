import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert } from 'react-native';

import { addLabel } from '@/api';
import {
  type Scan,
  deleteScan,
  deleteScans,
  loadScan,
  loadScans,
  updateScan,
} from '@/lib/history/scans';

const PAGE = 5;
export const scanKey = (id: string) => ['scan', id];
export const scansKey = ['scans'];

export function useScan(id: string) {
  return useQuery({ queryKey: scanKey(id), queryFn: () => loadScan(id) });
}

export function useHistory() {
  return useInfiniteQuery({
    queryKey: scansKey,
    queryFn: ({ pageParam }) => loadScans().slice(pageParam, pageParam + PAGE),
    initialPageParam: 0,
    getNextPageParam: (page, pages) => (page.length === PAGE ? pages.length * PAGE : undefined),
  });
}

export function useDeleteScans() {
  const queryClient = useQueryClient();
  const confirmDelete = (title: string, message: string, remove: () => void) =>
    Alert.alert(title, message, [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Delete',
        onPress: () => {
          remove();
          queryClient.removeQueries({ queryKey: ['scan'] });
          queryClient.invalidateQueries({ queryKey: scansKey });
        },
      },
    ]);

  return {
    deleteOne: (scan: Scan) =>
      confirmDelete('Delete scan?', 'This removes it from your history.', () => deleteScan(scan)),
    deleteAll: () => confirmDelete('Delete all scans?', "This can't be undone.", deleteScans),
  };
}

export function useConfirmSet(id: string, index: number) {
  const queryClient = useQueryClient();
  const { data: scan } = useScan(id);
  const image = scan?.detections[index]?.image;
  const { mutate, isPending } = useMutation({
    mutationFn: addLabel,
    onSuccess: (image) => {
      const updated = queryClient.setQueryData<Scan | null>(
        scanKey(id),
        (scan) =>
          scan && {
            ...scan,
            detections: scan.detections.map((detection, i) =>
              i === index ? { ...detection, image } : detection,
            ),
          },
      );
      if (updated) updateScan(updated);
      queryClient.invalidateQueries({ queryKey: scansKey });
    },
  });
  const confirmed = image?.label ?? undefined;

  return {
    confirmed,
    locked: confirmed !== undefined || isPending,
    confirm: (label: string, title: string) =>
      Alert.alert('Confirm set', `Confirm ${title} as your set?`, [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Confirm', onPress: () => image && mutate({ id: image.id, label }) },
      ]),
  };
}
