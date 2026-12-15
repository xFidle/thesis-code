import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert } from 'react-native';

import { addLabel, predict } from '@/api';
import type { PredictionResponse } from '@/api/types';

type Scan = { photo: string; prediction: PredictionResponse };
const scanKey = (id: string) => ['scan', id];

export function usePredict() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (photo: string): Promise<Scan> => ({
      photo,
      prediction: await predict(photo),
    }),
    onSuccess: (scan) => queryClient.setQueryData(scanKey(scan.prediction.image.id), scan),
  });
}

export function useScan(id: string) {
  return useQuery<Scan>({ queryKey: scanKey(id), queryFn: skipToken });
}

export function useConfirmSet(id: string) {
  const queryClient = useQueryClient();
  const { data: scan } = useScan(id);
  const { mutate, isPending } = useMutation({
    mutationFn: (label: string) => addLabel({ id, label }),
    onSuccess: (image) =>
      queryClient.setQueryData<Scan>(
        scanKey(id),
        (scan) => scan && { ...scan, prediction: { ...scan.prediction, image } },
      ),
  });
  const confirmed = scan?.prediction.image.label ?? undefined;

  return {
    confirmed,
    locked: confirmed !== undefined || isPending,
    confirm: (label: string, title: string) =>
      Alert.alert('Confirm set', `Confirm ${title} as your set?`, [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Confirm', onPress: () => mutate(label) },
      ]),
  };
}
