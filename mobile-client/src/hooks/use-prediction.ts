import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { addLabel, predict } from '@/api';
import type { LabelRequest, PredictionResponse } from '@/api/types';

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

export function useAddLabel() {
  return useMutation({
    mutationFn: (body: LabelRequest) => addLabel(body),
  });
}
