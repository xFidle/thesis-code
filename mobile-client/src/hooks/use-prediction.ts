import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { addLabel, predict } from '@/api';
import type { PredictionResponse } from '@/api/types';

export function usePredict() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (photoUri: string) => predict(photoUri),
    onSuccess: (data) => queryClient.setQueryData(['prediction', data.image.id], data),
  });
}

export function usePrediction(id: string) {
  return useQuery<PredictionResponse>({
    queryKey: ['prediction', id],
    queryFn: skipToken,
  });
}

export function useAddLabel() {
  return useMutation({
    mutationFn: ({ id, label }: { id: string; label: string }) => addLabel(id, label),
  });
}
