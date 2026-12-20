import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { predict } from '@/api';
import { saveScan } from '@/lib/history/scans';
import { crop, detect, normalize } from '@/lib/yolo/detector';
import { type Box, type Size, area } from '@/lib/yolo/geometry';

import { scanKey, scansKey } from './use-history';

export type Draft = { photo: string; size: Size; boxes: Box[] };

const draftKey = (photo: string) => ['draft', photo];

async function detectPhoto(uri: string): Promise<Draft> {
  const { uri: photo, width, height } = await normalize(uri);
  const size = { width, height };
  return { photo, size, boxes: await detect(photo, size) };
}

async function predictDraft({ photo, size, boxes }: Draft) {
  const ordered = [...boxes].sort((a, b) => area(b) - area(a));
  const crops = await Promise.all(ordered.map((box) => crop(photo, box)));
  const { quantiles, results } = await predict(crops);
  return saveScan({
    id: results[0].image.id,
    photo,
    size,
    quantiles,
    detections: results.map((result, i) => ({ ...result, box: ordered[i] })),
    createdAt: Date.now(),
  });
}

export function useDetect() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: detectPhoto,
    onSuccess: (draft) => queryClient.setQueryData(draftKey(draft.photo), draft),
  });
}

export function useDraft(photo: string) {
  return useQuery<Draft>({ queryKey: draftKey(photo), queryFn: skipToken });
}

export function usePredict() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: predictDraft,
    onSuccess: (scan) => {
      queryClient.setQueryData(scanKey(scan.id), scan);
      queryClient.invalidateQueries({ queryKey: scansKey });
    },
  });
}
