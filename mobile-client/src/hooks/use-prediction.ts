import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert } from 'react-native';

import { addLabel, predict } from '@/api';
import type { Quantiles, SinglePredictionResponse } from '@/api/types';
import { crop, detect, normalize } from '@/lib/yolo/detector';
import { type Box, type Size, area } from '@/lib/yolo/geometry';

export type Draft = { photo: string; size: Size; boxes: Box[] };
export type Detection = SinglePredictionResponse & { box: Box };
export type Scan = {
  id: string;
  photo: string;
  size: Size;
  quantiles: Quantiles;
  detections: Detection[];
};

const draftKey = (photo: string) => ['draft', photo];
const scanKey = (id: string) => ['scan', id];

async function detectPhoto(uri: string): Promise<Draft> {
  const { uri: photo, width, height } = await normalize(uri);
  const size = { width, height };
  return { photo, size, boxes: await detect(photo, size) };
}

async function predictDraft({ photo, size, boxes }: Draft): Promise<Scan> {
  const ordered = [...boxes].sort((a, b) => area(b) - area(a));
  const crops = await Promise.all(ordered.map((box) => crop(photo, box)));
  const { quantiles, results } = await predict(crops);
  return {
    id: results[0].image.id,
    photo,
    size,
    quantiles,
    detections: results.map((result, i) => ({ ...result, box: ordered[i] })),
  };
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
    onSuccess: (scan) => queryClient.setQueryData(scanKey(scan.id), scan),
  });
}

export function useScan(id: string) {
  return useQuery<Scan>({ queryKey: scanKey(id), queryFn: skipToken });
}

export function useConfirmSet(id: string, index: number) {
  const queryClient = useQueryClient();
  const { data: scan } = useScan(id);
  const image = scan?.detections[index]?.image;
  const { mutate, isPending } = useMutation({
    mutationFn: addLabel,
    onSuccess: (image) =>
      queryClient.setQueryData<Scan>(
        scanKey(id),
        (scan) =>
          scan && {
            ...scan,
            detections: scan.detections.map((detection, i) =>
              i === index ? { ...detection, image } : detection,
            ),
          },
      ),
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
