import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert } from 'react-native';

import { addLabel, predict } from '@/api';
import type { Quantiles, SinglePredictionResponse } from '@/api/types';
import { crop, detect, normalize } from '@/lib/yolo/detector';
import type { Box, Size } from '@/lib/yolo/geometry';

export type Detection = SinglePredictionResponse & { box: Box };
export type Scan = {
  id: string;
  photo: string;
  size: Size;
  quantiles: Quantiles;
  detections: Detection[];
};

const scanKey = (id: string) => ['scan', id];

async function scanPhoto(uri: string): Promise<Scan | null> {
  const { uri: photo, width, height } = await normalize(uri);
  const size = { width, height };
  const boxes = await detect(photo, size);
  if (boxes.length === 0) return null;

  const crops = await Promise.all(boxes.map((box) => crop(photo, box)));
  const { quantiles, results } = await predict(crops);
  return {
    id: results[0].image.id,
    photo,
    size,
    quantiles,
    detections: results.map((result, i) => ({ ...result, box: boxes[i] })),
  };
}

export function usePredict() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: scanPhoto,
    onSuccess: (scan) => scan && queryClient.setQueryData(scanKey(scan.id), scan),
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
