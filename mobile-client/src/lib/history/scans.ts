import { File, Paths } from 'expo-file-system';
import { createMMKV } from 'react-native-mmkv';

import type { Quantiles, SinglePredictionResponse } from '@/api/types';
import type { Box, Size } from '@/lib/yolo/geometry';

export type Detection = SinglePredictionResponse & { box: Box };
export type Scan = {
  id: string;
  photo: string;
  size: Size;
  quantiles: Quantiles;
  detections: Detection[];
  createdAt: number;
};

const PREFIX = 'scan:';
const storage = createMMKV();

function read(key: string): Scan | undefined {
  const json = storage.getString(key);
  return json === undefined ? undefined : JSON.parse(json);
}

export const loadScan = (id: string) => read(PREFIX + id) ?? null;
export const updateScan = (scan: Scan) => storage.set(PREFIX + scan.id, JSON.stringify(scan));

export function saveScan(scan: Scan) {
  const photo = new File(scan.photo);
  photo.moveSync(Paths.document);
  const saved = { ...scan, photo: photo.uri };
  updateScan(saved);
  return saved;
}

export const loadScans = () =>
  storage
    .getAllKeys()
    .filter((key) => key.startsWith(PREFIX))
    .map(read)
    .filter((scan) => scan !== undefined)
    .sort((a, b) => b.createdAt - a.createdAt);

export function deleteScan(scan: Scan) {
  const photo = new File(scan.photo);
  if (photo.exists) photo.delete();
  storage.remove(PREFIX + scan.id);
}

export const deleteScans = () => loadScans().forEach(deleteScan);
