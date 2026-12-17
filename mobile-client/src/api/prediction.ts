import { API_URL } from '@/settings';

import { httpClient } from './http-client';
import type { ImageResponse, LabelRequest, PredictionResponse } from './types';

export async function predict(uri: string) {
  const body = new FormData();
  body.append('photo', { uri, name: uri.split('/').pop(), type: 'image/jpeg' });
  const { data } = await httpClient.post<PredictionResponse>('/prediction/', body);
  return data;
}

export async function addLabel(body: LabelRequest) {
  const { data } = await httpClient.patch<ImageResponse>('/prediction/label', body);
  return data;
}

export function fileUrl(uri: string) {
  return uri.startsWith('/') ? `${API_URL}${uri}` : uri;
}
