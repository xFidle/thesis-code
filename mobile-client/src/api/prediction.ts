import { create } from 'axios';

import { API_URL } from '@/settings';

import { authorize, retryUnauthorized } from './auth';
import type { ImageResponse, LabelRequest, PredictionResponse } from './types';

const httpClient = create({ baseURL: API_URL });
httpClient.interceptors.request.use(authorize);
httpClient.interceptors.response.use(null, retryUnauthorized);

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
