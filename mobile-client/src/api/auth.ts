import { type AxiosError, type InternalAxiosRequestConfig, create, isAxiosError } from 'axios';
import * as SecureStore from 'expo-secure-store';

import { API_URL } from '@/settings';

import type { TokenResponse } from './types';

const httpClient = create({ baseURL: API_URL });

async function save({ data }: { data: TokenResponse }) {
  await Promise.all([
    SecureStore.setItemAsync('access_token', data.access_token),
    SecureStore.setItemAsync('refresh_token', data.refresh_token),
  ]);
}

async function refresh() {
  const refresh_token = await SecureStore.getItemAsync('refresh_token');
  if (!refresh_token) return false;
  try {
    await save(await httpClient.post('/auth/refresh', { refresh_token }));
    return true;
  } catch (error) {
    if (isAxiosError(error) && error.response?.status === 401) return false;
    throw error;
  }
}

async function startSession() {
  if (!(await refresh())) await save(await httpClient.get('/auth/anonymous'));
}

export async function authorize(config: InternalAxiosRequestConfig) {
  config.headers.Authorization = `Bearer ${await SecureStore.getItemAsync('access_token')}`;
  return config;
}

// On a 401, renew the session and retry once through `httpClient`, which has no interceptors.
export async function retryUnauthorized(error: AxiosError) {
  if (error.response?.status !== 401 || !error.config) throw error;
  await startSession();
  return httpClient(await authorize(error.config));
}
