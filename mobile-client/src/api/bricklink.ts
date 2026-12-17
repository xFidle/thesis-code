import { httpClient } from './http-client';
import type { SetDetailedResponse, SetResponse } from './types';

export async function getSet(no: string) {
  const { data } = await httpClient.get<SetResponse>(`/bricklink/set/${encodeURIComponent(no)}`);
  return data;
}

export async function getSetDetailed(no: string) {
  const { data } = await httpClient.get<SetDetailedResponse>(
    `/bricklink/set/${encodeURIComponent(no)}/detailed`,
  );
  return data;
}

export async function getCutout(path: string) {
  const { data } = await httpClient.get<Blob>('/bricklink/image', {
    params: { path },
    responseType: 'blob',
  });
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(data);
  });
}

export function imageUrl(path: string) {
  return `https://img.bricklink.com/${path}`;
}
