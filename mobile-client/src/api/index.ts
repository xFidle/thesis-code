import { predictions } from './fixtures';
import type { ImageResponse, PredictionResponse } from './types';

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export async function predict(photoUri: string, k = 5): Promise<PredictionResponse> {
  await delay(800);
  return {
    image: {
      id: `00000000-0000-4000-8000-${String(Date.now()).slice(-12)}`,
      installation_id: null,
      label: null,
      source: 'UPLOADED',
    },
    predictions: predictions.slice(0, k),
  };
}

export async function addLabel(id: string, label: string): Promise<ImageResponse> {
  await delay(800);
  return { id, installation_id: null, label, source: 'UPLOADED' };
}
