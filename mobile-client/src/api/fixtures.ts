import type { ImageResponse, ItemInfo, SinglePredictionResponse } from './types';

function set(no: string, name: string, year: number, avgPrice: string): ItemInfo {
  const item = { no: `${no}-1`, name, category_id: 65, year_released: year };
  return {
    set: {
      ...item,
      type: 'SET',
      image_url: `https://img.bricklink.com/ItemImage/SN/0/${no}-1.png`,
    },
    box: {
      ...item,
      type: 'ORIGINAL_BOX',
      image_url: `https://img.bricklink.com/ItemImage/ON/0/${no}-1.png`,
    },
    price: {
      item: { no: `${no}-1`, type: 'SET' },
      new_or_used: 'U',
      currency_code: 'USD',
      min_price: avgPrice,
      max_price: avgPrice,
      avg_price: avgPrice,
      qty_avg_price: avgPrice,
      unit_quantity: 1,
      total_quantity: 1,
    },
  };
}

export const samplePhoto = 'https://img.bricklink.com/ItemImage/SN/0/7190-1.png';

export const predictions: SinglePredictionResponse[] = [
  {
    prediction: { label: '7190', similarity: 0.98 },
    bricklink: set('7190', 'Millennium Falcon', 2000, '182.40'),
  },
  {
    prediction: { label: '6206', similarity: 0.91 },
    bricklink: set('6206', 'TIE Interceptor', 2007, '54.10'),
  },
  {
    prediction: { label: '7256', similarity: 0.87 },
    bricklink: set('7256', 'Jedi Starfighter', 2005, '31.75'),
  },
  { prediction: { label: '7110', similarity: 0.62 }, bricklink: null },
];

export type HistoryEntry = {
  image: ImageResponse;
  match: SinglePredictionResponse;
  createdAt: string;
};

const image = (id: string, label: string): ImageResponse => ({
  id,
  installation_id: null,
  label,
  source: 'UPLOADED',
});

export const history: HistoryEntry[] = [
  {
    image: image('3f1c2a8e-0001-4c1a-9b1e-000000000001', '7110'),
    match: {
      prediction: { label: '7110', similarity: 0.94 },
      bricklink: set('7110', 'Landspeeder', 1999, '21.30'),
    },
    createdAt: '2026-05-15T10:30:00',
  },
  {
    image: image('3f1c2a8e-0002-4c1a-9b1e-000000000002', '7190'),
    match: predictions[0],
    createdAt: '2026-05-20T14:15:00',
  },
  {
    image: image('3f1c2a8e-0003-4c1a-9b1e-000000000003', '7256'),
    match: predictions[2],
    createdAt: '2026-05-25T16:45:00',
  },
  {
    image: image('3f1c2a8e-0004-4c1a-9b1e-000000000004', '6206'),
    match: predictions[1],
    createdAt: '2026-06-01T11:20:00',
  },
];
