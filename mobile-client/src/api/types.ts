export type Source = 'REAL' | 'RENDER' | 'UPLOADED';

export type ImageResponse = {
  id: string;
  installation_id: string | null;
  label: string | null;
  source: Source;
};

export type Prediction = {
  label: string;
  similarity: number;
};

export type Item = {
  no: string;
  name: string;
  type: string;
  category_id: number;
  alternate_no?: string | null;
  image_url?: string | null;
  thumbnail_url?: string | null;
  year_released?: number | null;
  description?: string | null;
  language_code?: string | null;
};

export type PriceGuide = {
  item: { no: string; type: string };
  new_or_used: string;
  currency_code: string;
  min_price: string;
  max_price: string;
  avg_price: string;
  qty_avg_price: string;
  unit_quantity: number;
  total_quantity: number;
};

export type ItemInfo = {
  set: Item;
  box: Item;
  price: PriceGuide;
};

export type SinglePredictionResponse = {
  prediction: Prediction;
  bricklink: ItemInfo | null;
};

export type PredictionResponse = {
  image: ImageResponse;
  predictions: SinglePredictionResponse[];
};
