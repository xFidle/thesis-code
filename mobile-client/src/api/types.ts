export type TokenResponse = {
  installation_id: string;
  access_token: string;
  refresh_token: string;
};

export type RefreshRequest = {
  refresh_token: string;
};

export type Source = 'REAL' | 'RENDER' | 'UPLOADED';

export type ImageResponse = {
  id: string;
  installation_id: string | null;
  label: string | null;
  source: Source;
};

export type Prediction = {
  set_no: string;
  label: string;
  similarity: number;
};

export type SinglePredictionResponse = {
  prediction: Prediction;
};

export type PriceResponse = {
  currency_code: string;
  avg: string;
  min: string;
  max: string;
  quantity: number;
};

export type MinifigResponse = {
  no: string;
  name: string;
  quantity: number;
  url: string;
  minifig_image_path: string;
};

export type SetResponse = {
  no: string;
  name: string;
  url: string;
  box_image_path: string;
  year_released: number;
  price: PriceResponse | null;
};

export type SetDetailedResponse = Omit<SetResponse, 'price'> & {
  parts: number;
  set_image_path: string;
  price: { stock: PriceResponse | null; sold: PriceResponse | null };
  minifigs: MinifigResponse[];
};

export type PredictionResponse = {
  image: ImageResponse;
  predictions: SinglePredictionResponse[];
};

export type LabelRequest = {
  id: string;
  label: string;
};
