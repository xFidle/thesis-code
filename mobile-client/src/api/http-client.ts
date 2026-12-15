import { create } from 'axios';

import { API_URL } from '@/settings';

import { authorize, retryUnauthorized } from './auth';

export const httpClient = create({ baseURL: API_URL });
httpClient.interceptors.request.use(authorize);
httpClient.interceptors.response.use(null, retryUnauthorized);
