import { skipToken, useQuery } from '@tanstack/react-query';
import { isAxiosError } from 'axios';

import { getCutout, getSet, getSetDetailed } from '@/api';

const options = {
  staleTime: Infinity,
  meta: { silent: true },
  retry: (count: number, error: Error) =>
    count < 2 && !(isAxiosError(error) && (error.response?.status ?? 500) < 500),
};

export function useSet(no: string) {
  return useQuery({
    queryKey: ['set', no],
    queryFn: () => getSet(no),
    ...options,
  });
}

export function useSetDetails(no: string | undefined) {
  return useQuery({
    queryKey: ['set', no, 'detailed'],
    queryFn: no ? () => getSetDetailed(no) : skipToken,
    ...options,
  });
}

export function useCutout(path: string | undefined) {
  return useQuery({
    queryKey: ['cutout', path],
    queryFn: path ? () => getCutout(path) : skipToken,
    ...options,
  });
}
