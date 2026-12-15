import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { type PropsWithChildren, useState } from 'react';

import { errorMessage } from '@/utils/error-message';
import { toast } from '@/utils/toast';

const showError = (error: Error) => toast.show(errorMessage(error));

export function createQueryClient() {
  return new QueryClient({
    queryCache: new QueryCache({
      onError: (error, query) => query.meta?.silent || showError(error),
    }),
    mutationCache: new MutationCache({ onError: showError }),
  });
}

type QueryProviderProps = PropsWithChildren<{ client?: QueryClient }>;

export function QueryProvider({ client, children }: QueryProviderProps) {
  const [defaultClient] = useState(createQueryClient);
  return <QueryClientProvider client={client ?? defaultClient}>{children}</QueryClientProvider>;
}
