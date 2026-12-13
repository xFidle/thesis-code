import { useSyncExternalStore } from 'react';

import { toast } from '@/utils/toast';

export function useToast() {
  return useSyncExternalStore(toast.subscribe, toast.current);
}
