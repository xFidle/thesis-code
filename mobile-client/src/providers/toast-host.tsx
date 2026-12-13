import { useEffect } from 'react';

import { Toast } from '@/components/molecules/toast';
import { useToast } from '@/hooks/use-toast';
import { toast } from '@/utils/toast';

const TOAST_DURATION_MS = 4000;

export function ToastHost() {
  const current = useToast();

  useEffect(() => {
    if (!current) return;
    const timer = setTimeout(() => toast.dismiss(current.id), TOAST_DURATION_MS);
    return () => clearTimeout(timer);
  }, [current]);

  if (!current) return null;

  return (
    <Toast
      key={current.message}
      message={current.message}
      onDismiss={() => toast.dismiss(current.id)}
    />
  );
}
