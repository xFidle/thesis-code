type ToastMessage = { id: number; message: string };

let current: ToastMessage | null = null;
let nextId = 0;
const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((listener) => listener());
}

// Imperative so code outside React (the query client's error handlers) can raise a toast.
export const toast = {
  show(message: string) {
    nextId += 1;
    current = { id: nextId, message };
    emit();
  },
  dismiss(id?: number) {
    if (!current || (id !== undefined && current.id !== id)) return;
    current = null;
    emit();
  },
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  },
  current: () => current,
};
