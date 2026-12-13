import { isAxiosError } from 'axios';

const fallback = 'Something went wrong. Try again.';

const byStatus: Partial<Record<number, string>> = {
  400: "Couldn't read this image.",
  401: "Couldn't sign in to the server. Try again later.",
  429: 'Too many requests. Try again in a minute.',
};

export function errorMessage(error: Error) {
  if (!isAxiosError(error)) return fallback;
  if (!error.response) return "Can't reach the server.";
  return byStatus[error.response.status] ?? fallback;
}
