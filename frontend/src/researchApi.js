import { useEffect, useState } from 'react';

export const apiPath = (path) => `/api${path}`;

export async function requestResearch(path, options) {
  const response = await fetch(apiPath(path), options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'The research service is unavailable.');
  }
  return response.json();
}

export function useResearch(path) {
  const [state, setState] = useState({ data: null, error: '' });
  useEffect(() => {
    const controller = new AbortController();
    requestResearch(path, { signal: controller.signal })
      .then((data) => setState({ data, error: '' }))
      .catch((error) => {
        if (error.name !== 'AbortError') setState({ data: null, error: 'The research service is unavailable.' });
      });
    return () => controller.abort();
  }, [path]);
  return state;
}

export const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
