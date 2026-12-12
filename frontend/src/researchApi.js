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
  const [state, setState] = useState({ data: null, error: '', loading: true });
  const [revision, setRevision] = useState(0);
  function reload() {
    setState((previous) => ({ ...previous, error: '', loading: true }));
    setRevision((current) => current + 1);
  }
  useEffect(() => {
    const controller = new AbortController();
    requestResearch(path, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setState({ data, error: '', loading: false });
      })
      .catch((error) => {
        if (!controller.signal.aborted && error.name !== 'AbortError') {
          setState((previous) => ({ ...previous, error: error.message, loading: false }));
        }
      });
    return () => controller.abort();
  }, [path, revision]);
  return { ...state, reload };
}

export const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
