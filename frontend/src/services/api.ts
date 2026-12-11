const API_BASE = '/api/v1';

export function getToken(): string | null {
  return localStorage.getItem('medal_token');
}

export function setToken(token: string | null): void {
  if (token) {
    localStorage.setItem('medal_token', token);
  } else {
    localStorage.removeItem('medal_token');
  }
}

export function getImageFileUrl(
  imageId: number,
  options: { thumb?: boolean; heatmap?: boolean } = {}
): string {
  const params = new URLSearchParams();
  if (options.thumb) params.set('thumb', 'true');
  if (options.heatmap) params.set('heatmap', 'true');
  const token = getToken();
  if (token) params.set('token', token);
  return `${API_BASE}/images/${imageId}/file?${params.toString()}`;
}

export async function apiRequest<T>(
  path: string,
  init: RequestInit = {}
): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers || {});
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });

  if (res.status === 204) {
    return undefined as T;
  }

  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }

  if (!res.ok) {
    const detail =
      typeof data === 'object' && data !== null && 'detail' in data
        ? String((data as { detail: unknown }).detail)
        : `Request failed with status ${res.status}`;
    throw new Error(detail);
  }

  return data as T;
}
