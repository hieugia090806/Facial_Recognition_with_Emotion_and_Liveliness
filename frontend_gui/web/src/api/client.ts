const configuredBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim();
export const API_BASE_URL = (configuredBase || "http://127.0.0.1:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export async function postImage<T>(path: string, image: File | Blob, signal?: AbortSignal): Promise<T> {
  const form = new FormData();
  const filename = image instanceof File ? image.name : "capture.jpg";
  form.append("image", image, filename);

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      body: form,
      signal,
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new Error(`Cannot reach AI backend at ${API_BASE_URL}. Check that FastAPI is running.`);
  }

  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      payload && typeof payload === "object" && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : response.statusText;
    throw new ApiError(`Backend error (${response.status}): ${detail || "Request failed"}`, response.status);
  }
  return payload as T;
}

export async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { signal });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload && typeof payload === "object" && "detail" in payload
      ? String((payload as { detail: unknown }).detail)
      : response.statusText;
    throw new ApiError(`Backend error (${response.status}): ${detail || "Request failed"}`, response.status);
  }
  return payload as T;
}
