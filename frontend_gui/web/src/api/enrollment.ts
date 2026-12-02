import { API_BASE_URL, ApiError, fetchJson } from "./client";

export type EnrollmentStatus = "REGISTERED" | "USER ALREADY EXISTS" | "ENROLL FAILED" | string;

export type EnrollmentResponse = {
  status: EnrollmentStatus;
  identity_id?: string;
  name?: string;
  message?: string;
  frames_used?: number;
  frames_rejected?: {
    no_face?: number;
    framing?: number;
    spoof?: number;
  };
};

export type IdentityRecord = {
  id: string;
  name: string;
  status?: string;
  check_ins?: number;
  last_check_in?: string | null;
};

async function readPayload<T>(response: Response): Promise<T> {
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload && typeof payload === "object" && "detail" in payload
      ? String((payload as { detail: unknown }).detail)
      : response.statusText;
    throw new ApiError(`Backend error (${response.status}): ${detail || "Request failed"}`, response.status);
  }
  return payload as T;
}

export async function enrollIdentity(
  name: string,
  frames: readonly Blob[],
  signal?: AbortSignal,
): Promise<EnrollmentResponse> {
  const form = new FormData();
  form.append("name", name.trim());
  frames.forEach((frame, index) => form.append("images", frame, `enrollment-${index + 1}.jpg`));

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/enroll`, {
      method: "POST",
      body: form,
      signal,
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new Error(`Cannot reach AI backend at ${API_BASE_URL}. Check that FastAPI is running.`);
  }
  return readPayload<EnrollmentResponse>(response);
}

export async function getIdentities(signal?: AbortSignal): Promise<IdentityRecord[]> {
  return fetchJson<IdentityRecord[]>("/api/identities", signal);
}

export async function removeIdentity(identityId: string, signal?: AbortSignal): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/identities/${encodeURIComponent(identityId)}`, {
      method: "DELETE",
      signal,
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new Error(`Cannot reach AI backend at ${API_BASE_URL}. Check that FastAPI is running.`);
  }
  await readPayload<{ removed: string }>(response);
}
