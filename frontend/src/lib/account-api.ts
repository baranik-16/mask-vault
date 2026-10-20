/** Server-only, never exposed to browser requests. */

import { getBackendBearerToken, getServerApiBaseUrl } from "@/lib/config";

export type Account = { id: string; username: string };

export class AccountApiError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message);
  }
}

export async function requestAccount(
  operation: "login" | "signup",
  username: string,
  password: string,
): Promise<Account> {
  const token = getBackendBearerToken();
  const headers = new Headers({ "content-type": "application/json" });
  if (token) headers.set("authorization", `Bearer ${token}`);
  let response: Response;
  try {
    response = await fetch(`${getServerApiBaseUrl().replace(/\/+$/, "")}/api/v1/auth/${operation}`, {
      method: "POST",
      headers,
      cache: "no-store",
      signal: AbortSignal.timeout(15000),
      body: JSON.stringify({ username, password }),
    });
  } catch {
    throw new AccountApiError(503, "Account service is unavailable.");
  }
  const payload = await response.json().catch(() => null) as {
    id?: unknown; username?: unknown; detail?: unknown;
  } | null;
  if (!response.ok) {
    throw new AccountApiError(response.status, typeof payload?.detail === "string"
      ? payload.detail : "Account request failed.");
  }
  if (typeof payload?.id !== "string" || typeof payload.username !== "string") {
    throw new AccountApiError(502, "The account service returned an invalid response.");
  }
  return { id: payload.id, username: payload.username };
}
