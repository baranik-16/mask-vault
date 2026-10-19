export const CLIENT_API_BASE_URL =
  "/api/backend";

export function getServerApiBaseUrl(): string {
  return (
    process.env.MASK_VAULT_API_URL ??
    "http://localhost:8000"
  );
}

export function getBackendBearerToken(): string | null {
  const token =
    process.env.MASK_VAULT_API_BEARER_TOKEN?.trim();

  return token || null;
}