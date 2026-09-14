export const PUBLIC_API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export function getServerApiBaseUrl(): string {
  return process.env.MASK_VAULT_API_URL ?? PUBLIC_API_BASE_URL;
}
