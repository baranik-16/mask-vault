import { getServerApiBaseUrl } from "@/lib/config";

export type BackendReadiness = {
  status: "ready" | "degraded" | "offline";
  dependencies: {
    postgres: boolean;
    redis: boolean;
    encrypted_storage: boolean;
  };
};

export async function getBackendReadiness(): Promise<BackendReadiness> {
  try {
    const response = await fetch(`${getServerApiBaseUrl()}/api/v1/ready`, {
      cache: "no-store",
      signal: AbortSignal.timeout(2500),
    });

    const payload = (await response.json()) as Omit<BackendReadiness, "status"> & {
      status: "ready" | "degraded";
    };

    return payload;
  } catch {
    return {
      status: "offline",
      dependencies: {
        postgres: false,
        redis: false,
        encrypted_storage: false,
      },
    };
  }
}
