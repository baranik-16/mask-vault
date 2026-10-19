import { CLIENT_API_BASE_URL } from "@/lib/config";

import type {
  ProcessingJob,
} from "./types";

type ApiErrorPayload = {
  detail?: string;
  error?: {
    message?: string;
  };
};

async function readError(
  response: Response,
): Promise<string> {
  try {
    const payload =
      (await response.json()) as ApiErrorPayload;

    return (
      payload.detail ??
      payload.error?.message ??
      `Request failed with status ${response.status}.`
    );
  } catch {
    return `Request failed with status ${response.status}.`;
  }
}

export async function getProcessingJob(
  jobId: string,
): Promise<ProcessingJob> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/jobs/${jobId}`,
    {
      method: "GET",
      cache: "no-store",
    },
  );

  if (!response.ok) {
    throw new Error(
      await readError(response),
    );
  }

  return (await response.json()) as ProcessingJob;
}

export function getSanitizedDocumentUrl(
  documentId: string,
): string {
  return (
    `${CLIENT_API_BASE_URL}/api/v1/documents/` +
    `${documentId}/sanitized`
  );
}