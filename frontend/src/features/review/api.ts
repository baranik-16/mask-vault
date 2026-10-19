import { CLIENT_API_BASE_URL } from "@/lib/config";

import type {
  EntityDetectionRun,
  HumanReviewRun,
  PolicyEvaluation,
  ReviewApiError,
  ReviewSubmission,
  VisualDetectionRun,
} from "./types";

async function readError(
  response: Response,
): Promise<string> {
  try {
    const payload =
      (await response.json()) as ReviewApiError;

    return (
      payload.detail ??
      payload.error?.message ??
      `Request failed with status ${response.status}.`
    );
  } catch {
    return `Request failed with status ${response.status}.`;
  }
}

export async function getPolicyEvaluation(
  documentId: string,
): Promise<PolicyEvaluation> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/policy`,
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

  return (await response.json()) as PolicyEvaluation;
}

export async function getEntityDetections(
  documentId: string,
): Promise<EntityDetectionRun> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/detections`,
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

  return (await response.json()) as EntityDetectionRun;
}

export async function getVisualDetections(
  documentId: string,
): Promise<VisualDetectionRun> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/visual-detections`,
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

  return (await response.json()) as VisualDetectionRun;
}

export function getPagePreviewUrl(
  documentId: string,
  pageNumber: number,
): string {
  return (
    `${CLIENT_API_BASE_URL}/api/v1/documents/` +
    `${documentId}/pages/${pageNumber}/preview`
  );
}

export async function submitHumanReview(
  documentId: string,
  submission: ReviewSubmission,
): Promise<HumanReviewRun> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/review`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(submission),
    },
  );

  if (!response.ok) {
    throw new Error(
      await readError(response),
    );
  }

  return (await response.json()) as HumanReviewRun;
}

export async function getHumanReview(
  documentId: string,
): Promise<HumanReviewRun> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/review`,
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

  return (await response.json()) as HumanReviewRun;
}

export async function getOptionalHumanReview(
  documentId: string,
): Promise<HumanReviewRun | null> {
  const response = await fetch(
    `${CLIENT_API_BASE_URL}/api/v1/documents/${documentId}/review`,
    {
      method: "GET",
      cache: "no-store",
    },
  );

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(
      await readError(response),
    );
  }

  return (await response.json()) as HumanReviewRun;
}
