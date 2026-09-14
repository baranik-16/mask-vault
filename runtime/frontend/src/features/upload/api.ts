import { PUBLIC_API_BASE_URL } from "@/lib/config";
import type { ApiErrorPayload, DocumentType, SharingPurpose, UploadResult } from "./types";

async function readError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as ApiErrorPayload;
    return payload.error?.message ?? `Request failed with status ${response.status}.`;
  } catch {
    return `Request failed with status ${response.status}.`;
  }
}

export async function uploadDocument(input: {
  file: File;
  documentType: DocumentType;
  sharingPurpose: SharingPurpose;
}): Promise<UploadResult> {
  const form = new FormData();
  form.append("file", input.file);
  form.append("document_type", input.documentType);
  form.append("sharing_purpose", input.sharingPurpose);

  const response = await fetch(`${PUBLIC_API_BASE_URL}/api/v1/documents`, {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as UploadResult;
}

export async function deleteDocument(documentId: string): Promise<void> {
  const response = await fetch(`${PUBLIC_API_BASE_URL}/api/v1/documents/${documentId}`, {
    method: "DELETE",
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }
}
