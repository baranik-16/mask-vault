export type DocumentType = "bank_statement" | "payslip" | "academic_certificate";
export type SharingPurpose =
  | "proof_of_address"
  | "proof_of_income"
  | "academic_verification";

export type DocumentStatus =
  | "queued"
  | "processing"
  | "awaiting_review"
  | "completed"
  | "failed"
  | "deleted";

export type JobStatus =
  | "queued"
  | "running"
  | "awaiting_review"
  | "completed"
  | "failed"
  | "cancelled";

export type UploadResult = {
  document: {
    id: string;
    document_type: DocumentType;
    sharing_purpose: SharingPurpose;
    status: DocumentStatus;
    media_type: string;
    file_extension: string;
    byte_size: number;
    page_count: number;
    created_at: string;
    retention_expires_at: string;
  };
  job: {
    id: string;
    document_id: string;
    status: JobStatus;
    stage: string;
    progress_percent: number;
    failure_code: string | null;
    created_at: string;
    started_at: string | null;
    completed_at: string | null;
  };
};

export type ApiErrorPayload = {
  error?: {
    code?: string;
    message?: string;
  };
};
