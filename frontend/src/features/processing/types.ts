export type ProcessingJobStatus =
  | "queued"
  | "running"
  | "awaiting_review"
  | "completed"
  | "failed"
  | "cancelled";

export type ProcessingJob = {
  id: string;
  document_id: string;
  status: ProcessingJobStatus;
  stage: string;
  progress_percent: number;
  failure_code: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
};