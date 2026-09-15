export type PolicyAction = "retain" | "redact" | "review";

export type FinalReviewAction = "retain" | "redact";

export type PolicySubjectKind =
  | "entity"
  | "visual_region";

export type PolicyDecision = {
  id: string;
  subject_id: string;
  subject_kind: PolicySubjectKind;
  subject_type: string;
  page_number: number;
  confidence: number;
  action: PolicyAction;
  rule_id: string;
  rationale: string;
};

export type PolicyEvaluation = {
  id: string;
  document_id: string;
  entity_detection_run_id: string | null;
  visual_detection_run_id: string | null;
  schema_version: string;
  policy_version: string;
  sharing_purpose: string;
  decision_count: number;
  retain_count: number;
  redact_count: number;
  review_count: number;
  processing_duration_ms: number;
  completed_at: string;
  decisions: PolicyDecision[];
};

export type BoundingBox = {
  bbox_x0: number;
  bbox_y0: number;
  bbox_x1: number;
  bbox_y1: number;
};

export type DetectedEntity = BoundingBox & {
  id: string;
  page_number: number;
  entity_type: string;
  confidence: number;
  detector_sources: string[];
};

export type EntityDetectionRun = {
  id: string;
  document_id: string;
  schema_version: string;
  detector_version: string;
  entity_count: number;
  processing_duration_ms: number;
  completed_at: string;
  entities: DetectedEntity[];
};

export type DetectedVisualRegion = BoundingBox & {
  id: string;
  page_number: number;
  region_type: string;
  confidence: number;
  detector_source: string;
};

export type VisualDetectionRun = {
  id: string;
  document_id: string;
  schema_version: string;
  detector_version: string;
  region_count: number;
  processing_duration_ms: number;
  completed_at: string;
  regions: DetectedVisualRegion[];
};

export type ReviewDecisionSubmission = {
  policy_decision_id: string;
  final_action: FinalReviewAction;
  note?: string | null;
};

export type ReviewSubmission = {
  policy_evaluation_run_id: string;
  decisions: ReviewDecisionSubmission[];
};

export type HumanReviewDecision = {
  id: string;
  policy_decision_id: string;
  proposed_action: PolicyAction;
  final_action: FinalReviewAction;
  was_overridden: boolean;
  note: string | null;
};

export type HumanReviewRun = {
  id: string;
  document_id: string;
  policy_evaluation_run_id: string;
  decision_count: number;
  override_count: number;
  completed_at: string;
  decisions: HumanReviewDecision[];
};

export type ReviewApiError = {
  detail?: string;
  error?: {
    code?: string;
    message?: string;
  };
};