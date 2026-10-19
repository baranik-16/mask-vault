"use client";

import { ProcessingStatus } from "@/features/processing/processing-status";
import { ReviewWorkspace } from "@/features/review/review-workspace";
import {
  ChangeEvent,
  DragEvent,
  FormEvent,
  useMemo,
  useState,
} from "react";

import { deleteDocument, uploadDocument } from "./api";
import type {
  DocumentType,
  SharingPurpose,
  UploadResult,
} from "./types";

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const ACCEPTED_EXTENSIONS = [".pdf", ".jpg", ".jpeg", ".png"];

const documentTypes: Array<{
  value: DocumentType;
  label: string;
}> = [
  {
    value: "bank_statement",
    label: "Bank statement",
  },
  {
    value: "payslip",
    label: "Payslip",
  },
  {
    value: "academic_certificate",
    label: "Academic certificate",
  },
  {
    value: "aadhaar_card",
    label: "Aadhaar card",
  },
  {
    value: "pan_card",
    label: "PAN card",
  },
  {
    value: "driving_licence",
    label: "Driving licence",
  },
  {
    value: "passport",
    label: "Passport",
  },
  {
    value: "utility_bill",
    label: "Utility bill",
  },
];

const sharingPurposes: Array<{
  value: SharingPurpose;
  label: string;
}> = [
  {
    value: "proof_of_address",
    label: "Proof of address",
  },
  {
    value: "proof_of_income",
    label: "Proof of income",
  },
  {
    value: "academic_verification",
    label: "Academic verification",
  },
  {
    value: "identity_verification",
    label: "Identity verification",
  },
  {
    value: "kyc_verification",
    label: "KYC verification",
  },
  {
    value: "age_verification",
    label: "Age verification",
  },
  {
    value: "employment_verification",
    label: "Employment verification",
  },
  {
    value: "loan_application",
    label: "Loan / credit application",
  },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${Math.max(
      1,
      Math.round(bytes / 1024),
    )} KB`;
  }

  return `${(
    bytes /
    (1024 * 1024)
  ).toFixed(1)} MB`;
}

function validateSelectedFile(
  file: File,
): string | null {
  const extension = file.name.includes(".")
    ? `.${file.name
        .split(".")
        .pop()
        ?.toLowerCase() ?? ""}`
    : "";

  if (
    !ACCEPTED_EXTENSIONS.includes(
      extension,
    )
  ) {
    return "Choose a PDF, JPEG, or PNG document.";
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return "The document exceeds the 25 MB upload limit.";
  }

  if (file.size === 0) {
    return "The selected file is empty.";
  }

  return null;
}

export function DocumentUpload() {
  const [file, setFile] =
    useState<File | null>(null);

  const [documentType, setDocumentType] =
    useState<DocumentType>(
      "bank_statement",
    );

  const [
    sharingPurpose,
    setSharingPurpose,
  ] = useState<SharingPurpose>(
    "proof_of_address",
  );

  const [isDragging, setIsDragging] =
    useState(false);

  const [
    isSubmitting,
    setIsSubmitting,
  ] = useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const [result, setResult] =
    useState<UploadResult | null>(null);

  const [deleted, setDeleted] =
    useState(false);

  const retentionText = useMemo(() => {
    if (!result) {
      return null;
    }

    return new Date(
      result.document.retention_expires_at,
    ).toLocaleString();
  }, [result]);

  function chooseFile(
    nextFile: File | null,
  ) {
    setResult(null);
    setDeleted(false);
    setError(null);

    if (!nextFile) {
      setFile(null);
      return;
    }

    const validationError =
      validateSelectedFile(nextFile);

    if (validationError) {
      setFile(null);
      setError(validationError);
      return;
    }

    setFile(nextFile);
  }

  function onFileChange(
    event: ChangeEvent<HTMLInputElement>,
  ) {
    chooseFile(
      event.target.files?.[0] ?? null,
    );
  }

  function onDrop(
    event: DragEvent<HTMLLabelElement>,
  ) {
    event.preventDefault();
    setIsDragging(false);

    chooseFile(
      event.dataTransfer.files?.[0] ??
        null,
    );
  }

  async function onSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    if (!file || isSubmitting) {
      return;
    }

    setIsSubmitting(true);
    setError(null);

    try {
      const uploadResult =
        await uploadDocument({
          file,
          documentType,
          sharingPurpose,
        });

      setResult(uploadResult);
      setDeleted(false);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Upload failed.",
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  async function onDeleteNow() {
    if (!result || deleted) {
      return;
    }

    setError(null);

    try {
      await deleteDocument(
        result.document.id,
      );

      setDeleted(true);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Deletion failed.",
      );
    }
  }

  return (
    <section
      className="uploadSection"
      aria-labelledby="upload-heading"
    >
      <div className="uploadIntro">
        <p className="eyebrow">
          Secure ingestion
        </p>

        <h2 id="upload-heading">
          Prepare a document for
          minimum-disclosure processing
        </h2>

        <p>
          The backend validates the real
          file signature and parseability
          before storing only an AES-256-GCM
          encrypted object under an opaque
          server-generated identifier.
        </p>
      </div>

      <div className="uploadGrid">
        <form
          className="uploadCard"
          onSubmit={onSubmit}
        >
          <label
            className={`dropZone ${
              isDragging
                ? "dropZoneActive"
                : ""
            }`}
            onDragEnter={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragOver={(event) =>
              event.preventDefault()
            }
            onDragLeave={() =>
              setIsDragging(false)
            }
            onDrop={onDrop}
          >
            <input
              className="fileInput"
              type="file"
              accept=".pdf,.jpg,.jpeg,.png,application/pdf,image/jpeg,image/png"
              onChange={onFileChange}
            />

            <span className="dropZoneTitle">
              {file
                ? file.name
                : "Drop a document here"}
            </span>

            <span className="dropZoneMeta">
              {file
                ? `${formatBytes(
                    file.size,
                  )} · ready to validate`
                : "PDF, JPEG or PNG · up to 25 MB"}
            </span>
          </label>

          <div className="formGrid">
            <label className="fieldLabel">
              Document type

              <select
                value={documentType}
                onChange={(event) =>
                  setDocumentType(
                    event.target
                      .value as DocumentType,
                  )
                }
              >
                {documentTypes.map(
                  (item) => (
                    <option
                      key={item.value}
                      value={item.value}
                    >
                      {item.label}
                    </option>
                  ),
                )}
              </select>
            </label>

            <label className="fieldLabel">
              Sharing purpose

              <select
                value={sharingPurpose}
                onChange={(event) =>
                  setSharingPurpose(
                    event.target
                      .value as SharingPurpose,
                  )
                }
              >
                {sharingPurposes.map(
                  (item) => (
                    <option
                      key={item.value}
                      value={item.value}
                    >
                      {item.label}
                    </option>
                  ),
                )}
              </select>
            </label>
          </div>

          {error ? (
            <p className="formError">
              {error}
            </p>
          ) : null}

          <button
            className="primaryButton"
            type="submit"
            disabled={
              !file || isSubmitting
            }
          >
            {isSubmitting
              ? "Validating and encrypting…"
              : "Securely ingest document"}
          </button>
        </form>

        <aside
          className="privacyPanel"
          aria-label="Privacy mode"
        >
          <p className="eyebrow">
            Privacy mode
          </p>

          <h3>
            Trust is minimized by design
          </h3>

          <dl className="privacyFacts">
            <div>
              <dt>
                Processing location
              </dt>
              <dd>
                Local / private environment
              </dd>
            </div>

            <div>
              <dt>
                External AI APIs
              </dt>
              <dd>
                Disabled for core processing
              </dd>
            </div>

            <div>
              <dt>Stored upload</dt>
              <dd>
                AES-256-GCM encrypted
              </dd>
            </div>

            <div>
              <dt>Raw PII logging</dt>
              <dd>Prohibited</dd>
            </div>
          </dl>
        </aside>
      </div>

      {result ? (
        <div
          className="ingestionResult"
          aria-live="polite"
        >
          <div>
            <p className="eyebrow">
              Ingestion accepted
            </p>

            <h3>
              {deleted
                ? "Protected bytes deleted"
                : "Encrypted document queued"}
            </h3>

            <p className="resultCopy">
              {deleted
                ? "The encrypted object has been deleted and the unfinished job was cancelled."
                : "The document passed server-side validation and is queued for private processing."}
            </p>
          </div>

          <dl className="resultGrid">
            <div>
              <dt>Document ID</dt>
              <dd>
                {result.document.id}
              </dd>
            </div>

            <div>
              <dt>Job ID</dt>
              <dd>{result.job.id}</dd>
            </div>

            <div>
              <dt>Job status</dt>
              <dd>
                {deleted
                  ? "cancelled"
                  : result.job.status}
              </dd>
            </div>

            <div>
              <dt>Pages</dt>
              <dd>
                {
                  result.document
                    .page_count
                }
              </dd>
            </div>

            <div>
              <dt>
                Configured retention
                deadline
              </dt>
              <dd>
                {retentionText}
              </dd>
            </div>
          </dl>

          {!deleted ? (
            <button
              className="secondaryButton"
              type="button"
              onClick={onDeleteNow}
            >
              Delete document now
            </button>
          ) : null}
        </div>
      ) : null}

      {result && !deleted ? (
        <>
          <ProcessingStatus
            jobId={
              result.job.id
            }
            documentId={
              result.document.id
            }
          />

          <ReviewWorkspace
            documentId={
              result.document.id
            }
            documentType={
              result.document.document_type
            }
/>
        </>
      ) : null}
    </section>
  );
}