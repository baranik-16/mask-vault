"use client";

import {
  useEffect,
  useState,
} from "react";

import {
  getProcessingJob,
  getSanitizedDocumentUrl,
} from "./api";

import type {
  ProcessingJob,
} from "./types";

type ProcessingStatusProps = {
  jobId: string;
  documentId: string;
};

const stageLabels: Record<
  string,
  string
> = {
  preprocessing: "Preparing document",
  extraction: "Extracting document structure",
  ocr: "Reading document content",
  detection: "Detecting sensitive information",
  policy_evaluation: "Applying sharing policy",
  human_review: "Waiting for your review",
  redaction: "Applying permanent redaction",
  verification: "Verifying sanitized output",
  complete: "Verified output ready",
};

function humanizeStage(
  stage: string,
): string {
  const known =
    stageLabels[stage.toLowerCase()];

  if (known) {
    return known;
  }

  return stage
    .replaceAll("_", " ")
    .replace(
      /\b\w/g,
      (character) =>
        character.toUpperCase(),
    );
}

function describeJob(
  job: ProcessingJob,
): string {
  if (
    job.status === "completed"
  ) {
    return (
      "Permanent redaction and independent verification " +
      "completed successfully. The sanitized document is ready."
    );
  }

  if (
    job.status ===
    "awaiting_review"
  ) {
    return (
      "Automated analysis is complete. Review the privacy " +
      "decisions below before permanent redaction begins."
    );
  }

  if (
    job.status === "failed"
  ) {
    return (
      "Processing stopped before a verified sanitized " +
      "document could be released."
    );
  }

  if (
    job.status === "cancelled"
  ) {
    return (
      "Processing was cancelled. No sanitized document " +
      "is available for release."
    );
  }

  if (
    job.stage.toLowerCase() ===
    "verification"
  ) {
    return (
      "The sanitized artifact has been created and is " +
      "undergoing independent verification before release."
    );
  }

  if (
    job.stage.toLowerCase() ===
    "redaction"
  ) {
    return (
      "Your confirmed decisions are being applied to a " +
      "new sanitized document."
    );
  }

  return (
    "Mask-Vault is processing the document in the private " +
    "document pipeline."
  );
}

function isTerminal(
  job: ProcessingJob,
): boolean {
  return (
    job.status === "completed" ||
    job.status === "failed" ||
    job.status === "cancelled"
  );
}

export function ProcessingStatus({
  jobId,
  documentId,
}: ProcessingStatusProps) {
  const [
    job,
    setJob,
  ] = useState<ProcessingJob | null>(
    null,
  );

  const [
    error,
    setError,
  ] = useState<string | null>(
    null,
  );

  useEffect(
    () => {
      let active = true;
      let timer:
        | ReturnType<typeof setTimeout>
        | null = null;

      async function poll(): Promise<void> {
        try {
          const latest =
            await getProcessingJob(
              jobId,
            );

          if (!active) {
            return;
          }

          setJob(latest);
          setError(null);

          if (
            !isTerminal(latest)
          ) {
            timer = setTimeout(
              poll,
              2000,
            );
          }
        } catch (
          caughtError
        ) {
          if (!active) {
            return;
          }

          setError(
            caughtError instanceof Error
              ? caughtError.message
              : "Processing status could not be loaded.",
          );

          timer = setTimeout(
            poll,
            4000,
          );
        }
      }

      void poll();

      return () => {
        active = false;

        if (timer) {
          clearTimeout(timer);
        }
      };
    },
    [jobId],
  );

  const progress =
    Math.min(
      100,
      Math.max(
        0,
        job?.progress_percent ?? 0,
      ),
    );

  const completed =
    job?.status === "completed";

  return (
    <section
      className={`processingStatus ${
        completed
          ? "processingStatusComplete"
          : ""
      }`}
      aria-labelledby="processing-status-heading"
      aria-live="polite"
    >
      <div className="processingStatusHeader">
        <div>
          <p className="eyebrow">
            Document processing
          </p>

          <h3 id="processing-status-heading">
            {job
              ? humanizeStage(
                  job.stage,
                )
              : "Checking processing status"}
          </h3>

          <p className="processingStatusCopy">
            {job
              ? describeJob(job)
              : "Retrieving the latest private processing state."}
          </p>
        </div>

        <div className="processingProgressValue">
          {progress}%
        </div>
      </div>

      <div
        className="processingProgressTrack"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
        aria-label="Document processing progress"
      >
        <div
          className="processingProgressBar"
          style={{
            width: `${progress}%`,
          }}
        />
      </div>

      {job ? (
        <div className="processingMeta">
          <span>
            Status{" "}
            <strong>
              {job.status.replaceAll(
                "_",
                " ",
              )}
            </strong>
          </span>

          <span>
            Stage{" "}
            <strong>
              {humanizeStage(
                job.stage,
              )}
            </strong>
          </span>
        </div>
      ) : null}

      {error ? (
        <p className="processingStatusError">
          {error} Retrying automatically.
        </p>
      ) : null}

      {job?.status === "failed" ? (
        <div className="processingFailure">
          <strong>
            Processing failed
          </strong>

          <p>
            {job.failure_code
              ? `Failure code: ${job.failure_code}`
              : "No verified output was released."}
          </p>
        </div>
      ) : null}

      {completed ? (
        <div className="verifiedOutput">
          <div>
            <p className="verifiedOutputLabel">
              Verified sanitized output
            </p>

            <strong>
              Ready for controlled release
            </strong>

            <p>
              Only the independently verified sanitized
              artifact is available through this download.
            </p>
          </div>

          <a
            className="verifiedDownloadButton"
            href={getSanitizedDocumentUrl(
              documentId,
            )}
          >
            Download verified document
          </a>
        </div>
      ) : null}
    </section>
  );
}