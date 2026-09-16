/* eslint-disable @next/next/no-img-element */

"use client";

import { useMemo, useState } from "react";

import {
  getEntityDetections,
  getPagePreviewUrl,
  getPolicyEvaluation,
  getVisualDetections,
  submitHumanReview,
} from "./api";
import type {
  BoundingBox,
  EntityDetectionRun,
  FinalReviewAction,
  HumanReviewRun,
  PolicyAction,
  PolicyEvaluation,
  VisualDetectionRun,
} from "./types";

type ReviewWorkspaceProps = {
  documentId: string;
};

const actionLabels: Record<PolicyAction, string> = {
  retain: "Retain",
  redact: "Redact",
  review: "Review",
};

function formatLabel(value: string): string {
  return value
    .split("_")
    .map(
      (part) =>
        part.charAt(0).toUpperCase() +
        part.slice(1),
    )
    .join(" ");
}

function formatConfidence(
  confidence: number,
): string {
  return `${Math.round(confidence * 100)}%`;
}

function initialSelections(
  evaluation: PolicyEvaluation,
): Record<string, FinalReviewAction> {
  const selections: Record<
    string,
    FinalReviewAction
  > = {};

  for (const decision of evaluation.decisions) {
    if (
      decision.action === "retain" ||
      decision.action === "redact"
    ) {
      selections[decision.id] =
        decision.action;
    }
  }

  return selections;
}

export function ReviewWorkspace({
  documentId,
}: ReviewWorkspaceProps) {
  const [evaluation, setEvaluation] =
    useState<PolicyEvaluation | null>(null);

  const [
    entityDetections,
    setEntityDetections,
  ] = useState<EntityDetectionRun | null>(
    null,
  );

  const [
    visualDetections,
    setVisualDetections,
  ] = useState<VisualDetectionRun | null>(
    null,
  );

  const [selections, setSelections] =
    useState<
      Record<string, FinalReviewAction>
    >({});

  const [
    completedReview,
    setCompletedReview,
  ] = useState<HumanReviewRun | null>(
    null,
  );

  const [
    selectedPage,
    setSelectedPage,
  ] = useState(1);

  const [
    previewError,
    setPreviewError,
  ] = useState(false);

  const [isLoading, setIsLoading] =
    useState(false);

  const [
    isSubmitting,
    setIsSubmitting,
  ] = useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const unresolvedCount = useMemo(() => {
    if (!evaluation) {
      return 0;
    }

    return evaluation.decisions.filter(
      (decision) =>
        !selections[decision.id],
    ).length;
  }, [evaluation, selections]);

  const reviewPages = useMemo(() => {
    if (!evaluation) {
      return [];
    }

    return Array.from(
      new Set(
        evaluation.decisions.map(
          (decision) =>
            decision.page_number,
        ),
      ),
    ).sort((a, b) => a - b);
  }, [evaluation]);

  const boundingBoxes = useMemo(() => {
    const boxes = new Map<
      string,
      BoundingBox
    >();

    for (
      const entity of
      entityDetections?.entities ?? []
    ) {
      boxes.set(entity.id, {
        bbox_x0: entity.bbox_x0,
        bbox_y0: entity.bbox_y0,
        bbox_x1: entity.bbox_x1,
        bbox_y1: entity.bbox_y1,
      });
    }

    for (
      const region of
      visualDetections?.regions ?? []
    ) {
      boxes.set(region.id, {
        bbox_x0: region.bbox_x0,
        bbox_y0: region.bbox_y0,
        bbox_x1: region.bbox_x1,
        bbox_y1: region.bbox_y1,
      });
    }

    return boxes;
  }, [
    entityDetections,
    visualDetections,
  ]);

  const decisionNumbers = useMemo(() => {
    const numbers = new Map<
      string,
      number
    >();

    evaluation?.decisions.forEach(
      (decision, index) => {
        numbers.set(
          decision.id,
          index + 1,
        );
      },
    );

    return numbers;
  }, [evaluation]);

  async function loadReview() {
    if (isLoading) {
      return;
    }

    setIsLoading(true);
    setError(null);
    setPreviewError(false);

    try {
      const result =
        await getPolicyEvaluation(
          documentId,
        );

      const [
        entityResult,
        visualResult,
      ] = await Promise.all([
        result.entity_detection_run_id
          ? getEntityDetections(
              documentId,
            )
          : Promise.resolve(null),

        result.visual_detection_run_id
          ? getVisualDetections(
              documentId,
            )
          : Promise.resolve(null),
      ]);

      setEvaluation(result);
      setEntityDetections(
        entityResult,
      );
      setVisualDetections(
        visualResult,
      );

      setSelections(
        initialSelections(result),
      );

      setCompletedReview(null);

      setSelectedPage(
        result.decisions[0]
          ?.page_number ?? 1,
      );
    } catch (requestError) {
      setEvaluation(null);

      setError(
        requestError instanceof Error
          ? requestError.message
          : "The review data could not be loaded.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  function choosePage(
    pageNumber: number,
  ) {
    setSelectedPage(pageNumber);
    setPreviewError(false);
  }

  function chooseAction(
    decisionId: string,
    action: FinalReviewAction,
  ) {
    if (completedReview) {
      return;
    }

    setSelections((current) => ({
      ...current,
      [decisionId]: action,
    }));
  }

  async function confirmReview() {
    if (
      !evaluation ||
      isSubmitting ||
      unresolvedCount > 0
    ) {
      return;
    }

    setIsSubmitting(true);
    setError(null);

    try {
      const review =
        await submitHumanReview(
          documentId,
          {
            policy_evaluation_run_id:
              evaluation.id,

            decisions:
              evaluation.decisions.map(
                (decision) => ({
                  policy_decision_id:
                    decision.id,

                  final_action:
                    selections[
                      decision.id
                    ],

                  note: null,
                }),
              ),
          },
        );

      setCompletedReview(review);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The review could not be submitted.",
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  if (!evaluation) {
    return (
      <section
        className="reviewSection"
        aria-labelledby="review-heading"
      >
        <div className="reviewIntro">
          <p className="eyebrow">
            Human review
          </p>

          <h2 id="review-heading">
            Inspect the minimum-disclosure
            proposal
          </h2>

          <p>
            Once private processing has
            completed, review every proposed
            retain, redact, and manual-review
            decision before any permanent
            transformation takes place.
          </p>
        </div>

        <div className="reviewWaitingCard">
          <div>
            <h3>
              {error
                ? "Review is not available yet"
                : "Ready to inspect policy decisions"}
            </h3>

            <p>
              {error
                ? "Processing may still be running. Try again shortly."
                : "Load the latest purpose-aware decisions generated for this document."}
            </p>

            {error ? (
              <p className="reviewError">
                {error}
              </p>
            ) : null}
          </div>

          <button
            className="primaryButton reviewLoadButton"
            type="button"
            onClick={loadReview}
            disabled={isLoading}
          >
            {isLoading
              ? "Loading review..."
              : error
                ? "Try again"
                : "Load review"}
          </button>
        </div>
      </section>
    );
  }

  return (
    <section
      className="reviewSection"
      aria-labelledby="review-heading"
    >
      <div className="reviewIntro">
        <p className="eyebrow">
          Human review
        </p>

        <h2 id="review-heading">
          Minimum-disclosure proposal
        </h2>

        <p>
          Inspect each detected region on
          the protected page preview,
          confirm or override the proposed
          treatment, then explicitly submit
          the review.
        </p>
      </div>

      {completedReview ? (
        <div className="reviewComplete">
          <div>
            <p className="eyebrow">
              Review confirmed
            </p>

            <h3>
              Human decisions recorded
            </h3>

            <p>
              {completedReview.decision_count}{" "}
              decisions were confirmed, with{" "}
              {completedReview.override_count}{" "}
              policy override
              {completedReview.override_count ===
              1
                ? ""
                : "s"}
              . The document is now queued
              for redaction.
            </p>
          </div>
        </div>
      ) : null}

      <div className="reviewSummary">
        <div className="reviewPurpose">
          <span>Sharing purpose</span>

          <strong>
            {formatLabel(
              evaluation.sharing_purpose,
            )}
          </strong>

          <small>
            {evaluation.policy_version}
          </small>
        </div>

        <dl className="reviewCounts">
          <div>
            <dt>Total</dt>
            <dd>
              {evaluation.decision_count}
            </dd>
          </div>

          <div>
            <dt>Retain</dt>
            <dd>
              {evaluation.retain_count}
            </dd>
          </div>

          <div>
            <dt>Redact</dt>
            <dd>
              {evaluation.redact_count}
            </dd>
          </div>

          <div>
            <dt>Needs review</dt>
            <dd>
              {evaluation.review_count}
            </dd>
          </div>
        </dl>
      </div>

      {reviewPages.length > 0 ? (
        <div className="reviewPreviewPanel">
          <div className="reviewPreviewHeader">
            <div>
              <p className="eyebrow">
                Protected preview
              </p>

              <h3>
                Inspect detected regions
              </h3>

              <p>
                Page images are generated
                from protected document
                storage and are not intended
                to be cached by the browser.
              </p>
            </div>

            <div
              className="reviewPageTabs"
              aria-label="Document pages"
            >
              {reviewPages.map(
                (pageNumber) => (
                  <button
                    key={pageNumber}
                    type="button"
                    className={`reviewPageButton ${
                      selectedPage ===
                      pageNumber
                        ? "reviewPageButtonActive"
                        : ""
                    }`}
                    onClick={() =>
                      choosePage(
                        pageNumber,
                      )
                    }
                  >
                    Page {pageNumber}
                  </button>
                ),
              )}
            </div>
          </div>

          {previewError ? (
            <div className="reviewPreviewUnavailable">
              <h3>
                Preview unavailable
              </h3>

              <p>
                The decision metadata is
                still available below, but
                the protected page image
                could not be loaded.
              </p>
            </div>
          ) : (
            <div className="reviewPreviewFrame">
              <div className="reviewPreviewCanvas">
                <img
                  key={selectedPage}
                  className="reviewPreviewImage"
                  src={getPagePreviewUrl(
                    documentId,
                    selectedPage,
                  )}
                  alt={`Protected document preview, page ${selectedPage}`}
                  onError={() =>
                    setPreviewError(true)
                  }
                />

                {evaluation.decisions
                  .filter(
                    (decision) =>
                      decision.page_number ===
                      selectedPage,
                  )
                  .map((decision) => {
                    const box =
                      boundingBoxes.get(
                        decision.subject_id,
                      );

                    if (!box) {
                      return null;
                    }

                    const finalAction =
                      selections[
                        decision.id
                      ] ??
                      decision.action;

                    const number =
                      decisionNumbers.get(
                        decision.id,
                      );

                    return (
                      <div
                        key={
                          decision.id
                        }
                        className={`reviewOverlay reviewOverlay-${finalAction}`}
                        style={{
                          left: `${
                            box.bbox_x0 *
                            100
                          }%`,
                          top: `${
                            box.bbox_y0 *
                            100
                          }%`,
                          width: `${
                            (box.bbox_x1 -
                              box.bbox_x0) *
                            100
                          }%`,
                          height: `${
                            (box.bbox_y1 -
                              box.bbox_y0) *
                            100
                          }%`,
                        }}
                        title={`${formatLabel(
                          decision.subject_type,
                        )} — ${actionLabels[decision.action]}`}
                      >
                        <span>
                          {number}
                        </span>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}

          <div className="reviewPreviewLegend">
            <span>
              <i className="reviewLegendRetain" />
              Retain
            </span>

            <span>
              <i className="reviewLegendRedact" />
              Redact
            </span>

            <span>
              <i className="reviewLegendReview" />
              Needs decision
            </span>
          </div>
        </div>
      ) : null}

      <div className="reviewDecisionHeader">
        <div>
          <h3>Detected regions</h3>

          <p>
            Region numbers correspond to
            the boxes shown in the protected
            page preview.
          </p>
        </div>

        {!completedReview ? (
          <button
            className="reviewRefreshButton"
            type="button"
            onClick={loadReview}
            disabled={
              isLoading ||
              isSubmitting
            }
          >
            {isLoading
              ? "Refreshing..."
              : "Refresh"}
          </button>
        ) : null}
      </div>

      <div className="reviewDecisionList">
        {evaluation.decisions.map(
          (decision, index) => {
            const selected =
              selections[
                decision.id
              ];

            return (
              <article
                className="reviewDecisionCard"
                key={decision.id}
              >
                <div className="reviewDecisionTop">
                  <div>
                    <span className="reviewDecisionKind">
                      Region{" "}
                      {String(
                        index + 1,
                      ).padStart(
                        2,
                        "0",
                      )}
                      {" · "}
                      {decision.subject_kind ===
                      "visual_region"
                        ? "Visual region"
                        : "Detected entity"}
                    </span>

                    <h3>
                      {formatLabel(
                        decision.subject_type,
                      )}
                    </h3>
                  </div>

                  <span
                    className={`reviewAction reviewAction-${decision.action}`}
                  >
                    Proposed:{" "}
                    {
                      actionLabels[
                        decision.action
                      ]
                    }
                  </span>
                </div>

                <dl className="reviewDecisionMeta">
                  <div>
                    <dt>Page</dt>
                    <dd>
                      {
                        decision.page_number
                      }
                    </dd>
                  </div>

                  <div>
                    <dt>Confidence</dt>
                    <dd>
                      {formatConfidence(
                        decision.confidence,
                      )}
                    </dd>
                  </div>

                  <div>
                    <dt>Rule</dt>
                    <dd>
                      {decision.rule_id}
                    </dd>
                  </div>
                </dl>

                <div className="reviewRationale">
                  <span>
                    Why this decision?
                  </span>

                  <p>
                    {decision.rationale}
                  </p>
                </div>

                <div className="reviewChoice">
                  <span>
                    Final treatment
                  </span>

                  <div className="reviewChoiceButtons">
                    <button
                      type="button"
                      className={`reviewChoiceButton ${
                        selected ===
                        "retain"
                          ? "reviewChoiceButtonActive"
                          : ""
                      }`}
                      onClick={() =>
                        chooseAction(
                          decision.id,
                          "retain",
                        )
                      }
                      disabled={
                        completedReview !==
                        null
                      }
                    >
                      Retain
                    </button>

                    <button
                      type="button"
                      className={`reviewChoiceButton ${
                        selected ===
                        "redact"
                          ? "reviewChoiceButtonDanger"
                          : ""
                      }`}
                      onClick={() =>
                        chooseAction(
                          decision.id,
                          "redact",
                        )
                      }
                      disabled={
                        completedReview !==
                        null
                      }
                    >
                      Redact
                    </button>
                  </div>

                  {!selected ? (
                    <p className="reviewRequired">
                      A final treatment is
                      required.
                    </p>
                  ) : null}
                </div>

                <button
                  className="reviewLocateButton"
                  type="button"
                  onClick={() =>
                    choosePage(
                      decision.page_number,
                    )
                  }
                >
                  View on page{" "}
                  {decision.page_number}
                </button>
              </article>
            );
          },
        )}
      </div>

      {evaluation.decisions.length === 0 ? (
        <div className="reviewEmptyState">
          <h3>
            No sensitive regions detected
          </h3>

          <p>
            The policy evaluation completed
            without producing any reviewable
            regions.
          </p>
        </div>
      ) : null}

      {!completedReview &&
      evaluation.decisions.length > 0 ? (
        <div className="reviewConfirmPanel">
          <div>
            <h3>
              Confirm human review
            </h3>

            <p>
              {unresolvedCount > 0
                ? `${unresolvedCount} decision${
                    unresolvedCount === 1
                      ? ""
                      : "s"
                  } still require a final treatment.`
                : "Every decision is resolved and ready to submit."}
            </p>

            {error ? (
              <p className="reviewError">
                {error}
              </p>
            ) : null}
          </div>

          <button
            className="primaryButton reviewConfirmButton"
            type="button"
            onClick={confirmReview}
            disabled={
              unresolvedCount > 0 ||
              isSubmitting
            }
          >
            {isSubmitting
              ? "Confirming review..."
              : "Confirm review"}
          </button>
        </div>
      ) : null}
    </section>
  );
}