/* eslint-disable @next/next/no-img-element */

"use client";

import { useMemo, useState } from "react";

import {
  getEntityDetections,
  getOptionalHumanReview,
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
  PolicyDecision,
  PolicyEvaluation,
  VisualDetectionRun,
} from "./types";

type ReviewWorkspaceProps = {
  documentId: string;
  documentType?: string;
};

const actionLabels: Record<
  PolicyAction,
  string
> = {
  retain: "Retain",
  redact: "Redact",
  review: "Review",
};

function formatLabel(
  value: string,
  documentType?: string,
): string {
  const commonLabels: Record<string, string> = {
    pan_number: "PAN Number",
    aadhaar_number: "Aadhaar Number",
    driving_licence_number:
      "Driving Licence Number",
    passport_number: "Passport Number",
    date_of_birth: "Date of Birth",
    secondary_person_name:
      "Parent / Secondary Name",
    address: "Address",
    email: "Email Address",
    phone: "Phone Number",
    account_number: "Account Number",
    customer_id: "Customer ID",
    payment_reference:
      "Payment Reference",
    iban: "IBAN",
    sort_code: "Sort Code",
    date_time: "Date / Time",
    organization: "Organization",
    location: "Location",
    qr_code: "QR Code",
    photograph: "Photograph",
    signature: "Signature",
  };

  if (value === "person_name") {
    switch (documentType) {
      case "pan_card":
        return "Cardholder Name";

      case "aadhaar_card":
        return "Aadhaar Holder Name";

      case "driving_licence":
        return "Licence Holder Name";

      case "passport":
        return "Passport Holder Name";

      case "bank_statement":
        return "Account Holder Name";

      case "payslip":
        return "Employee Name";

      case "academic_certificate":
        return "Student Name";

      default:
        return "Person Name";
    }
  }

  return (
    commonLabels[value] ??
    value
      .split("_")
      .map(
        (part) =>
          part.charAt(0).toUpperCase() +
          part.slice(1),
      )
      .join(" ")
  );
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

function completedSelections(
  review: HumanReviewRun,
): Record<string, FinalReviewAction> {
  const selections: Record<
    string,
    FinalReviewAction
  > = {};

  for (const decision of review.decisions) {
    selections[
      decision.policy_decision_id
    ] = decision.final_action;
  }

  return selections;
}

export function ReviewWorkspace({
  documentId,
  documentType,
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
    overrideMode,
    setOverrideMode,
  ] = useState<Record<string, boolean>>(
    {},
  );

  const [
    showRecommendations,
    setShowRecommendations,
  ] = useState(false);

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

  const reviewDecisions = useMemo(
    () =>
      evaluation?.decisions.filter(
        (decision) =>
          decision.action === "review",
      ) ?? [],
    [evaluation],
  );

  const recommendedDecisions = useMemo(
    () =>
      evaluation?.decisions.filter(
        (decision) =>
          decision.action !== "review",
      ) ?? [],
    [evaluation],
  );

  const unresolvedCount = useMemo(
    () =>
      reviewDecisions.filter(
        (decision) =>
          !selections[decision.id],
      ).length,
    [reviewDecisions, selections],
  );

  const actualOverrideCount = useMemo(
    () =>
      completedReview?.decisions.filter(
        (decision) =>
          decision.proposed_action !==
            "review" &&
          decision.proposed_action !==
            decision.final_action,
      ).length ?? 0,
    [completedReview],
  );

  const resolvedReviewCount = useMemo(
    () =>
      completedReview?.decisions.filter(
        (decision) =>
          decision.proposed_action ===
          "review",
      ).length ?? 0,
    [completedReview],
  );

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
        existingReview,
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

        getOptionalHumanReview(
          documentId,
        ),
      ]);

      setEvaluation(result);

      setEntityDetections(
        entityResult,
      );

      setVisualDetections(
        visualResult,
      );

      setCompletedReview(
        existingReview,
      );

      if (existingReview) {
        setSelections(
          completedSelections(
            existingReview,
          ),
        );
      } else {
        setSelections(
          initialSelections(result),
        );
      }

      setOverrideMode({});
      setShowRecommendations(false);

      const firstReviewDecision =
        result.decisions.find(
          (decision) =>
            decision.action ===
            "review",
        );

      setSelectedPage(
        firstReviewDecision
          ?.page_number ??
          result.decisions[0]
            ?.page_number ??
          1,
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

  function startOverride(
    decisionId: string,
  ) {
    if (completedReview) {
      return;
    }

    setOverrideMode((current) => ({
      ...current,
      [decisionId]: true,
    }));
  }

  function cancelOverride(
  decision: PolicyDecision,
) {
  if (
    completedReview ||
    decision.action === "review"
  ) {
    return;
  }

  const recommendedAction: FinalReviewAction =
    decision.action;

  setSelections((current) => ({
    ...current,
    [decision.id]:
      recommendedAction,
  }));

  setOverrideMode((current) => ({
    ...current,
    [decision.id]: false,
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
      const decisions =
        evaluation.decisions.map(
          (decision) => {
            const finalAction =
              selections[
                decision.id
              ];

            if (!finalAction) {
              throw new Error(
                `A final treatment is missing for region ${
                  decisionNumbers.get(
                    decision.id,
                  ) ?? ""
                }.`,
              );
            }

            return {
              policy_decision_id:
                decision.id,
              final_action:
                finalAction,
              note: null,
            };
          },
        );

      const submittedReview =
        await submitHumanReview(
          documentId,
          {
            policy_evaluation_run_id:
              evaluation.id,
            decisions,
          },
        );

      const persistedReview =
        await getOptionalHumanReview(
          documentId,
        );

      setCompletedReview(
        persistedReview ??
          submittedReview,
      );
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

  function renderChoiceButtons(
    decision: PolicyDecision,
  ) {
    const selected =
      selections[
        decision.id
      ];

    return (
      <div className="reviewChoice">
        <span>Final treatment</span>

        <div className="reviewChoiceButtons">
          <button
            type="button"
            className={`reviewChoiceButton ${
              selected === "retain"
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
              completedReview !== null
            }
          >
            Retain
          </button>

          <button
            type="button"
            className={`reviewChoiceButton ${
              selected === "redact"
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
              completedReview !== null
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
    );
  }

  function renderDecisionCard(
    decision: PolicyDecision,
    mode:
      | "required"
      | "recommendation",
  ) {
    const number =
      decisionNumbers.get(
        decision.id,
      );

    const selected =
      selections[
        decision.id
      ];

    const isOverriding =
      overrideMode[
        decision.id
      ] === true;

    const finalAction =
      selected ??
      decision.action;

    return (
      <article
        className={`reviewDecisionCard ${
          mode === "required"
            ? "reviewDecisionCardRequired"
            : "reviewDecisionCardRecommendation"
        }`}
        key={decision.id}
      >
        <div className="reviewDecisionTop">
          <div>
            <span className="reviewDecisionKind">
              Region{" "}
              {String(
                number ?? 0,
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
              {formatLabel(decision.subject_type, documentType)}
            </h3>
          </div>

          <span
            className={`reviewAction reviewAction-${decision.action}`}
          >
            {mode === "required"
              ? "Needs decision"
              : `Recommended: ${
                  actionLabels[
                    decision.action
                  ]
                }`}
          </span>
        </div>

        <dl className="reviewDecisionMeta">
          <div>
            <dt>Page</dt>
            <dd>
              {decision.page_number}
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

        {mode === "required" ? (
          renderChoiceButtons(
            decision,
          )
        ) : isOverriding ? (
          <>
            <div className="reviewOverrideNotice">
              <span>
                Overriding system recommendation
              </span>

              <strong>
                Original:{" "}
                {
                  actionLabels[
                    decision.action
                  ]
                }
              </strong>
            </div>

            {renderChoiceButtons(
              decision,
            )}

            {!completedReview ? (
              <button
                className="reviewUseRecommendationButton"
                type="button"
                onClick={() =>
                  cancelOverride(
                    decision,
                  )
                }
              >
                Use system recommendation
              </button>
            ) : null}
          </>
        ) : (
          <div className="reviewAcceptedRecommendation">
            <div>
              <span>
                Final treatment
              </span>

              <strong
                className={`reviewAcceptedAction reviewAcceptedAction-${finalAction}`}
              >
                {
                  actionLabels[
                    finalAction
                  ]
                }
              </strong>
            </div>

            {!completedReview ? (
              <button
                className="reviewOverrideButton"
                type="button"
                onClick={() =>
                  startOverride(
                    decision.id,
                  )
                }
              >
                Override recommendation
              </button>
            ) : null}
          </div>
        )}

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
            completed, inspect the
            purpose-aware decisions before
            any permanent transformation
            takes place.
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
          Resolve uncertain regions first.
          System recommendations are accepted
          automatically unless you choose to
          override them.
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
              {
                completedReview.decision_count
              }{" "}
              decisions were confirmed.{" "}
              {resolvedReviewCount} uncertain{" "}
              {resolvedReviewCount === 1
                ? "decision was"
                : "decisions were"}{" "}
              resolved
              {actualOverrideCount > 0
                ? `, and ${actualOverrideCount} system ${
                    actualOverrideCount ===
                    1
                      ? "recommendation was"
                      : "recommendations were"
                  } overridden`
                : ""}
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
                Decision metadata remains
                available below, but the
                protected page image could
                not be loaded.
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
                        key={decision.id}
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
                        title={`${formatLabel(decision.subject_type, documentType)} — ${
                          actionLabels[
                            decision.action
                          ]
                        }`}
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

      <div className="reviewPriorityHeader">
        <div>
          <p className="eyebrow">
            Priority review
          </p>

          <h3>
            Needs your decision
          </h3>

          <p>
            Only uncertain policy decisions
            require manual input.
          </p>
        </div>

        <div className="reviewPriorityActions">
          <span className="reviewPriorityBadge">
            {reviewDecisions.length}{" "}
            {reviewDecisions.length === 1
              ? "item"
              : "items"}
          </span>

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
      </div>

      {reviewDecisions.length > 0 ? (
        <div className="reviewDecisionList">
          {reviewDecisions.map(
            (decision) =>
              renderDecisionCard(
                decision,
                "required",
              ),
          )}
        </div>
      ) : (
        <div className="reviewNoManualReview">
          <h3>
            No manual decisions required
          </h3>

          <p>
            Every detected region has a
            purpose-aware system
            recommendation. You can still
            inspect and override those
            recommendations below.
          </p>
        </div>
      )}

      <div className="reviewRecommendationPanel">
        <div className="reviewRecommendationHeader">
          <div>
            <p className="eyebrow">
              System recommendations
            </p>

            <h3>
              {recommendedDecisions.length}{" "}
              pre-resolved decisions
            </h3>

            <p>
              {evaluation.redact_count} are
              recommended for redaction and{" "}
              {evaluation.retain_count} are
              recommended for retention.
              These are accepted
              automatically unless you
              override them.
            </p>
          </div>

          <button
            className="reviewRecommendationToggle"
            type="button"
            onClick={() =>
              setShowRecommendations(
                (current) =>
                  !current,
              )
            }
            aria-expanded={
              showRecommendations
            }
          >
            {showRecommendations
              ? "Hide recommendations"
              : "Show recommendations"}
          </button>
        </div>

        {showRecommendations ? (
          <div className="reviewDecisionList reviewRecommendationList">
            {recommendedDecisions.map(
              (decision) =>
                renderDecisionCard(
                  decision,
                  "recommendation",
                ),
            )}
          </div>
        ) : null}
      </div>

      {!completedReview &&
      evaluation.decisions.length > 0 ? (
        <div className="reviewConfirmPanel">
          <div>
            <h3>
              Confirm human review
            </h3>

            <p>
              {unresolvedCount > 0
                ? `${unresolvedCount} uncertain ${
                    unresolvedCount === 1
                      ? "decision still requires"
                      : "decisions still require"
                  } a final treatment.`
                : `All ${reviewDecisions.length} uncertain ${
                    reviewDecisions.length ===
                    1
                      ? "decision is"
                      : "decisions are"
                  } resolved. The remaining ${recommendedDecisions.length} system recommendations will be used unless overridden.`}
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
