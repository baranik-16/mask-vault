import { SystemStatus } from "@/components/system-status";
import { LogoutButton } from "@/features/auth/logout-button";
import { DocumentUpload } from "@/features/upload/document-upload";
import { redirect } from "next/navigation";

import { getBackendReadiness } from "@/lib/api";
import { hasValidSession } from "@/lib/auth";

const capabilities = [
  "Multimodal sensitive-information detection",
  "Purpose-aware RETAIN / REDACT / REVIEW decisions",
  "Human-controlled permanent redaction",
  "Independent post-redaction verification",
];

export default async function HomePage() {
  if (!(await hasValidSession())) {
    redirect("/login");
  }
  const readiness = await getBackendReadiness();

  return (
    <main>
      <header className="appTopbar">
        <div className="appBrand">
          <span className="appBrandMark">MV</span>

          <div>
            <strong>Mask-Vault</strong>
            <span>Private document workspace</span>
          </div>
        </div>

        <LogoutButton />
      </header>
      <section className="hero">
        <div className="heroCopy">
          <p className="eyebrow">Privacy-preserving Document AI</p>
          <h1>Reveal only what the recipient actually needs.</h1>
          <p className="lede">
            Mask-Vault combines document understanding, purpose-aware minimum disclosure,
            human review, secure transformation, and measurable verification.
          </p>
        </div>

        <div className="capabilityCard" aria-label="Core capabilities">
          {capabilities.map((capability, index) => (
            <div className="capability" key={capability}>
              <span>{String(index + 1).padStart(2, "0")}</span>
              <p>{capability}</p>
            </div>
          ))}
        </div>
      </section>

      <SystemStatus readiness={readiness} />
      <DocumentUpload />

    </main>
  );
}
