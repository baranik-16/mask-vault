import type { BackendReadiness } from "@/lib/api";

type SystemStatusProps = {
  readiness: BackendReadiness;
};

function humanizeStatus(status: BackendReadiness["status"]): string {
  if (status === "ready") return "Foundation operational";
  if (status === "degraded") return "Infrastructure degraded";
  return "API offline";
}

export function SystemStatus({ readiness }: SystemStatusProps) {
  return (
    <section className="statusCard" aria-labelledby="system-status-heading">
      <div>
        <p className="eyebrow">System status</p>
        <h2 id="system-status-heading">{humanizeStatus(readiness.status)}</h2>
      </div>

      <dl className="dependencyGrid">
        <div>
          <dt>FastAPI</dt>
          <dd>{readiness.status === "offline" ? "Unavailable" : "Connected"}</dd>
        </div>

        <div>
          <dt>PostgreSQL</dt>
          <dd>{readiness.dependencies.postgres ? "Ready" : "Unavailable"}</dd>
        </div>

        <div>
          <dt>Redis</dt>
          <dd>{readiness.dependencies.redis ? "Ready" : "Unavailable"}</dd>
        </div>

        <div>
          <dt>Encrypted storage</dt>
          <dd>{readiness.dependencies.encrypted_storage ? "Ready" : "Unavailable"}</dd>
        </div>
      </dl>
    </section>
  );
}
