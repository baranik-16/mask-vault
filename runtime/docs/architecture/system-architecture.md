# Mask-Vault System Architecture

## Architectural principle

Document processing and federated training are separate planes. A normal upload never triggers a federated-learning round.

## Document-processing plane

1. User interface: upload, purpose selection, review, reports, temporary sharing.
2. FastAPI application: authentication, jobs, policy orchestration, audit metadata.
3. Document intelligence: PDF extraction, OCR, rules/Presidio, NER, LayoutLMv3, visual detection, entity fusion.
4. Privacy protection: purpose policy, human review, permanent redaction, sanitisation, independent verification.
5. Secure output: risk report, verification report, SHA-256 integrity evidence, digital signature, expiring share.
6. Infrastructure: PostgreSQL, Redis, object-storage abstraction.

## Federated-training plane

Local clients train selected model components using PyTorch. Flower coordinates FedAvg/FedProx experiments and SecAgg+ protected update aggregation. The resulting global model is validated and versioned before it can become an inference candidate.

## Trust boundary

The final redacted document is treated as untrusted input. Verification re-opens and independently re-inspects it rather than trusting the redaction operation to have succeeded.
