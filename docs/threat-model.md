# Lightweight threat model

This is a starter checklist, not a security certification.

| Threat | Current mitigation | Remaining work before production |
|---|---|---|
| Prompt injection in retrieved text | Context is framed as untrusted; answer asks for grounded output | Add policy enforcement outside the model, adversarial tests, and review of tool permissions |
| Unsupported answers | Empty lexical retrieval abstains; citations identify retrieved sources | Calibrate semantic relevance and verify claims against evidence |
| Sensitive query exposure | No query/answer logging in this app | Review provider retention, access controls, encryption, and data residency |
| Resource exhaustion | Question length and top-k are bounded; model call has timeout | Add auth, rate limiting, concurrency limits, and deployment-level quotas |
| Secret leakage | API key is read from environment and never returned | Use a managed secret store and secret scanning in the deployment pipeline |
| Cross-tenant data access | Not applicable to the single local demo | Add tenant-aware authorization and isolated retrieval before multi-tenant use |
