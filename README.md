# thesis-mappers

[Reproduce the thesis results](evaluation/README.md)

## Jira requests

For `jira_context` and `jira_action`, a classifier trained on 15,000 synthetic requests chooses among the four Jira operations and abstention. The service copies literal issue keys, comment bodies and titles, and resolves supported day and week windows relative to the supplied UTC reference. An ambiguous request can return JSON null. The caller still needs to enforce the selected project and request user confirmation before a write. Other providers use the existing sequence model.

The classifier coefficients and threshold ship in `api/app/services/jira_router_v1.json`. Training, selection and release checks are documented in the thesis workspace under `evaluation/round2/jira` and `evaluation/round2/audit`. To run service checks with dependencies installed, use `cd api && python -m unittest discover -s tests`.

The KAN-40 update keeps the trained coefficients and threshold. It distinguishes comment requests after a meeting preface, literal issue titles and search phrases that also contain verbs. For example, `List tasks filed 2 days ago` uses the full UTC day two days before the reference. An unsupported comment filter or a conflicting command can return null. These API-level examples assume that the caller already chose the correct Jira intent. The chat application also checks the active project, validates its own command format and requests confirmation before any write.

## Reviewed training examples

The authenticated `POST /training-examples` route records an unreviewed example. Each input consists of the trimmed prompt, intent and reference instant in UTC. The target must have a supported endpoint for that intent and the fields for that operation. Account and project scope come from the connection, outside the training target. The timestamp columns use UTC. Naive times are read as UTC and offset times are converted before storage.

A new example returns 201. Resubmission with the same target returns the original ID and status 200. A conflicting target returns 409 and invalid input returns 422. A transaction-scoped PostgreSQL advisory lock covers concurrent calls through this route. Direct table imports bypass that lock. The private review tool checks duplicates and conflicts again when exporting existing rows. No production table migration is needed.

Use the thesis workspace's `evaluation/round4/feedback/review.py` with service name `mapper` to collect a private batch, review decisions and export the approved snapshot. Keep the collection, decision record, approved file and its SHA-256 outside this repository. The digest verifies file identity. It does not authenticate the reviewer. Protect write access to the snapshot and the trusted digest independently.

Set `REVIEWED_DATASET` to the approved file and `REVIEWED_SHA256` to the digest recorded at review. From the training directory run `python scripts/train_mapper.py` in its isolated environment. The trainer validates the snapshot and records the digest in its model manifest. There is no fallback to unreviewed PostgreSQL rows. Training stays local by default. Answer yes to the explicit upload prompt to publish model files. Model upload omits local reports, logs and intermediate checkpoints. Keep private feedback and all training outputs outside the API image build context.
