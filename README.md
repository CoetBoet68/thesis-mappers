# thesis-mappers

## Jira requests

For `jira_context` and `jira_action`, a classifier trained on 15,000 synthetic requests chooses among the four Jira operations and abstention. The service copies literal issue keys, comment bodies and titles, and resolves supported day and week windows relative to the supplied UTC reference. An ambiguous request can return JSON null. The caller still needs to enforce the selected project and request user confirmation before a write. Other providers use the existing sequence model.

The classifier coefficients and threshold ship in `api/app/services/jira_router_v1.json`. Training, selection and release checks are documented in the thesis workspace under `evaluation/round2/jira` and `evaluation/round2/audit`. To run service checks with dependencies installed, use `cd api && python -m unittest discover -s tests`.
