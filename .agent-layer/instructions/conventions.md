# Engine conventions

- Every agent result must be submitted through a tool that validates it.
- Never parse agent messages or logs for results.
- Define application data with Pydantic models.
- Reject unknown input fields. Keep identifiers immutable.
- Never maintain legacy code.
- Model distinct workflow stages and events separately rather than overloading one model with stage flags and conditional fields.
- Store multi-step history as append-only event records and derive current views from it.
- Rely on session continuation; pass continued sessions only their current target and genuinely new inputs, keeping independent reviewers isolated.
