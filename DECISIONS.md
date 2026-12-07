# Project decisions

## Phase 0

- Keep the project document's top-level structure and reserve directories for later phases with empty marker files.
- Pin the direct dependencies used by the Phase 0 scaffold. Add dependencies for data processing, training and the demo as those phases are implemented.
- Store shared experiment settings in `configs/base.yaml` and audit and model parameters in their own files. Phase 0 can load each YAML file independently.
