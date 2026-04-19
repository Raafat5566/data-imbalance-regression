# Confidentiality Checklist

This repository is intentionally sanitized for public release.

## Removed

- Raw datasets and private sensor inputs
- Model weights and checkpoint files
- Generated submissions/predictions
- Hyperparameter databases
- Notebook execution outputs that may contain private traces
- Hardcoded local paths to private folders

## Included

- Reusable, generalized algorithms
- Synthetic-data example for demonstration
- Unit tests for core methods
- Public-safe documentation

## Public Release Rules

1. Keep `data/`, `models/`, and `artifacts/` out of version control.
2. Use environment variables or config files for local paths.
3. Never commit credentials, tokens, or customer data.
4. Prefer synthetic examples in notebooks and demos.
