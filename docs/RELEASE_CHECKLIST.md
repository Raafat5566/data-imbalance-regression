# Release Checklist

Use this checklist before every public release.

## Confidentiality

1. Confirm no raw/private data files are tracked.
2. Confirm no model checkpoints or generated prediction files are tracked.
3. Confirm no private databases or experiment logs are tracked.
4. Search for organization names, private project names, and confidential identifiers.
5. Search for local absolute paths (for example `C:\\...`, `D:\\...`).
6. Search for secrets (`api_key`, `token`, `password`, `secret`).

## Documentation

1. Confirm README uses general, public-safe language.
2. Confirm method descriptions stay high-level and do not expose internal confidential details.
3. Confirm acknowledgment text does not imply release of proprietary assets.
4. Confirm confidentiality policy documents are present and up to date.

## Technical Quality

1. Install dependencies and run tests.
2. Run at least one example end-to-end.
3. Confirm `.gitignore` blocks artifacts (`data/`, `models/`, `*.pth`, `*.csv`, `*.sqlite3`).
4. Run `git status --short` and review every changed file before commit.

## Final Publish

1. Tag release notes with a short summary of what changed.
2. Reconfirm repo visibility (public/private) before pushing.
3. Verify repository homepage README renders correctly on GitHub.
