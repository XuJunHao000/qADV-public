# Supplementary snapshot changes

Based on upstream main at 7d00a670bc3e6e486ad769fd721fea6dc68671ae.

## Public distribution: MIT License (9 December 2026)

- Added the standard MIT License for qADV source code and associated documentation.
- Updated licensing and citation metadata, retained third-party notices, and regenerated the integrity manifest.
- No scientific code, model checkpoints or result tables changed.

## Initial supplementary snapshot

- Selected scientific source, tests, small reference tables and two checkpoints.
- Excluded manuscript drafts, rebuttal materials, internal handoff/backup records and local environments.
- Added English installation/reproduction/method/data/validation documentation.
- Added deterministic synthetic inputs, finite-budget reporting, regression tests and an integrity checker.
- Removed automatic private-cloud upload options/calls.
- Replaced private-host examples and historical plot/input defaults with portable paths or explicit required arguments.
- Changed default checkpoint paths to models/ and made missing-checkpoint messages portable.
- Added benchmark help, argument validation and a nonzero exit on chain failure.
- Added a diagnostic row when vanilla Grover spends its budget entirely on counting, changing logging for previously header-only files, not search decisions/query charges.
- Translated selected comments; retained source attribution and historical method names.
- Retained Julia dependencies. Missing original raw experiments were not regenerated or invented.

provenance/SOURCE_MANIFEST.json maps retained files to original paths/hashes and flags modifications. SHA256SUMS.txt records final contents. New files are separately identified in provenance.
