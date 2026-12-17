# Data provenance

`data/raw/` is copied unchanged from the CoBRA release bundled with the
original DUET repository. The copy is independent and is never edited by the
pipeline.

`data/clean/manifests/` is generated from `data/raw/` by
`scripts/01_build_dedup.py`. A manifest contains:

- complete retained sequence and label records for every split;
- content hashes for every sequence and task;
- an itemised removal ledger with a reason for every excluded record;
- retained and removed counts by split;
- a manifest-level SHA-256 digest.

No downstream training should read `data/raw/` directly. It should consume one
validated manifest from `data/clean/manifests/`.
