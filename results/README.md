# Result files

| File | Content |
|:--|:--|
| `raw_inventory.json` | Input counts and parsing checks before curation |
| `raw_input_sha256.json` | SHA-256 digest of every copied raw input file |
| `environment.json` | Python and Biopython versions used for the build |
| `exact_duplicate_groups.json` | Exact-sequence groups in raw data and after split hygiene |
| `raw_exact_duplicate_groups.csv` | Flat table of all raw exact-sequence duplicate groups |
| `conflicting_sequence_families.csv` | Duplicate groups whose members have different residue labels |
| `dedup_summary.json` | Manifest counts, hashes, policies and alignment settings |
| `removal_ledger_<manifest>.csv` | Every removed record and its reason |
| `validation_report.json` | Machine-checked invariants for every manifest |
| `AUDIT_REPORT.md` | Human-readable summary generated from the machine outputs |

The authoritative machine-readable outputs are the JSON files. The Markdown
report is generated and is not maintained by hand.
