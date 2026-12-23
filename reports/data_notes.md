# Data notes

- Source: City of Chicago Data Portal, 311 Service Requests, Socrata
  dataset `v6vf-nfxy` (https://data.cityofchicago.org). Public open data.
- Query (exact, in `pipeline.download_raw`): 10 field-service types,
  `status='Completed'`, `duplicate=false`, created 2025-01-01 to
  2026-10-31, columns limited to type/department/channel/dates/ward/
  community area/ZIP/lat-lon. Street addresses are never downloaded.
- Raw extract: 587,516 rows (~103 MB CSV), not committed (`.gitignore`);
  pipeline re-downloads it. Clean cohort: 587,232 after dropping
  negative or >365-day resolution durations (administrative close-outs).
- Label: `breach_7d = closed_date - created_date > 7 days`.
- Known biases: completed-only cohort right-censors recent long-running
  requests; closure timestamps may include bulk administrative updates;
  ZIP/community area missing for some requests (kept as "unknown").
