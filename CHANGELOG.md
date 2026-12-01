## 2026-12-01 — Harmonized seven-method CPU timing

Completed COLOR_SEVEN_METHOD_CPU_TIMING_V2: all seven original methods use the
same prepared RGB populations (CCIHP614 and CCTV463), CPU2threads, full warmup1pass
and measured3passes. Verified 30,156raw calls, exact frozen CCIHP predictions in
every pass, repeat outputs, arithmetic and source/artifact/input hashes. Updated
REPORT/README/selected-method profile/state; compact evidence in reports. Raw
per-region timing and inputs remain private. Preserved previous timing/accuracy,
active roster and website M4 selection; no fitting, GPU or parser work. Shared
server contention/order effects and exclusions are documented.

# Changes

## 2026-12-01 — Prepare reviewed publication on main

- Declare Pillow and TestClient HTTP clients in the development extra so fresh CI
  can collect pilot helper tests and execute API contract tests.
- Publish through the existing comparison PR targeting main, retaining branch and
  benchmark history. Runtime algorithms, trained artifacts and study scores remain unchanged.
- Local CPU software acceptance: 30 tests passed with GPU hidden; no dataset inference.

## 2026-12-01 — Document downstream M4 website integration

- Identify the website's M4 CPU method separately from the MLP research selection
  and standalone `prototype_rules_v2` default.
- Add a single M4 integration guide and link existing summaries/profile/setup to it.
- Extend `STUDY_STATE.json` with explicit website bindings; retain all study scores,
  selection/active registries, source, frozen configuration and historical results.
- Documentation/state-index changes only; no package version, API default, model
  calls, training, dependency installation or service changes.

## 1.1.0 — prototype_rules_v2

This is a behavior revision. Do not reuse old accuracy claims or old cache identities for new outputs.

- Name the shipped engine as a fixed prototype/rule classifier rather than a trained M5 ensemble. `M5Classifier` remains an import alias for compatibility.
- Validate RGB/BGR arrays, binary masks, garment types and half-open XYXY boxes. Invalid/nonintersecting regions raise `ValueError`; supplying both mask and bbox is rejected.
- Empty regions return `status=no_data`, `color_id=0`, null observed HEX/RGB, and an empty palette instead of an invented gray observation.
- Avoid duplicate/zero-weight palette entries; normalize palette mass over all analyzed pixels. Aggregate clusters of the same named color before choosing the dominant family.
- Remove the artificial 65% score floor. Keep `confidence` as a legacy field containing supporting color-family pixel fraction, with explicit `score_kind` and null `calibrated_probability`. Consumers must not display it as correctness probability.
- Use observed representative colors for both HEX and RGB, including multicolor. Add palette, warnings, region source and before/after erosion counts.
- Treat mask borders as exterior during erosion; retain the thin/small region when erosion would lose too much evidence. This changes full-image-mask behavior.
- Update API schema, error status codes, engine identity and packaged optional API module. Diagnostic cards adapt to requested dimensions and explain observed color / uncalibrated support.
- Replace unsupported README accuracy, M5, speed, invariance and Re-ID claims with the actual executable contract. Preserve old benchmark JSON and historical document snapshots.

No fitted model training, segmentation inference, CCIHP/CCTV benchmark rerun, dataset/annotation changes, GPU processing or dependency installation was performed for this revision. CPU synthetic tests and read-only label-provenance checks are not new accuracy results.
