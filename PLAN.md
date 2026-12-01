Timing supplement closure: **COMPLETE_VERIFIED 1 December2026**. All7methods×2populations,
22,617measured+7,539warmup calls verified; see [results](REPORT.md#color-timing-v2).
No inference/training or website changes. Earlier timing-launch scope below is historical.

## Timing supplement authorized 1 December 2026

User authorizes harmonizing timing of all original seven methods. This is a
bounded CPU-only timing session, not renewed accuracy selection or training;
active candidates remain M1/M4/MLP and the website remains M4. Frozen before
measurement: [COLOR_METHOD_TIMING_V2](configs/COLOR_METHOD_TIMING_V2.json),
same prepared-pixel population/order for every method, CPU2threads, batch1,
full warmup1pass and full measured3passes including M5; RGB→method-required
features→classID, no palette/YOLO/parsing/I/O/API/DB in timed intervals.
Keep per-call warmup/measured logs and verify exact frozen CCIHP predictions
in every pass. Guard30min/RSS4GiB/disk50GiB, no retry/fallback. Detached PID and
source/environment manifests reside in private outputs; automatic result report
is published there only after exact membership and all7×2 populations pass.
Shared-server contention/order effects remain explicit. Historical timings and
research selection are preserved; do not substitute partial timings into the
final comparison. No GPU diagnostics, downloads, parsing or website restarts.

> **สถานะการนำไปใช้ — 1 ธันวาคม 2569:** เว็บใช้งาน M4 บน CPU แล้วตาม [integration guide](docs/WEBSITE_COLOR_METHOD_TH.md) รายชื่อ M1/M4/MLP ด้านล่างเป็นขอบเขตงานเปรียบเทียบในอนาคต ไม่ใช่คิวงานที่กำลังรัน และไม่อนุญาตให้เริ่ม training/inference ใหม่จากการแก้เอกสารนี้

# Current future scope — three active color candidates

Authoritative active roster: [registry/ACTIVE_CANDIDATES.json](registry/ACTIVE_CANDIDATES.json). Retain M1/M4/T4_MLP_62_64_32_12_v1 only; M2/M3/M5/prototype_rules_v2 are excluded from future rounds with no automatic reserve/ablation status. See [full Thai rationale](reports/SELECTED_COLOR_METHOD_TH.md#ชุด-candidate-ปัจจุบัน-เหลือ-3-วิธีสำหรับงานต่อ). The selected research configuration remains MLP; category-contract readiness is required before downstream integration. A future executable evaluation must declare this active membership in a fresh scoped protocol; the frozen seven-method runner below is for historical reproduction only. No new fit/inference/benchmark is launched by this decision.

## Historical completed plan and selection records

# Observed garment color — current comparison plan

Current authoritative protocol: [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) / [COLOR_METHOD_COMPARISON.json](configs/COLOR_METHOD_COMPARISON.json). Current state: [STUDY_STATE.json](STUDY_STATE.json). Start README → PLAN → protocol → current report.

The completed [T4 pilot](reports/T4_COLOR_PILOT_TH.md) and its unchanged [protocol](configs/T4_COLOR_PILOT_PROTOCOL.json) are parent evidence. The user now authorizes comparing each selected technique in the style of the YOLO study, then committing/pushing the deliverables.

1. **Definition/freeze:** reuse accepted exact300train/50calibration/100Validation images and1648/370/614 garment regions. Pin seven configurations M1–M5/rules/MLP, shared inputs, metrics, thresholds and source bindings before new scores. Independent CPU acceptance covers class-column alignment, actual ensemble blend, descriptor shape and calibration ties. No new experiment data or parsing calls.
2. **Execution:** one bounded CPU fit of M2–M5 and evaluation M1–M5; reuse two accepted pilot observations. Export actual ensemble artifact, fit evidence and per-region predictions. Readback verification and exact membership reconciliation; stop on errors, retain history. CPU2threads/4GiB boundary RSS guard/50GiBfree/2h; no GPU work beyond the already completed T4 MLP.
3. **Closure:** compute canonical tables, per-color/category breakdowns and source/artifact manifest. Identify descriptive strict-accuracy/macroF1 leaders independently. Reports explain method/category-conditioning differences, dataset exclusions/rare classes and lack of CCTV/end-to-end/deployment evidence. No speed/VRAM ranking.
4. **Git handoff:** public source/config/compact tables/docs only; data, trained weights, detailed logs and CCTV assets stay outside Git. Use working branch and draft PR; no main merge or historical rewrite. Check staged scope, remote commit and anonymous report access.

Finish when all seven methods account for exact614 validation regions, reused results agree with parent evidence, actual exported ensemble reloads with the same predictions, and report/tables/links/Git are consistent. Accuracy is an experimental result, not a technical acceptance threshold. No automatic model replacement or additional full benchmark follows this work unit.

## Current closure

COMPLETE: all seven configurations account for exact614 validation regions. Actual input450images processed; contributing images294train/49calibration/97validation because some selected images have no eligible garments. New M1–M5 execution completed; accepted rules/MLP unchanged. Four focused CPU contracts, model reload, independent arithmetic and source/parent bindings pass. See [REPORT.md](REPORT.md) for results, diagnostics and separate accuracy/macroF1 leaders. Current work unit ends with Git publication; no automatic extra evaluation/default-model replacement.

## Selected method — user-requested decision

User asks for one best method and paper-style documentation. Selected **T4_MLP_62_64_32_12_v1** for the next phase, using the previously declared primary strict accuracy:422/614=68.73%. Selection does not change metrics, mapping, model weights, default API or frozen protocol. M4 remains the macroF1 leader, recorded as a secondary trade-off rather than a second selected method. See [selected-method report](reports/SELECTED_COLOR_METHOD_TH.md) and [decision](registry/SELECTED_METHOD.json). No new training/inference/testing was needed for this metadata/documentation work unit.
