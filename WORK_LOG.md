# Work log

## 2026-12-01 — Publish accepted branch on main via PR 3

Corrected CI passes on the two jobs for head849bd2b. The fresh runner executes
30 tests: 29 passed and one optional PyTorch artifact test skipped; the same case
passes in the existing local environment (30/30 CPU tests passed, no skips).
Retargeted the existing comparison PR to main, marked it ready and merged normally
atb64bef6590038557bed9979b47dddcc3e3004911. No force-push, squash or history rewrite.
Original branches, failed CI runs and frozen evidence remain available.

Aligned the local main ref only after proving its tree equals the current accepted
worktree, then switched branches without replacing live color source. Updated the
publication index and current links. No shared-environment installation, application
restart, new dataset inference, training or internship report changes.

## 2026-12-01 — Finish non-report publication and repair CI dependencies

The user requested the remaining non-report work, including publication on main.
Reviewed the complete existing comparison branch against the old main: 87 changed
paths, 26 JSON files parsed and no model weights/private CCTV assets in the publish
set. Existing accepted runtime/scientific changes are preserved, not recomputed.

Local CPU suite passes all 30 tests in 3.104s with CUDA_VISIBLE_DEVICES empty.
GitHub CI exposed two undeclared test dependencies: Pillow for pilot helpers and
httpx2 for current Starlette TestClient. Added these and the supported legacy httpx
range to the development extra; no packages installed into the shared environments.
The original CI failures remain in GitHub history. Publication uses the existing
PR with main as its base, after corrected checks pass. No internship Word/PDF,
report-source Markdown/figures, new dataset inference, training or service restart.

## 2026-12-01 — Current M4 website documentation and state index

Reviewed website implementation at7871d67, existing M4 deployment evidence and
the accepted color-methods-20261101 metrics. Added an M4 integration guide and
current-context notices to existing study pages. README now distinguishes the
website M4, original MLP research selection and standalone library rules default.
STUDY_STATE gains website_integration without changing selected_method, active
candidates, canonical statistics, source, protocols, model artifacts or predictions.
No research-generator rerun, inference, training, install or service restart.
Validation uses existing numbers/bindings, local links, JSON, protected-file hashes
and scoped Git diffs. The cross-repository review checked 300 resolving local
Markdown targets and unchanged hashes for 227 protected non-document tracked files.
Existing study-state fields, original registries and Postman request behavior are
preserved. No added credential/private CCTV identifier was found in the scoped diff.
Work remains on the existing comparison branch; no main merge.

## 2026-11-01T02:54:06.656155+07:00 — color source/evidence review and contract repair

Basea7a80bc/maincleaninitial,remoteverifiedfolklazy/Garment-Color-Extractor(public). Inspectedalllibrary/API/CLI/examples/tests/benchmarkfilesandactuallegacycolorresearch/ingestion/evalreferences. Foundshippedrules≠trainedM5,unboundbenchmark/timingclaims,CCTV M4/M5aliases/automaticlabelprovenance. PreservedrawbenchmarkJSON/LICENSE/originalCCTVartifacts; addedhistoricalsnapshots/hashindex/sanitized287of290ruleagreementaudit(notaccuracy). Implementedprototype_rules_v2/binaryinputcontract/observedpalette/null/pixelmassscore/card/API/packagingcorrections; rewrittenREADME/protocol-evidencelimits. ExistingCPUenvironmentreused,baseline11andfinalcleansource22testsPASS,actualAPI/wheel/CLI/examples/visualsyntheticcardPASS. Noinference/training/GPUbenchmark/install/GTmutation. Nextcommitworkingbranch/push/draftPRwithoutmergingmain,thenverifyremote/reportlinks.

## 2026-10-31T20:04:35.707040+00:00 UTC — T4 pilot design/readiness

UserexplicitlyauthorizesnewroughbutstandardredesignandtestonT4. Newbranchfeat/t4-color-pilotfromreviewd642ddd. GPU0T4empty/free14912MiB/noactivecolorjob. Existing.venvhascompatibletorch/CUDA/sklearn;noinstall. ReadactualCCIHPREADME/nativeGT;freeze300train50calibration100ValidationSHA/RGB-dedupmembershipbeforecurrentpilot. RegioncolorGTindependentdatasetlabels,fullmaskinputnotcolor-filtered. New62DMLPtrain-onlyscaler40epochs/calibrationcheckpointselection,defaultlibraryunchanged. CPU4independenteligibility/metrics/membership/artifactcasesPASS(noGPUyet). Preparedfreshoutputs/t4-pilot-20261101/CONFIGevidence. Nextprelaunchcommit/pushthenonescopedT4trainingattempt,exportvalidationreportandprivateCCTV12qualitativecheck.

## 2026-11-01T03:07:22.540243+07:00 — T4 pilot closure

ActualT4MLP40epochs/calibrationselection/exportcomplete; train300/cal50/val100sourcebound. Baselineaccuracy58.31%,MLP68.73%; noVALtuning/defaultAPIchange. CPUreloadlabelsidenticaltoGPUallregions,softmaxallclose; exactsavedconfusionarithmetic/source/artifactchecksPASS. SavedM2FPCCTV12qualitativeonly,noindependentcolorGTaccuracy. No parserinference/downloads/GTmutation. STATEGPUcallcounterunuseddisclosedandderivedtrainingbatchaccountingrecorded. Nextpublishcompactevidenceonlyandhandoff,dontautomaticallyexpand.

## 2026-10-31T20:23:19.286812+00:00 UTC — seven-method definition/readiness

User asks to test selected techniques and deliver a YOLO-style Git-published comparison. Read actual YOLO Master/tier protocol/reports/schema read-only. Inspected legacy M1–M5 source: real supervised ensemble exists there, while CCTV wrapper aliases M4/M5 to M3. Adapt first-party algorithms explicitly; no historical result substitution. Fixed unchanged parent membership/eligibility/erosion, seven configurations and614Validation regions. New M1–M5 use train/calibration separation; T4 MLP/rules reused without refit. Four new independent CPU contracts pass after initializing calibration evidence in the standalone suite. Freeze sources/parent hashes before fitting. No parsing inference, GPU calls, dataset changes, installs or downloads. Next: prelaunch commit/push, one bounded fit/evaluation, canonical report and verification.

## 2026-10-31T20:30:30.153347+00:00 UTC — comparison execution/closure

Run color-methods-20261101 launched from6dc209b in detached PID1230120/session1230120; observed PPID1 and successful new feature progress after launcher exited. CPU M2/M3/M4/M5 fit once, M1–M5 evaluated614regions; rules/T4MLP reused exact parent predictions. COMPLETE7/7, failed/missing/invalid0. Real M5 Upper/Lower heads each HGB180iterations+ET250trees,96D; artifact11,298,309bytes, SHAa5e6010341dc21d1a3706e96ae4f8325da8c4ea4626fc1db6e88b0dfd688f809. Export/reload labels agree for all614. All2632descriptors finite/palette mass valid;41 scipy empty-cluster warnings retained, no retry/fallback. Execution235.1s/peakRSS950.7MiB are process diagnostics, no speed ranking.

Independent Counter arithmetic, per-category reconciliation, source/parent hash preservation pass. Reporter initially assumed100contributingValidationimages; evidence shows100selected but97contributing (train294/300,cal49/50). Corrected report accounting only, no data/GT/fitting/inference rerun. Primary accuracyMLP68.73%; macroF1M4 58.07%; M5accuracy66.29%. FourfocusednewCPUcasespass; no fullsuite/parsing/CCTV/newGPU work or installs/downloads. Publishedreport/Thai summaries/schema/data terms/table/plots follow actual YOLO templates, with inappropriate AP/sequence/timing rankings omitted. Next: clean-checkout focused verification, staged data/secrets/link checks, commit/push/draftPR and anonymous access verification; preserve native/legacy artifacts.

## 2026-10-31T20:32:20.717600+00:00 UTC — clean-checkout/publication checks

Clean index-snapshot checkout passed all4focused CPU cases and default/research source imports; no full suite or model rerun. Algorithm source remains frozen6dc209b. Reviewed27staged files: no dataset/checkpoint/binaryCCTV/image assets/symlinks/oversize>1MiB/credential patterns. Checked64local document targets with0missing. Vieweddata-free comparison plot; normalizedSVG whitespace without altering values. Manifest publicevidencehashes reconcile. Publication evidence records the tested tree separately from the eventual result commit. All7methods complete, resource process exited normally. Next: push closure commit, open stacked draftPR against feat/t4-color-pilot, verify remoteHEAD and anonymousREADME/report/table bytes.

## 2026-10-31T20:46:16.797866+00:00 UTC — select one color method and document as technical paper

User explicitly requests one best method and paper-style details. Read current HEAD1ad08db/clean feat/color-method-comparison, frozen primary rule and canonical seven-method results. Selected T4_MLP_62_64_32_12_v1 for next phase by highest predeclared strict accuracy422/614=68.73%; M4macroF1advantage preserved. No new weighted score or VAL-based settings change. Inspected accepted checkpoint onCPU: SHA matches parent manifest, six FP32weight/bias tensors total6,508parameters,62→64→32→12/class1–12. Original40epochhistory selects28at minimumcalibrationCE1.0702204704; exported source-bound loss table/figure without training/model forward.

Created selected-method technical report covering abstract/method/features/equations/architecture/training/data/metrics/class/categoryresults/selectionlimits/reproduction. Linked canonical results rather than overwriting comparison/history. Read primary AdamWpaper and officialMiniBatchKMeansdocs for bounded references; CCIHPcitation comes from inspected releaseREADME, publisherfulltext inaccessible. Created machine-readable selection/evidence; API staysrules, no downloads/inference/GPUcalls/GTorweightmutations. Next: targeted numeric/metadata/link/diff checks, commit/push this documentation work unit on existing PRbranch, verify remote and anonymous report access.

Verification closure 2026-10-31T20:47:38.882928+00:00 UTC: selected method matches full-precision primary leader; checkpoint tensor count6,508 and minimumcalibrationepoch28 confirmed; all12printedclassrows agree with canonical CSV. Checked93localdocumenttargets/0missing and source/result hashes unchanged. Viewed recorded loss plot. Documentation/metadata only; no new model forward or fullsuite rerun. Stage/publication scope excludes trainedweights/datasets/CCTV assets.

## 2026-10-31T20:57:57.517834+00:00 UTC — README selected-method presentation

User clarified that “main section” means the repository README, not moving folders/code. This clarification supersedes the initially considered filesystem/main-merge work. Reorganized README around selected MLP description, architecture, explicit learned checkpoint quickstart and contracts. Comparison/benchmark evidence, CPU tests and legacy rule API are separate collapsible sections. Retained disclosure of M4macroF1advantage and unverified CCTV/rare-class limits. No files moved, no source/config/model change, and no PR merge or new experiment.

Checked 37 local targets, balanced details, snippet syntax and selected-record SHA/numbers. Existing remoteCI was inspected during initial merge feasibility review and showed missingPillow/httpx2testdependencies; documented the test prerequisites but did not change packages/workflows or claim CI passes in this README-only unit. No installs/fullsuite/inference/training. Next: commit/push README/navigation log update on current working branch, verify remote and anonymous README.

## 2026-10-31T21:01:51.903121+00:00 UTC — inspect and restore non-README presentation metadata

User asks to check every added file/folder from the misunderstood reorganization, beyond Git-tracked changes. Read-only scan covered187files/33directories in the color repository, including95ignored/untracked local artifact/build/cache files, excluding only.gitinternals. Against pre-misunderstanding323b136, no newly created project directories or added files were found; onlyREADME/STUDY_STATE/WORK_LOGchanged. Plannedresearch/,METHOD.md,docs/BASELINE_RULES.md anddocs/REPOSITORY_LAYOUT.md were never created. SharedHuman-Body-Extractiontop-levelentries were unchanged in this interval. Gitdiff confirms no source/config/test/result/registry changes or renames; PR1–3remainopen/draft/unmerged; remotemainstill a7a80bc.

RestoredSTUDY_STATE.json byte-for-bytefrom323b136, removing the unneeded readme_layout field and its timestamp changes. Retain the intended README presentation and append-only audit history. The five files introduced by323b136(registry/SELECTED_METHOD.json,the selected-methodpaper,andselectionevidence/history/plot) predate the misunderstanding and were authorized by the request to select one method and write paper-style details; preserved. Existing ignoredpilot/comparisonartifactsalso preserved. No deletions/moves, installs, inference or tests. Next: commit/push this narrow metadata restoration and verify remote; relative to323b136onlyREADMEandWORK_LOGshoulddiffer.

## 2026-11-04T10:11:40+07:00 (Asia/Bangkok) — COLOR_ACTIVE_CANDIDATES_20261104

User explicitly asks to remove candidates from future work, agent-select3–4 relevant methods and explain exclusions. Selected3active:M1/M4/T4_MLP_62_64_32_12_v1; excludedM2/M3/M5/prototype_rules_v2 with no reserves or automatic ablation/re-entry. Read README→COLOR_REVIEW→EVIDENCE_INDEX→CHANGELOG, frozen protocol/source/lineage/614-region canonical METHOD_RESULTS and PER_CATEGORY. New authoritative registry ACTIVE_CANDIDATES.json records exact IDs, full-precision previous metrics and reason codes. Keep HSV rule baseline, learned LAB prototypes and neural classifier. Disclose M5Coat leader107/139 lost from future roster; do not claim timing superiority. M3 remains shared implementation dependency for M4, not an active method. RulesAPI compatibility retained. MLP native5/7/9/12 contract still needed for Sapiens coarse inputs.

Update existing README/PLAN/REPORT/selected-method report/STUDY_STATE; historical7methodconfig/results/weights/SELECTED_METHOD decision immutable. Historical runner not a future active queue. Decision made after seeing prior results, not preregistered; previousselectedMLP unchanged. No source/API/app/weight/config/GT changes, deletions, training, inference or newbenchmark. Verification: active/excluded disjoint and exact prior7coverage, full-precision ratios and exclusions consistent with canonical CSV,9protected hashes unchanged, docs/registry links and JSON pass. Existing branch/PRworkflow; commit/push related7files and verify remote, no merge. Next: future work uses accepted3candidate roster with separately scoped execution/readiness.
