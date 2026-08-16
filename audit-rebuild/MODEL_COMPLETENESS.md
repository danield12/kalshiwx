# Model completeness audit

## Answer

**No: the bot is not fully built using the repository's proposed trained-model
stack.** The repository contains substantial, testable research architecture,
but the supplied archive contains no training data, fitted XGBoost models, CNN
checkpoints, stacking weights, fitted probability calibrators, or immutable
deployment bundle. The active paper process instead uses the small
`noaa_nbm_qmd_percentiles_v1_uncalibrated` baseline and labels it as such.

That baseline is useful for testing timing, market discovery, accounting, and
operational safety. It is not a substitute for the intended weather ensemble +
XGBoost + spatial CNN + stacking + calibration model described in the README.

At the time of this audit:

- the original ZIP had 150 source/documentation/test files and no `data/` or
  `artifacts/` payloads;
- the working tree had no `.pt`, `.pth`, `.joblib`, or `.pkl` model artifact;
- `artifacts/experiment-readiness.json` reported `ready: false`, zero of 160
  required prediction files checked, zero microstructure lanes checked, and
  missing quote, fee, model, and settlement inputs; and
- the only quantitative forecast artifact was the bounded seven-day NBM replay,
  which is negative and must not be used for model fitting or Kelly tuning.

Code volume and passing unit tests establish that many transformations can run.
They do not establish fitted parameters, calibration, or an economic edge.

## Completeness matrix

| Component or model idea | What exists | Current status | What prevents genuine deployment |
|---|---|---|---|
| Current Kalshi weather-series identity | Reviewed series registry plus title/kind/location validation | **Paper-deployable** | Unknown ticker migrations intentionally fail closed |
| Settlement labels | NWS/TWC provider-versioned audit and immutable first-official TWC capture | **Paper-deployable for new labels** | A complete historical, checksummed label archive for every training lane is not present |
| Fixed decision timing | Separate 02Z low and 14Z high lanes; forecast and quote receipt cutoffs | **Paper-deployable** | None for the current shadow baseline; every future feature source must pass the same cutoff |
| NBM QMD percentile distribution | Five NOAA percentiles converted to an integer-temperature PMF with provenance | **Paper-deployable shadow baseline** | It is explicitly uncalibrated; the bounded replay found overconfident tails and negative P&L |
| Append-only wallet, settlement, and risk accounting | Persistent SQLite events, realized equity, full binary-Kelly target, hard downstream caps | **Paper-deployable** | A correct wager engine cannot create forecast edge; real orders are intentionally absent |
| BUFKIT + settlement-station ASOS backbone | Download, parse, alignment, completeness, and feature code | **Implemented research machinery** | No complete historical archive or materialized 40-lane dataset was supplied |
| NBM/HRRR-snow/NDFD/GOES spatial blocks | Backfill, masks, patch extraction, storage, and provenance code | **Implemented research machinery** | Required raw data and prepared patch stores are absent; optional-source historical coverage must be measured rather than assumed |
| Station guidance, LMP, nearby ASOS, seasonality | Acquisition and mask-aware feature code | **Implemented research machinery** | No frozen feature-schema artifact or fitted-data inventory exists |
| Per-lane XGBoost | Chronological trainer and prediction-file contracts | **Architecture only** | No fitted model for any of 40 site/lane combinations and no out-of-fold predictions |
| Pooled and city multi-patch CNNs | PyTorch architectures, normalization, training, selection, and final-refit code | **Architecture only** | No pooled selection, city selection, checkpoint, normalization artifact, or final refit; PyTorch/Zarr training dependencies are not installed in the current runtime |
| Nonnegative predictor stack | Weight fitting and component/date identity validation | **Architecture only** | No stack weights or complete component predictions exist |
| Temperature probability calibration | Gaussian, learned-sigma, empirical, quantile-XGBoost, and discrete-XGBoost implementations | **Architecture only** | No selected method, fitted calibrator, lane coverage, serialized artifact, or untouched calibration evidence exists |
| Market normalization/correction/confidence penalty | Research implementations for model/market blending, disagreement penalties, and edge selection | **Research only** | Reported 2025–2026 variants were inspected post hoc; no frozen pre-period policy may be inferred from them |
| Historical executable-price evaluation | Quote, trade, candlestick, fee, liquidity, and settlement-audit code | **Architecture only in this checkout** | Readiness is false: required quote/microstructure/fee/audit inputs are missing |
| Frozen end-to-end inference service | A new checksum/schema/calibration bundle-verification contract | **Contract only** | There is no genuine model bundle and no adapter assembling live point-in-time tensors for the XGBoost/CNN stack |
| Authenticated execution | None in the repaired path | **Intentionally absent** | Would require a separate review only after prospective evidence; this audit authorizes no live orders |

## What is contaminated and what is not

The chronological split helpers and new prospective collectors are reasonable
building blocks. They are not themselves leakage-contaminated. The following
*evidence and selections* cannot be promoted to a production claim:

- legacy predictions made with models trained on the full period being scored;
- retrospective selection of the best intraday snapshot;
- synthetic model-derived market prices in place of executable asks;
- strategy and disagreement-penalty comparisons on the already-inspected
  2025–2026 period;
- broken legacy equity/settlement accounting; and
- the August 6–12 NBM replay as a fitting, calibration, or Kelly-selection set.

The bounded NBM replay is useful negative evidence because it preserves fixed
02Z/14Z quote times. Its seven days are far too small for fitting or validating
tail probabilities, and literal full Kelly lost the simulated wallet. No model
checkpoint or risk multiplier should be selected from those outcomes.

## Model-bundle promotion contract

`kalshiwx.model_bundle.load_model_bundle` now defines a paper-only promotion
boundary. It verifies all bytes before framework-specific code may deserialize
a model. A valid bundle must provide:

- the exact `kalshiwx_prospective_model_bundle_v1` schema and
  `prospective_paper_only` mode;
- a checksum-verified feature-schema JSON whose internal identity matches the
  manifest;
- explicit site/high-low lane coverage;
- an XGBoost checkpoint, CNN checkpoint, stack weights, and probability
  calibrator referenced for every declared lane;
- a checksum-verified frozen decision-policy artifact;
- SHA-256 and exact byte count for every artifact, with no path traversal,
  duplicate, missing, or unreferenced file;
- per-lane calibration method, fit dates, sample counts, out-of-fold sample
  counts, temperature log loss, temperature CRPS, and market Brier score; and
- an ordering in which artifact fitting and policy selection both finish before
  frozen evaluation, which finishes before the prospective start date.

Unknown fields and schema versions fail closed. A feature-schema mismatch,
missing lane calibration, invalid chronology, symlink escape, changed byte
count, or changed checksum also fails closed. The loader deliberately does not
call `torch.load` or `joblib.load`; checksum verification is not a reason to
deserialize artifacts from an untrusted producer.

No valid model bundle is being fabricated from the supplied code or the
seven-day replay.

## Minimum path to the intended genuine model

1. **Freeze the research protocol.** Declare the 40 site/high-low lanes, source
   versions, local-date semantics, 02Z/14Z cutoffs, quote rules, fees, and
   settlement transition. Give the experiment a new identity whenever these
   change.
2. **Build the actual point-in-time corpus.** Complete the weather archives,
   first-final settlement labels, decision-time quotes, fee histories, and
   microstructure indexes. Every asset needs upstream availability, local
   receipt, byte count, and checksum. Late data must be masked.
3. **Materialize and verify all 40 training lanes.** Persist the exact feature
   schema and normalizations. `check_training_readiness.py` and
   `check_experiment_readiness.py` must both pass with complete coverage, not a
   single-city subset.
4. **Train only chronological folds.** Use the proposed 2022, 2023, and 2024
   walk-forward folds to choose the target transform and CNN/XGBoost
   hyperparameters. Generate genuine out-of-fold predictions for every lane.
5. **Fit and test distributions, not only point forecasts.** Select and fit the
   calibrator from predeclared earlier folds. Compare temperature CRPS/log loss
   and contract Brier/log score against NBM and normalized-market baselines.
   Reject tail probabilities that are not calibrated.
6. **Freeze stacking and the decision rule before evaluation.** Learn
   nonnegative stack weights and select disagreement penalty, minimum after-cost
   edge, liquidity rule, and sizing policy without reading the next evaluation
   period. Because 2025–2026 has already been inspected, do not relabel it as a
   new blind test.
7. **Refit and package.** Refit only according to the frozen protocol, write
   every feature schema, normalization, XGBoost/CNN checkpoint, stacking file,
   fitted calibrator, and policy file, then create a complete checksummed model
   bundle that passes `load_model_bundle` for the required lanes.
8. **Add the actual inference adapter.** Assemble the same point-in-time tensor
   schema used in training, verify all source receipt times, load the verified
   bundle, produce a normalized integer-temperature PMF, and append predictions
   before labels or settlements are known. A source or schema mismatch skips the
   lane.
9. **Start a new immutable prospective paper wallet.** The bundle, thresholds,
   and sizing policy stay frozen for at least 60 days and 100 resolved bets.
   Judge after-cost P&L, calibration, closing-line value, city/lane
   concentration, drawdown, and worse-fill stress. Do not use those outcomes to
   tune the same experiment in place.
10. **Keep live execution separate.** Only a passing, independently reviewed
    paper bundle could be considered for a one-contract canary. The current
    repository contains no evidence supporting aggressive live Kelly sizing.

Until steps 1–9 are complete, the honest description is: **a robust paper
trading shell around an uncalibrated baseline, plus an extensive but untrained
model research pipeline.**
