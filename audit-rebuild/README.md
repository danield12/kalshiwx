# KalshiWx

KalshiWx is a research system for Kalshi daily high- and low-temperature
markets. It preserves point-in-time weather and market data, learns calibrated
temperature distributions, compares them with executable market prices, and
tests whether the remaining edge survives uncertainty, fees, slippage, and
portfolio limits.

The system currently performs historical research and simulation. It does not
submit live orders.

The supplied strategy's historical profitability is not deployment evidence.
See [STRATEGY_AUDIT.md](STRATEGY_AUDIT.md) for the leakage/accounting findings,
the [model completeness audit](MODEL_COMPLETENESS.md) for the exact boundary
between implemented research code and missing trained artifacts,
the [bounded fixed-time replay](artifacts/nbm_qmd_recent/REPORT.md) for the
negative full-Kelly baseline result, and [PAPER_TRADING.md](PAPER_TRADING.md)
for the repaired prospective wallet.

For a bounded prospective test, the repository includes a separate
[paper-only, append-only ledger](PAPER_TRADING.md). It accepts normalized
quote/model snapshots, applies a $20-scale risk policy, and has no network or
order-submission code.

## System overview

```text
weather forecasts + observations + settlement labels + market history
                              ↓
                  cutoff-safe training samples
                              ↓
          weather baseline + XGBoost + spatial CNNs
                              ↓
              calibrated temperature distribution
                              ↓
             mutually exclusive contract probabilities
                              ↓
       market comparison - uncertainty - execution costs
                              ↓
                 skip or simulate a bounded bet
```

| Stage | Purpose | Main output |
|---|---|---|
| **Data** | Reconstruct exactly what weather and market information was available at the decision cutoff | Auditable source archives and aligned high/low training lanes |
| **Predictors** | Correct the numerical-weather baseline using tabular and spatial models | Temperature means, predictive uncertainty, and frozen model checkpoints |
| **Confidence** | Convert temperature forecasts into calibrated contract probabilities and penalize disagreement | Conservative probability estimates and validation-selected rules |
| **Bet** | Compare conservative probability with the full cost of an executable position | Simulated trades, capital usage, P&L, ROI, and drawdown |

## Prediction target and timing

Before 2026-08-14, the target is the integer high or low published in the final
NWS daily climate report used by Kalshi settlement. Beginning 2026-08-14,
Kalshi's domestic daily-temperature metadata names The Weather Company as the
settlement source. The prospective collector therefore versions labels by
target date and preserves the first locally observed official TWC value.
Preliminary values are never labels. Surface observations remain predictors,
not replacement labels, and local climate dates are never reconstructed by
grouping observations at UTC midnight.

High and low markets are separate modeling lanes because every input must be
frozen at a different decision cutoff. Their fixed temporal backbone is:

| Target | Core BUFKIT cycles | Settlement-station ASOS window | Decision cutoff |
|---|---|---|---|
| High | 06Z GFS, 09Z RAP, 12Z HRRR | 06Z–13Z | 14Z |
| Low | Prior-day 18Z GFS, prior-day 21Z RAP, target-day 00Z HRRR | Prior-day 18Z–target-day 01Z | 02Z |

That table is the alignment backbone, not the complete predictor inventory.
Each lane also uses every available source below that passes its own
point-in-time availability check:

| Source family | High lane | Low lane |
|---|---|---|
| NBM grid patches | 12Z cycle | 00Z cycle |
| HRRR snow patches | 12Z cycle, available by 13:45Z policy | 00Z cycle, available by 01:45Z policy |
| NBM station guidance | 12Z and 13Z products | 00Z and 01Z products |
| LMP station guidance | 12:30Z and 13:30Z products | 01:30Z product |
| GOES | Scans across 06Z–14Z | Scans across prior-day 18Z–02Z |
| NDFD | Latest maximum-temperature guidance issued by 14Z | Latest minimum-temperature guidance issued by 02Z |
| Nearby ASOS/METAR | Reports available before 14Z | Reports available before 02Z |

Static location and solar/seasonal features are added separately. A source
that did not exist historically, arrived after the cutoff, or is incomplete is
masked rather than silently replaced with later information.

Every BUFKIT run retains lead 0 through 24, all supplied vertical levels, raw
state variables, and the corresponding surface forecast sequence. Data is
selected by explicit initialization, valid time, and lead hour rather than by
ambiguous timestep position.

## Data sources

### Settlement and observations

- **NWS CLI climate reports:** final integer daily maximum/minimum, occurrence
  time, product identity, and source link. New Orleans history is joined across
  `CLINEW` through 2022-09-30 and `CLIMSY` afterward.
- **The Weather Company Kalshi reports:** append-only raw response, checksum,
  local receipt time, status, and immutable first-official high/low for target
  dates on and after the 2026-08-14 provider transition.
- **ASOS/METAR:** settlement-station temperatures for the decision-time
  observation sequence and nearby-station observations for spatial temperature,
  dew-point, wind, pressure, and recent-trend features.
- **Station metadata:** identifier history, coordinates, elevation, and network
  membership used to keep station transitions explicit.

### Numerical weather prediction

- **GFS, RAP, and HRRR BUFKIT:** point profiles and surface time series forming
  the common temporal backbone.
- **NBM grids:** fine and context patches for core surface fields plus available
  apparent temperature, precipitation probability, solar radiation, mixing
  height, multilayer clouds, precipitable water, and snow depth.
- **NBM station guidance:** every numeric and categorical field available from
  the retained NBH/NBS/NBE/NBX/NBP products.
- **HRRR snow depth:** point-in-time analysis and forecast patches spanning the
  full training era, with a conservative initialization-plus-105-minute
  availability policy.
- **NDFD:** the latest maximum- or minimum-temperature guidance issued before
  the lane cutoff.
- **GOES:** cloud-mask and related satellite patches across operational
  satellite transitions, with unavailable historical channels left masked.
- **LMP guidance:** station-level forecast elements from the archived bulletin
  products.

Fine patches preserve local gradients and boundaries near the settlement site;
larger context patches preserve the synoptic environment. Products that do not
exist in an older era remain explicitly masked instead of shortening the common
training period or inventing values.

### Kalshi market data

- Series and event metadata, including legacy and replacement tickers.
- Finalized decision-time quote curves for every temperature bucket.
- One-minute YES/NO bid and ask candles, volume, open interest, and public
  trades around the decision time.
- Separate open-to-close market histories for exit-policy research.
- Historical fee schedules and series-specific fee changes.
- Final Kalshi settlement results, which take precedence over a conflicting
  local reconstruction in P&L calculations.

The backtest assumes only one-contract taker liquidity by default. Historical
top-of-book candles cannot establish available depth, maker queue position, or
whether a larger order would have filled.

Primary upstream references:

- [Kalshi public Series API](https://docs.kalshi.com/api-reference/market/get-series-list)
- [Kalshi historical candlesticks](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)
- [Kalshi historical trades](https://docs.kalshi.com/api-reference/historical/get-historical-trades)
- [NOAA Aviation Weather Center station metadata](https://aviationweather.gov/data/api/)
- [IEM parsed NWS CLI archive](https://mesonet.agron.iastate.edu/nws/clitable.php)
- [IEM ASOS/METAR archive](https://mesonet.agron.iastate.edu/request/download.phtml)
- [IEM BUFKIT archive](https://mtarchive.geol.iastate.edu/)
- [NOAA NBM archive](https://registry.opendata.aws/noaa-nbm/)
- [NOAA HRRR archive](https://registry.opendata.aws/noaa-hrrr-pds/)
- [NOAA GOES archive](https://registry.opendata.aws/noaa-goes/)
- [NOAA NDFD archive](https://registry.opendata.aws/noaa-ndfd/)

## Provenance and completeness

Every downloaded asset records its source, checksum, byte count, upstream time
when trustworthy, local ingestion time, and the availability time used for
historical replay. Files are written atomically, verified before temporary GRIB
or CSV inputs are deleted, and checkpointed so interrupted backfills can resume.

A core station/date is complete only when it has:

- numeric final CLI high and low labels;
- all requested GFS, RAP, and HRRR initializations;
- exactly 25 hourly profiles and surface forecasts per run;
- non-empty vertical profiles; and
- numeric ASOS temperatures through both observation windows.

Each station/date receives an explicit `OK` or `MISSING_DATA` state with a
failure reason. Training one shared model across locations uses the synchronized
date intersection. Optional newer products are governed by masks rather than by
discarding otherwise valid older samples.

BUFKIT is a point archive rather than the original model grid. The exact station
file is used when available; otherwise the archive stores the actual nearby
sounding coordinates and distance. Central Park, for example, uses the verified
nearby KLGA BUFKIT point while retaining KNYC as the observation and settlement
station.

## Feature construction

Each sample contains three complementary representations.

### Temporal base sequence

The base sequence aligns point profiles, surface forecasts, settlement-station
observations, nearby-station innovations, station guidance, valid-time features,
and missingness indicators on one common UTC axis. Vertical variables are
aligned by variable name and pressure/height coordinate so model upgrades do
not silently reorder inputs.

### Spatial patch blocks

Each NBM, HRRR-snow, NDFD, and GOES family is an independent fine/context block.
XGBoost receives deterministic mask-aware summaries such as center value,
distribution, gradients, and directional structure. CNNs receive the packed
spatiotemporal tensors and their masks directly.

Patch values are stored as compressed `int16` arrays with channel-specific scale
and offset metadata. Training can stage them into fingerprinted sample-major
memory maps, allowing worker processes to batch physical reads without
duplicating the full archive in RAM.

### Static and seasonal context

Location identity, latitude, longitude, elevation, target kind, and solar/cyclic
seasonality allow shared models to represent stable geographical and annual
differences without treating site identity as weather evidence.

## Predictor system

### Numerical-weather baseline

The ensemble mean is both a benchmark and a predictor. Residual-target models
learn a correction to it; absolute-target models learn the final temperature
directly.

### Per-lane XGBoost

One XGBoost model is trained for each site/high-low lane from the temporal base
features and deterministic summaries of every usable patch block. Absolute and
residual target versions are retained as controlled comparisons.

### Pooled CNN selection

Two site-aware pooled CNN families share temporal and spatial encoders across
all 20 locations while keeping high and low as separate models. A location
embedding represents stable site differences. Pre-2025 folds compare absolute
temperature with baseline residual targeting; sample-weighted validation RMSE
selects one transform for the subsequent city models.

### City CNNs and final refit

After transform selection, each site/high-low lane trains its own multi-patch
CNN. The network has a temporal encoder, one masked 3-D encoder per spatial
block, a fusion head, and outputs both a mean and scale for a Gaussian
temperature distribution.

Model configuration is selected from the 2022–2024 walk-forward folds. The
chosen configuration and a fixed epoch count are frozen, then refit on all
eligible rows through 2024 without reading later labels for early stopping.

### Predictor stack

The raw weather ensemble, per-lane XGBoost, and city CNN are combined with
nonnegative lane-specific weights. The stack verifies identical dates, labels,
and weather baselines across component roots and writes a manifest containing
the selected transform, model files, weights, metrics, and prediction inventory.

## Chronological evaluation

Time periods have deliberately different roles:

| Period | Role |
|---|---|
| Through 2021 → 2022 | First weather validation fold and early stack information |
| Through 2022 → 2023 | Second weather fold and probability calibration |
| Through 2023 → 2024 | Third weather fold and strategy/threshold selection |
| Through 2024 → 2025+ | Frozen final-model historical evaluation |

The market research has already inspected 2025–2026 in several exploratory
studies. It is therefore useful historical evidence, but it is no longer a
pristine blind test for newly invented trading rules. A prospective simulated
wallet period is required before deployment claims are credible.

## Confidence and market comparison

Point temperatures are converted into integer-temperature probability mass and
then into the mutually exclusive Kalshi buckets. Calibration options include
Gaussian residuals, conditional empirical distributions, quantile models,
discrete residual models, and learned CNN scale correction.

The complete market curve is normalized before comparison. Research variants
can blend or shrink model probability toward the market, learn a market-error
correction, and apply broad regimes such as tail/central contracts, forecast
uncertainty, or model disagreement.

For the saved completed-component analysis, three predictors contribute a
calibrated probability for the same contract: the absolute-target CNN, the
residual-target CNN, and the selected XGBoost model. The core confidence rule
has three steps.

First, average the component probabilities. Then measure their disagreement
with the population standard deviation. Finally, subtract a multiple of that
disagreement from the average:

$$
\bar p_c = \frac{1}{K}\sum_{i=1}^{K}p_{ic},
\qquad
s_c = \sqrt{\frac{1}{K}\sum_{i=1}^{K}(p_{ic}-\bar p_c)^2},
\qquad
p_c^{\mathrm{conf}} = \mathrm{clip}_{[0,1]}(\bar p_c-\lambda s_c).
$$

| Symbol | Meaning |
|---|---|
| $c$ | The Kalshi contract being evaluated |
| $i$ | One predictor component |
| $K$ | Number of components; $K=3$ in this comparison |
| $p_{ic}$ | Component $i$'s calibrated probability that contract $c$ settles YES |
| $\bar p_c$ | Mean component probability |
| $s_c$ | Component disagreement, measured in probability points |
| $\lambda$ | Confidence penalty applied to disagreement |
| $p_c^{\mathrm{conf}}$ | Conservative probability used for the edge test |

The clip simply keeps the result between zero and one. With $\lambda=0$, no
disagreement penalty is applied and confidence equals the raw component mean.
With $\lambda=1$, one standard deviation is subtracted; with $\lambda=1.5$,
one and a half standard deviations are subtracted.

For example, component probabilities of 52%, 47%, and 41% have a mean of 46.7%
and disagreement of about 4.5 percentage points. The resulting confidence is
46.7% for $\lambda=0$, 42.2% for $\lambda=1$, and 39.9% for $\lambda=1.5$.
If the all-in contract cost is 40%, the first two rules trade and the last one
does not.

An optional market haircut can shrink the component mean toward the normalized
market probability before applying the disagreement penalty:

$$
\tilde p_c = m_c + \rho(\bar p_c-m_c),
\qquad
p_c^{\mathrm{conf}} = \mathrm{clip}_{[0,1]}(\tilde p_c-\lambda s_c).
$$

Here, $m_c$ is the normalized market probability and $\rho$ is the fraction of
model-versus-market difference retained. A value of $\rho=1$ uses the component
mean unchanged; $\rho=0$ uses the market probability; values between zero and
one partially shrink toward the market. The results below use $\rho=1$.

The final economic calculation is simpler:

```text
all-in cost   = YES ask + slippage + fee at the post-slippage price
estimated edge = confidence probability - all-in cost
trade          = estimated edge > minimum required edge
```

A zero minimum edge is the estimated break-even rule. A positive minimum edge
requires an additional safety margin before capital is committed. The reusable
strategy code defaults to $\lambda=1$; the completed-blend stress study examined
the stronger value $\lambda=1.5$.

The stronger disagreement penalty has performed well in exploratory historical
stress tests, including increased slippage and fees, but its current value was
inspected on the same 2026 period. It must be selected and frozen using earlier
walk-forward predictions before becoming a prospective wallet rule.

### Exploratory confidence-filter results

The saved completed-component comparison covers 2026-01-01 through 2026-07-12.
The every-eligible-event baseline buys one YES contract in the current blend's
highest-probability bucket for each available site/lane/date, without looking at
market price when deciding whether to trade. All rows use decision-time quotes
no more than one hour old, one cent of entry slippage, and the applicable
historical taker fee.

The remaining rows start with those same chosen contracts and apply a second
filter based on the mean of the three component probabilities. **Raw edge**
means $\lambda=0$: the unpenalized component mean must exceed all-in cost. The
confidence rows increasingly subtract component disagreement before applying
the same zero-minimum-edge cost test.

| Entry rule | Trades | Capital deployed | Net P&L | ROI | Profit factor | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Every eligible event; no edge filter | 5,042 | $2,156.86 | $174.14 | 8.1% | 1.17 | $14.68 |
| Raw edge, $\lambda=0$ | 2,186 | $675.03 | $156.97 | 23.3% | 1.45 | $7.12 |
| Confidence, $\lambda=0.5$ | 1,875 | $552.40 | $144.60 | 26.2% | 1.50 | $4.71 |
| Confidence, $\lambda=1.0$ | 1,549 | $436.46 | $126.54 | 29.0% | 1.55 | $3.80 |
| Confidence, $\lambda=1.5$ | 1,275 | $345.03 | $106.97 | 31.0% | 1.59 | $4.73 |
| Confidence, $\lambda=2.0$ | 1,028 | $265.95 | $84.05 | 31.6% | 1.58 | $4.75 |

The raw-edge filter retained about 90% of the every-event net profit while using
only 31% of its capital. Increasing the confidence penalty traded less often and
deployed still less capital. Total net profit therefore fell, while ROI and
profit factor improved through the middle of the tested range. For
$\lambda=1.5$, a 10,000-sample seven-day block bootstrap produced a
$76.59–$143.93 net-P&L interval and a 22.5%–40.6% ROI interval.

This is a hybrid diagnostic rather than a finished end-to-end strategy: the
current blend chose each contract, while the equal component mean decided
whether its edge was large enough to trade.

These are descriptive, post-hoc results rather than deployable performance
claims: the confidence penalties were compared on the same already-inspected
2026 sample. The production candidate must choose $\lambda$ and any positive
edge threshold on pre-2025 walk-forward predictions, then evaluate the frozen
rule prospectively.

## Betting and risk model

The research backtester evaluates executable asks rather than market midpoints.
Slippage is applied before the fee is calculated, and series/date fee metadata
selects the applicable rounded fee formula. Reports separate purchase cost,
fees, slippage, capital deployed, payout, net P&L, ROI, daily variance, and
drawdown.

Available sizing and portfolio controls include one contract, fixed risk,
capped fractional Kelly, maximum contracts, daily capital, trades per day,
site/day limits, and approximate weather-cluster limits. The one-contract taker
case remains the primary capacity assumption.

The prospective $20 paper wallet uses the full binary Kelly fraction as its
uncut sizing target, then applies whole-contract and hard wallet caps. It never
forces a minimum one-contract bet when Kelly or available capital says zero.

Exit research replays complete market histories and compares holding to
settlement with stop losses, trailing stops, take profit, and approximate
ASOS-conditioned probability deterioration. It sells at a later displayed bid,
charges a second fee and exit slippage, applies a delay to weather observations,
and fails closed on incomplete histories.

## Storage layout

- `data/archive/`: raw BUFKIT, observation, and climate-source cache
- `data/features/`: compact patch stores and supplemental feature archives
- `data/kalshi/`: quote curves, trades, candles, fees, and execution indexes
- `data/kalshiwx.sqlite3`: provenance, completeness, labels, observations, and
  BUFKIT state
- `artifacts/`: prepared datasets, checkpoints, predictions, experiment reports,
  and logs

Raw data and generated artifacts are intentionally excluded from Git. The code
repository contains the schemas, acquisition logic, models, validation rules,
and tests needed to explain and reproduce the research design.

## Supported markets

| Location | Station / CLI | High series | Low series |
|---|---|---|---|
| Atlanta | KATL / CLIATL | KXHIGHTATL | KXLOWTATL |
| Austin | KAUS / CLIAUS | HIGHAUS, KXHIGHAUS | KXLOWTAUS |
| Boston | KBOS / CLIBOS | KXHIGHTBOS | KXLOWTBOS |
| Chicago | KMDW / CLIMDW | HIGHCHI, KXHIGHCHI | KXLOWTCHI |
| Dallas | KDFW / CLIDFW | KXHIGHTDAL | KXLOWTDAL |
| Washington, DC | KDCA / CLIDCA | KXHIGHTDC | KXLOWTDC |
| Denver | KDEN / CLIDEN | KXDENHIGH, KXHIGHDEN, KXHIGHTEMPDEN | KXLOWTDEN |
| Houston | KHOU / CLIHOU | KXHIGHHOU, KXHIGHOU, KXHIGHTHOU, KXHOUHIGH | KXLOWTHOU |
| Las Vegas | KLAS / CLILAS | KXHIGHTLV | KXLOWTLV |
| Los Angeles | KLAX / CLILAX | KXHIGHLAX | KXLOWTLAX |
| Miami | KMIA / CLIMIA | HIGHMIA, KXHIGHMIA | KXLOWTMIA |
| Minneapolis | KMSP / CLIMSP | KXHIGHTMIN | KXLOWTMIN |
| New Orleans | KMSY / CLIMSY | KXHIGHTNOLA | KXLOWTNOLA |
| New York City | KNYC / CLINYC | HIGHNY, KXHIGHNY | KXLOWTNYC, KXMINNYC, MINNYC |
| Oklahoma City | KOKC / CLIOKC | KXHIGHTOKC | KXLOWTOKC |
| Philadelphia | KPHL / CLIPHL | KXHIGHPHIL, KXPHILHIGH | KXLOWTPHIL |
| Phoenix | KPHX / CLIPHX | KXHIGHTPHX | KXLOWTPHX |
| San Antonio | KSAT / CLISAT | KXHIGHTSATX | KXLOWTSATX |
| San Francisco | KSFO / CLISFO | KXHIGHTSFO | KXLOWTSFO |
| Seattle | KSEA / CLISEA | KXHIGHTSEA | KXLOWTSEA |

## Future work

### Finish and freeze the predictor

Complete pooled transform selection, city walk-forward CNNs, final refits, and
the XGBoost/CNN stack. Treat the resulting predictor manifest as an immutable
model version containing every component checkpoint, transform choice, stack
weight, data identity, and evaluation metric.

### Market testing and confidence freeze

Recreate ensemble-spread features on pre-2025 out-of-fold predictions. Select
the disagreement penalty, probability calibration, market correction, edge
threshold, liquidity requirements, and portfolio constraints without using the
period on which they will next be judged. Stress the frozen rule against higher
fees, quote latency, slippage, probability-edge haircuts, city removal, seasonal
subsets, and block-bootstrap resampling. This market test should compare the
new workflow with the existing edge-strategy winner and report calibration,
trade count, capital usage, P&L, ROI, drawdown, and dependence on individual
cities or weather regimes.

### Live simulated-wallet test

Build a point-in-time inference service that assembles the same feature schema
used in training, rejects late or incomplete sources, loads the frozen predictor
manifest, and records every prediction before observing the result. A simulated
wallet should:

- start with a fixed bankroll and no historical balance resets;
- use actual decision-time quotes and current fee schedules;
- record intended price, observed executable price, quote age, and liquidity;
- enforce contract, site, cluster, daily-capital, and drawdown limits;
- keep an append-only ledger of skipped signals, orders, settlements, and model
  health; and
- provide a manual kill switch while submitting no exchange orders.

This prospective period should run long enough to cover different cities,
seasons, price regimes, and weather patterns. Its configuration must remain
unchanged unless the wallet is restarted as a new experiment version.

### Future deployment gates

Live capital should remain disabled until the prospective wallet demonstrates:

- stable calibration and positive net results after observed execution costs;
- acceptable drawdown and daily loss concentration;
- profitability that is not dependent on one city, lane, month, or a few trades;
- robustness to worse fills and delayed data;
- reliable source completeness and model-health monitoring; and
- a predeclared rollback threshold.

If those gates pass, the next stage is a small authenticated execution service
with explicit bankroll caps, one-contract initial sizing, idempotent order
handling, reduce-only exits, reconciliation against exchange positions, alerting,
and a hard kill switch. Scaling should depend on prospective fill quality and
capacity evidence, not only backtested ROI.

### Ongoing operation

Future versions should add automated snapshot construction, model drift and
calibration monitoring, retraining on newly settled dates, challenger-versus-
incumbent evaluation, and versioned promotion. New strategies should begin a new
prospective wallet rather than being judged repeatedly against an already-opened
historical test period.

Detailed acquisition and experiment notes remain in
[SUPPLEMENTAL_DATA.md](SUPPLEMENTAL_DATA.md).
