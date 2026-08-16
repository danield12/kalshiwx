# Leakage-controlled audit and rebuild

`audit-rebuild/` contains an independent audit and ground-up rebuild of this
strategy. Start with `audit-rebuild/STRATEGY_AUDIT.md`.

Headline finding: the saved +$446 test result reproduces exactly as an
entry-lookahead artifact (best future price in each 48h path); committing at
the first observable threshold crossing yields -$70 on the same tickers and
outcomes. The rebuild is a fully leakage-controlled pipeline: point-in-time
weather corpus (2019-2025), frozen Kalshi replay corpus (2021-2026), frozen
training protocol, and an after-cost NO-side replay evaluator. All data
sources are public; everything is reproducible from this directory.
