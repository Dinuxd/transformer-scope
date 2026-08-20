# Changelog

## 1.2.0 - 2026-08-20

### Changed

- Renamed the product, Python package, distribution, CLI, API, and exports to TransformerScope
- Replaced the medical-scanner metaphor with neutral interpretability terminology
- Reorganized dashboard copy around measurements, interventions, and evidence
- Replaced the neon green laboratory theme with a restrained blue/slate interface
- Renamed the automated report to Analysis Summary
- Advanced the frontend/backend compatibility schema to version 3

## 1.1.0 - 2026-08-19

### Added

- Greedy token-by-token generation scanning with a residual trace at every step
- Interactive layer-by-token logit-lens, entropy, activation-norm, and target-rank map
- Individual GPT-2 MLP-neuron inspection and causal zero ablation
- Bounded top-activation neuron candidate scans
- Layerwise prompt comparison using residual cosine similarity and target trajectories
- Clean-to-corrupted residual-stream causal tracing
- Automated prompt-level analysis summaries covering all heads and MLP blocks
- Browser-local experiment history and two-session comparison
- Dashboard progress states, analysis timeouts, token limits, and dynamic model dimensions
- CLI access and JSON output for all new scientific analyses

### Changed

- Dashboard session schema advanced to `transformer-scope-session-v2`
- Release version advanced to 1.1.0
- Removed corrupted display characters from dashboard assets

## 1.0.0 - 2026-08-19

### Added

- Local GPT-2 inference, tokenization, logits, and raw logit lens
- Attention extraction and profiling
- Zero and calibrated-mean head and MLP ablation
- Cross-prompt activation patching
- Single-prompt 144-head causal scanning
- Discovery, validation, final-test, and random-control benchmarks
- Exhaustive ranking and bootstrap intervals
- Frozen multiple-comparison-adjusted final evaluation
- Same-subject relationship-transfer benchmark
- Local dashboard with session export
- Installation doctor and explicit model downloader
- Preserved null and mixed experimental results

### Research conclusion

No tested head passed the frozen capital-specific final criterion. Relationship-transfer
results for L3H11 were mixed and did not outperform every random control.
