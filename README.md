# TransformerScope

**GPT-2 Interpretability Workbench**

TransformerScope is a local workbench for inspecting GPT-2 logits, attention, activations, and
causal interventions. It combines a structured dashboard, a Python/CLI experiment engine,
activation patching, benchmark controls, and reproducible result artifacts. It does not call a
remote model API.

> Status: **v1.2.0 local release**. The software is complete for its documented GPT-2 scope.
> Research conclusions remain deliberately limited by the model, datasets, and interventions.

## Highlights

- Local GPT-2 inference on CUDA or CPU
- Next-token probabilities, logits, and tokenization
- Raw layer-by-layer logit-lens trajectories
- Per-head attention inspection and suite profiling
- Zero and calibrated-mean attention-head ablation
- Zero and calibrated-mean MLP ablation
- Final-position cross-prompt activation patching
- Clickable 12 x 12 causal head map covering all 144 heads
- Discovery, validation, final-test, and random-control suites
- Exhaustive head ranking and bootstrap confidence intervals
- JSON CLI output and downloadable dashboard sessions
- Dependency-free local HTTP dashboard
- Token-by-token generation traces with a logit lens at every decoding step
- Interactive layer-by-token probability, rank, entropy, and activation map
- Individual MLP-neuron inspection and bounded candidate scans
- Prompt comparison and clean/corrupted causal tracing
- Automated evidence reports and browser-local experiment history

## Dashboard

The dashboard provides thirteen connected instruments:

1. Prompt and tokenization
2. Output distribution
3. Layerwise logit lens
4. Attention pattern
5. Head intervention
6. Head effect matrix
7. Generation trace
8. Layer-token projection
9. MLP neuron analysis
10. Prompt comparison
11. Residual state restoration
12. Analysis summary
13. Saved experiment comparison

Clicking a causal-map cell loads that head into the attention and intervention controls.
**Export session** downloads the current analysis and model metadata as a reproducible
artifact.

Long-running controls show an explicit busy state and use a three-minute client timeout. The
server validates model indices and limits dashboard prompts to 256 tokens. History is stored in
the browser only and never leaves the local machine.

## Local workbench and public portfolio demo

The complete interactive dashboard is designed for **trusted local use by one operator**. It
loads a local model, accepts arbitrary prompts, runs computationally expensive interventions,
and has no authentication, tenant isolation, rate limiting, or hardened public deployment
boundary. Do not expose the local server directly to the internet.

The public portfolio presentation should use the reviewed, precomputed examples in
[`portfolio_demo/`](portfolio_demo/) instead. These samples demonstrate next-token prediction,
the raw logit lens, one selected attention pattern, and one fixed mean-ablation result without
running arbitrary visitor input. A later hosted version may place a small allowlisted dataset
behind a restricted, rate-limited API; that is intentionally outside the current local release.
See [`docs/PORTFOLIO_DEMO.md`](docs/PORTFOLIO_DEMO.md) for the safe-demo boundary.

## Quick start on Windows

Python 3.11 or 3.12 is recommended.

```powershell
cd "C:\path\to\Inside_LLM"
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

GPT-2 weights are deliberately excluded from GitHub. Download GPT-2-small separately after
cloning the repository:

```powershell
transformer-scope-download
```

Verify the environment and start the dashboard:

```powershell
transformer-scope-doctor
transformer-scope-web
```

Open <http://127.0.0.1:8000>. Press `Ctrl+C` to stop the server.

Without installed entry points, use:

```powershell
$env:PYTHONPATH="src"
python -m transformer_scope.download_model
python -m transformer_scope.doctor
python -m transformer_scope.server
```

Set `TRANSFORMER_SCOPE_MODEL` to use another local model directory.

## CLI examples

```powershell
# Prediction and raw logit lens
transformer-scope "The capital of France is" --top-k 5 --layers

# Attention inspection and profiling
transformer-scope "The capital of France is" --attention L3H11
transformer-scope --profile-attention L3H11 --suite final

# Head and MLP interventions
transformer-scope "The capital of France is" --ablate L11H2 --target " Paris" --ablation-mode mean
transformer-scope "The capital of France is" --ablate-mlp 9 --target " Paris" --ablation-mode mean

# Activation patching
transformer-scope "The author of Hamlet was" --patch-head L3H11 `
  --source-prompt "The capital of France is" `
  --source-token " Paris" --target " Shakespeare"

# Benchmarks and exhaustive ranking
transformer-scope --benchmark-head L11H2 --ablation-mode mean --suite validation --random-controls 5
transformer-scope --scan-all-heads L11H2 --ablation-mode mean --suite validation
transformer-scope --relationship-benchmark L3H11 --random-controls 5

# Generate tokens and retain the complete layer trace at every step
transformer-scope "The capital of France is" --generate 12 --top-k 5

# Layer-by-token map and neuron analysis
transformer-scope "The capital of France is" --layer-map --target " Paris"
transformer-scope "The capital of France is" --neuron 8:1734 --target " Paris"
transformer-scope "The capital of France is" --scan-neurons 8 --target " Paris"

# Compare prompts and trace clean information through a corrupted run
transformer-scope "The capital of France is" --compare-prompt "The capital of Germany is" --target " Paris"
transformer-scope "The capital of France is" --causal-trace "The capital of Japan is" --target " Paris"

# Standard bounded report: all 144 heads and all 12 MLP blocks
transformer-scope "The capital of France is" --analysis-report --target " Paris" --ablation-mode mean
```

Every analysis command supports `--json` where applicable.

## What the experiments found

The project preserves negative evidence instead of selecting only attractive demonstrations.

### Zero-ablation artifact

Zeroing `L0H7` reduced `" Paris"` by more than 99% relatively, but also damaged unrelated
factual tokens. Calibrated mean replacement reversed the capital effect. The dramatic result
was therefore largely an out-of-distribution intervention artifact.

### Candidate validation and final test

Mean-ablating `L11H2` produced a capital-selective effect on the initial validation suite and
ranked 10th of 144 heads. A new 24-case final suite then evaluated a frozen top-ten candidate
list using ten 99.5% Bonferroni-adjusted bootstrap intervals. **No candidate passed** because
every interval included zero. See
[`results/final_evaluation_v1.json`](results/final_evaluation_v1.json).

### Relationship patching

`L3H11` often attends to relation words such as `capital`, `author`, and `largest`. Controlled
same-country patches produced mixed transfer and were outperformed by random control `L6H7`.
See [`results/relationship_patching_l3h11_v1.json`](results/relationship_patching_l3h11_v1.json).

The defensible v1 conclusion is:

> Several GPT-2-small components causally affect factual completion, but these experiments do
> not establish a uniquely capital-specific head or a complete capital-retrieval circuit.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for metrics and controls.

## Architecture

```text
Browser dashboard
    -> localhost HTTP API
        -> Predictor and activation hooks
            -> local GPT-2-small on CUDA/CPU

CLI
    -> prediction / attention / interventions
        -> benchmarks / scans / preserved JSON results
```

| Module | Responsibility |
|---|---|
| `predictor.py` | Model loading, logit lens, head and MLP interventions |
| `attention.py` | Attention extraction and profiles |
| `patching.py` | Cross-prompt head-output patching |
| `prompt_scan.py` | Fast prompt scan across all 144 heads |
| `benchmark.py` | Discovery, validation, control, and final datasets |
| `scan.py` | Exhaustive ranking and bootstrap uncertainty |
| `final_evaluation.py` | Frozen corrected evaluation |
| `relationship_patching.py` | Same-subject relationship controls |
| `advanced.py` | Generation, layer-token maps, neurons, comparison, tracing, reports |
| `web_api.py` / `server.py` | Validated local dashboard server |

## Tests and release checks

Tests use the local GPT-2 model and include real GPU/CPU integration work.

```powershell
pytest
python -m build --no-isolation
```

Latest local verification on 2026-08-20: **31 tests passed**.

The server binds to `127.0.0.1`, limits request sizes, validates inputs, and serializes shared
GPU access. Model weights, caches, logs, and build artifacts are excluded from Git.

## Limitations

- GPT-2-small is a 124M next-token model, not a modern instruction model.
- Raw logit-lens projections are diagnostic and can be brittle.
- Attention weights show where a head reads, not whether that read caused an output.
- Mean ablation remains an approximate baseline.
- Intervention scoring currently requires a single-token target.
- Greedy generation is an inspection mode, not a configurable production sampler.
- Neuron candidate scans test the most active neurons, not every neuron in a layer.
- Causal tracing currently requires clean and corrupted prompts with equal token counts.
- Bootstrap intervals describe the supplied prompts, not all language.
- The dashboard is for trusted local use, not public multi-user deployment.

## Release files

- [`CHANGELOG.md`](CHANGELOG.md)
- [`LICENSE`](LICENSE)
- [`CITATION.cff`](CITATION.cff)
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)
- [`docs/PORTFOLIO_DEMO.md`](docs/PORTFOLIO_DEMO.md)
- [`portfolio_demo/`](portfolio_demo/)
- [`results/final_evaluation_v1.json`](results/final_evaluation_v1.json)
- [`results/relationship_patching_l3h11_v1.json`](results/relationship_patching_l3h11_v1.json)

## Future research

The GPT-2 release is closed. Later versions may add tuned-lens probes, explicit component-edge
path patching, additional model families, multi-token intervention metrics, and a hosted
read-only demo. These are future directions, not unfinished v1.2 promises.
