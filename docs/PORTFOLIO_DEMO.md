# Portfolio demo boundary

TransformerScope is a local interpretability workbench, not a public inference service. The
portfolio should show saved GPT-2-small examples. That keeps the demo fast, reproducible,
inexpensive, and safe to publish.

## Suitable public demonstrations

The following features are appropriate for a static or precomputed portfolio page:

- **Next-token prediction:** show a fixed prompt, its tokenization, and its top five outputs.
- **Raw logit lens:** show the top decoded token at each residual-stream stage for that prompt.
- **Selected attention inspection:** show the final-query attention distribution for the fixed
  `L3H11` example, while noting that attention is only one clue.
- **Fixed ablation example:** show the saved mean-ablation result for `L11H2`, including the
  baseline, changed value, and signed change.

The JSON files in [`../portfolio_demo/`](../portfolio_demo/) contain only these small,
non-sensitive examples. They contain no model weights, local paths, user prompts, machine
identifiers, logs, or browser history.

## Keep local-only

Do not publicly expose the full dashboard, arbitrary prompt submission, exhaustive head or
neuron scans, activation patching, causal tracing, session history, or model-download actions.
The local server has no login, user isolation, abuse controls, or production resource
management. It should remain bound to `127.0.0.1` and be used only on your own machine.

## Possible restricted hosted version

A future hosted demo could serve only allowlisted examples through a read-only API with input
validation, rate limits, execution budgets, response caching, and no access to local paths or
model-management operations. Until those controls exist, the saved artifacts are the public
demo.

## Reproducing the samples locally

Install the project, download GPT-2 separately, and run the local tools:

```powershell
python -m pip install -e ".[dev]"
transformer-scope-download
transformer-scope-doctor
transformer-scope-web
```

The checked-in samples were generated with TransformerScope 1.2.0 and the local GPT-2-small
weights. Floating-point values can vary slightly across PyTorch versions, devices, and kernels.
