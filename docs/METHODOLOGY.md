# TransformerScope v1.2 Methodology

## Model and task

V1 uses GPT-2-small: 124M parameters, 12 blocks, and 12 attention heads per block.
Experiments score the immediate next token. Targets are restricted to exactly one GPT-2 token.

## Measurements

- **Probability delta:** intervened probability minus baseline probability.
- **Logit delta:** intervened target logit minus baseline target logit.
- **Log-probability effect:** `log(p_intervened) - log(p_baseline)`.
- **Specificity gap:** mean capital effect minus mean control effect.
- **Transfer contrast:** source-answer change minus target-answer change.
- **KL divergence:** `KL(patched distribution || baseline distribution)`.
- **Residual cosine:** cosine similarity between final-query residual vectors in two prompts.
- **Log-probability recovery:** `(log p_patched - log p_corrupted) / (log p_clean - log p_corrupted)`.
- **Normalized entropy:** vocabulary entropy divided by `log(vocabulary_size)`.

Probability and logit changes are both recorded because an intervention changes every
vocabulary score. A target probability can rise while its logit falls if competitors fall more.

## Interventions

### Zero ablation

The selected head slice or MLP output is replaced with zero. This may be far outside the
model's ordinary activation distribution.

### Calibrated mean ablation

The component is replaced with a global output mean estimated across eight neutral calibration
sentences and all token positions. It is less extreme than zeroing but remains approximate.

### Activation patching

One head's pre-output-projection vector at a source final position is copied into a target final
position. This tests sufficiency at one site; it does not isolate a complete causal path.

### Neuron ablation

GPT-2's post-activation MLP vector is captured immediately before `c_proj`. One selected scalar
neuron is replaced with zero at every token position. Candidate scans first select up to 64
neurons by absolute activation at the final prompt position, then causally test only those
candidates. I do not treat this as an exhaustive 3,072-neuron scan.

### Residual causal tracing

The clean and corrupted prompts must tokenize to equal lengths. At a selected token position,
the clean output of one transformer block is restored into the corrupted forward pass. Each
block is tested separately. Recovery above or below the clean/corrupted interval is possible;
the ratio is a diagnostic, not a bounded probability.

### Generation traces

Generation is deterministic greedy decoding. Every generated step records the model's top
predictions and raw logit-lens projections. It describes the model's chosen greedy trajectory,
not the distribution of sampled continuations.

### Layer-by-token maps

Every residual state for every prompt position is passed through GPT-2's final normalization
and unembedding. The dashboard can color cells by target probability, top-token probability,
normalized entropy, or residual norm. These remain raw logit-lens projections.

## Dataset separation

- **Discovery:** initial country-capital and unrelated prompts.
- **Validation:** unseen countries, paraphrases, and new controls.
- **Final:** 12 new single-token capitals and 12 matched factual controls.

The final candidate list was frozen before reading final results. The dataset SHA-256
fingerprint is stored in the result artifact.

## Uncertainty and multiple comparisons

Ordinary scans use percentile bootstrap intervals over prompts. The frozen final evaluation
tested ten candidates with 99.5% intervals each, using Bonferroni division of a 0.05 familywise
alpha. Every adjusted interval included zero.

Bootstrap intervals quantify variation over supplied examples only, not all prompts, languages,
relations, models, or training runs.

## Interpretation rules

1. High attention shows where a head reads; it does not prove the head caused the answer.
2. One large ablation result is not enough to name what a component does.
3. Compare zero and mean interventions.
4. Use random or exhaustive controls.
5. Do not reuse discovery examples as final evidence.
6. Preserve null results and intervention artifacts.
7. Treat automated analysis summary statements as prompt-level summaries, not component labels.
8. Distinguish candidate neuron scans from exhaustive searches.
