"""Command-line interface for the first TransformerScope milestone."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .advanced import (
    build_analysis_report,
    causal_trace,
    compare_prompts,
    generate_with_trace,
    inspect_neuron,
    layer_token_map,
    scan_neuron_candidates,
)
from .attention import inspect_attention, profile_attention_head
from .benchmark import BENCHMARK_SUITES, run_benchmark
from .final_evaluation import run_final_evaluation
from .patching import patch_head_output
from .paths import default_model_path
from .predictor import Prediction, Predictor
from .scan import scan_all_heads
from .relationship_patching import run_relationship_benchmark


DEFAULT_MODEL = default_model_path()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transformer-scope",
        description="Inspect a local GPT-style model's next-token prediction.",
    )
    parser.add_argument("prompt", nargs="?", help="Prompt whose next token should be inspected")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local model directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--top-k", type=int, default=10, help="Number of tokens to display")
    parser.add_argument(
        "--layers",
        action="store_true",
        help="Show raw logit-lens predictions for every residual-stream layer",
    )
    parser.add_argument(
        "--ablate",
        metavar="LAYER_HEAD",
        help="Zero one attention-head output, using a zero-based spec such as L10H4",
    )
    parser.add_argument(
        "--ablate-mlp",
        type=int,
        metavar="LAYER",
        help="Replace one transformer block's entire MLP output",
    )
    parser.add_argument(
        "--target",
        help='One-token target to measure, including its leading space when needed (for example " Paris")',
    )
    parser.add_argument(
        "--ablation-mode",
        choices=("zero", "mean"),
        default="zero",
        help="Replacement used by --ablate or --benchmark-head (default: zero)",
    )
    parser.add_argument(
        "--benchmark-head",
        metavar="LAYER_HEAD",
        help="Run the built-in capital/control benchmark for a head such as L0H7",
    )
    parser.add_argument(
        "--random-controls",
        type=int,
        default=5,
        help="Number of deterministic random heads included in a benchmark",
    )
    parser.add_argument(
        "--suite",
        choices=tuple(BENCHMARK_SUITES),
        default="discovery",
        help="Dataset split used by --benchmark-head (default: discovery)",
    )
    parser.add_argument(
        "--scan-all-heads",
        metavar="LAYER_HEAD",
        help="Rank all 144 heads and bootstrap the selected head's specificity",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Bootstrap resamples used by --scan-all-heads (default: 2000)",
    )
    parser.add_argument(
        "--final-evaluation",
        action="store_true",
        help="Run the frozen top-10 evaluation with simultaneous confidence intervals",
    )
    parser.add_argument(
        "--attention",
        metavar="LAYER_HEAD",
        help="Inspect one head's attention pattern for the supplied prompt",
    )
    parser.add_argument(
        "--query-position",
        type=int,
        default=-1,
        help="Token position used as the attention query (default: final token)",
    )
    parser.add_argument(
        "--profile-attention",
        metavar="LAYER_HEAD",
        help="Profile one head's final-token attention across a benchmark suite",
    )
    parser.add_argument(
        "--patch-head",
        metavar="LAYER_HEAD",
        help="Patch a source prompt's head output into the supplied target prompt",
    )
    parser.add_argument(
        "--source-prompt",
        help="Source prompt used by --patch-head",
    )
    parser.add_argument(
        "--source-token",
        help="One-token source answer measured on the target run",
    )
    parser.add_argument(
        "--source-position",
        type=int,
        default=-1,
        help="Source activation token position (default: final token)",
    )
    parser.add_argument(
        "--target-position",
        type=int,
        default=-1,
        help="Target activation token position (default: final token)",
    )
    parser.add_argument(
        "--relationship-benchmark",
        metavar="LAYER_HEAD",
        help="Run bidirectional same-subject relationship patches for one head",
    )
    parser.add_argument(
        "--generate",
        type=int,
        metavar="TOKENS",
        help="Greedily generate up to 64 tokens with a layer trace at every step",
    )
    parser.add_argument(
        "--layer-map",
        action="store_true",
        help="Project every prompt position through every residual-stream layer",
    )
    parser.add_argument(
        "--neuron",
        metavar="LAYER:NEURON",
        help="Inspect and zero one post-activation MLP neuron, for example 8:1734",
    )
    parser.add_argument(
        "--scan-neurons",
        type=int,
        metavar="LAYER",
        help="Causally test the 16 most active final-position neurons in one layer",
    )
    parser.add_argument(
        "--compare-prompt",
        help="Compare the supplied prompt with a second prompt across all layers",
    )
    parser.add_argument(
        "--causal-trace",
        metavar="CORRUPTED_PROMPT",
        help="Restore clean residual states into this equal-token-count corrupted prompt",
    )
    parser.add_argument(
        "--analysis-report",
        action="store_true",
        help="Run the standard head/MLP analysis and produce a conservative report",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def _format_prediction(prediction: Prediction) -> str:
    token = repr(prediction.token)
    return f"{token:<18} {prediction.probability:>8.2%}  logit={prediction.logit:>8.3f}"


def _parse_head_spec(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"[Ll](\d+)[Hh](\d+)", value.strip())
    if not match:
        raise ValueError(f"Invalid head specification {value!r}; expected a value such as L10H4.")
    return int(match.group(1)), int(match.group(2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected_actions = sum(
        bool(value)
        for value in (
            args.ablate,
            args.ablate_mlp is not None,
            args.benchmark_head,
            args.scan_all_heads,
            args.final_evaluation,
            args.attention,
            args.profile_attention,
            args.patch_head,
            args.relationship_benchmark,
            args.generate is not None,
            args.layer_map,
            args.neuron,
            args.scan_neurons is not None,
            args.compare_prompt,
            args.causal_trace,
            args.analysis_report,
        )
    )
    if selected_actions > 1:
        build_parser().error("Choose only one analysis or intervention action at a time.")
    if (
        not args.prompt
        and not args.benchmark_head
        and not args.scan_all_heads
        and not args.final_evaluation
        and not args.profile_attention
        and not args.relationship_benchmark
    ):
        build_parser().error("A prompt is required unless a benchmark or scan is requested.")
    predictor = Predictor(args.model, args.device)

    if args.generate is not None:
        report = generate_with_trace(predictor, args.prompt, args.generate, min(args.top_k, 10))
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Generated: {report.generated_text!r}")
            print("\nStep-by-step selections")
            for step in report.steps:
                print(f"{step.step:>3} {step.selected.token!r:<18} {step.selected.probability:>8.2%}")
        return 0

    if args.layer_map:
        report = layer_token_map(predictor, args.prompt, args.target)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            final_position = len(report.tokens) - 1
            print(f"Layer-token map: {len(report.tokens)} tokens x {report.layer_count} states")
            print("\nFinal-position trajectory")
            for cell in (value for value in report.cells if value.position == final_position):
                target = "" if cell.target_probability is None else f" target={cell.target_probability:.3%}"
                print(f"L{cell.layer:>2} {cell.top_token!r:<16} {cell.top_probability:>8.2%}{target}")
        return 0

    if args.neuron:
        match = re.fullmatch(r"(\d+):(\d+)", args.neuron.strip())
        if not match:
            build_parser().error("--neuron expects LAYER:NEURON, for example 8:1734.")
        report = inspect_neuron(
            predictor, args.prompt, int(match.group(1)), int(match.group(2)), args.target, args.top_k
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Neuron L{report.layer}N{report.neuron} ({report.neuron_count} neurons in layer)")
            print(f"Target: {report.target.token!r} {report.target.probability:.4%} -> {report.ablated_target.probability:.4%}")
            print(f"Effect: {report.probability_delta * 100:+.4f} pp, logit {report.logit_delta:+.4f}")
            print("\nActivations by token")
            for activation in report.activations:
                print(f"{activation.position:>3} {activation.token!r:<18} {activation.activation:+.5f}")
        return 0

    if args.scan_neurons is not None:
        report = scan_neuron_candidates(predictor, args.prompt, args.scan_neurons, args.target)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Neuron candidate scan: layer {report.layer}, target {report.target_token!r}")
            print("Neuron    Activation    Probability effect    Logit effect")
            for candidate in report.candidates:
                print(f"{candidate.neuron:>6} {candidate.activation:>+13.5f} {candidate.probability_delta * 100:>+18.4f} pp {candidate.logit_delta:>+14.4f}")
        return 0

    if args.compare_prompt:
        report = compare_prompts(predictor, args.prompt, args.compare_prompt, args.target)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Prompt comparison for {report.target_token!r}")
            print("Layer    Cosine    First prob    Second prob    Delta")
            for layer in report.layers:
                print(f"{layer.layer:>5} {layer.cosine_similarity:>+9.4f} {layer.first_target_probability:>12.3%} {layer.second_target_probability:>13.3%} {layer.probability_delta:>+9.3%}")
        return 0

    if args.causal_trace:
        if not args.target:
            build_parser().error("--causal-trace requires --target.")
        report = causal_trace(predictor, args.prompt, args.causal_trace, args.target)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Causal trace for {report.target_token!r}; strongest recovery at layer {report.strongest_layer}")
            print(f"Clean {report.clean_probability:.3%} | corrupted {report.corrupted_probability:.3%}")
            for point in report.points:
                print(
                    f"L{point.layer:>2} patched={point.patched_probability:.3%} "
                    f"recovery={point.log_probability_recovery:+.2%}"
                )
        return 0

    if args.analysis_report:
        report = build_analysis_report(predictor, args.prompt, args.target, args.ablation_mode)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"TransformerScope report: {report.prompt}")
            for finding in report.findings:
                print(f"- {finding}")
        return 0

    if args.ablate_mlp is not None:
        if not args.prompt:
            build_parser().error("--ablate-mlp requires a prompt.")
        try:
            experiment = predictor.ablate_mlp(
                args.prompt,
                layer=args.ablate_mlp,
                target_token=args.target,
                top_k=args.top_k,
                mode=args.ablation_mode,
            )
        except ValueError as error:
            build_parser().error(str(error))
        if args.json:
            print(json.dumps(experiment.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(f"MLP intervention: layer {experiment.layer}")
        print(f"Mode:             {experiment.mode}")
        print(f"Target token:     {experiment.target.token!r} (id {experiment.target.token_id})")
        print("\nTarget measurement")
        print(f"Baseline probability: {experiment.target.probability:>9.4%}")
        print(f"Ablated probability:  {experiment.ablated_target.probability:>9.4%}")
        print(f"Probability effect:   {experiment.probability_delta * 100:>+9.4f} percentage points")
        print(f"Logit effect:         {experiment.logit_delta:>+9.4f}")
        print("\nTop predictions after intervention")
        for prediction in experiment.ablated_predictions:
            print(_format_prediction(prediction))
        return 0

    if args.relationship_benchmark:
        try:
            layer, head = _parse_head_spec(args.relationship_benchmark)
            relationship = run_relationship_benchmark(
                predictor,
                layer,
                head,
                random_control_count=args.random_controls,
            )
        except ValueError as error:
            build_parser().error(str(error))
        if args.json:
            print(json.dumps(relationship.to_dict(), indent=2, ensure_ascii=False))
            return 0
        selected = relationship.selected
        print(f"Relationship-transfer benchmark: L{layer}H{head}")
        print(f"Pairs:                  {relationship.pair_count} (both directions)")
        print(f"Mean source transfer:   {selected.mean_source_transfer:+.4f}")
        print(f"Mean target effect:     {selected.mean_target_answer_effect:+.4f}")
        print(f"Mean transfer contrast: {selected.mean_transfer_contrast:+.4f}")
        print(f"Successful directions:  {selected.successful_direction_fraction:.1%}")
        print(f"Mean KL divergence:     {selected.mean_kl_divergence:.6f}")
        print("\nSelected-head directions")
        print("Subject   Patch                 Source transfer  Target effect  Contrast")
        for direction in selected.directions:
            patch_name = f"{direction.source_relation}->{direction.target_relation}"
            print(
                f"{direction.subject:<9} {patch_name:<21} "
                f"{direction.source_transfer_log_probability:>+15.4f} "
                f"{direction.target_answer_log_probability:>+14.4f} "
                f"{direction.transfer_contrast:>+9.4f}"
            )
        print("\nSelected versus random heads")
        print("Head       Transfer    Target effect    Contrast    Success")
        for result in (selected, *relationship.random_controls):
            print(
                f"L{result.layer}H{result.head:<5} "
                f"{result.mean_source_transfer:>+10.4f} "
                f"{result.mean_target_answer_effect:>+15.4f} "
                f"{result.mean_transfer_contrast:>+11.4f} "
                f"{result.successful_direction_fraction:>9.1%}"
            )
        return 0

    if args.patch_head:
        if not args.prompt or not args.source_prompt:
            build_parser().error("--patch-head requires a target prompt and --source-prompt.")
        try:
            layer, head = _parse_head_spec(args.patch_head)
            patch = patch_head_output(
                predictor,
                source_prompt=args.source_prompt,
                target_prompt=args.prompt,
                layer=layer,
                head=head,
                source_answer_token=args.source_token,
                target_answer_token=args.target,
                source_position=args.source_position,
                target_position=args.target_position,
                top_k=args.top_k,
            )
        except ValueError as error:
            build_parser().error(str(error))
        if args.json:
            print(json.dumps(patch.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(f"Activation patch: L{layer}H{head}")
        print(f"Source: {patch.source_prompt}")
        print(f"Target: {patch.target_prompt}")
        print(
            f"Positions: source {patch.source_position} {patch.source_query_token!r} -> "
            f"target {patch.target_position} {patch.target_query_token!r}"
        )
        print(f"Source activation norm: {patch.source_activation_norm:.4f}")
        print(f"Target activation norm: {patch.target_activation_norm:.4f}")
        print(f"Activation cosine: {patch.activation_cosine_similarity:+.4f}")
        print(f"KL(patched || baseline): {patch.kl_patched_from_baseline:.6f}")
        print("\nMeasured token effects on the target prompt")
        for label, effect in (
            ("source answer", patch.source_answer_effect),
            ("target answer", patch.target_answer_effect),
        ):
            print(
                f"{label:<13} {effect.token!r:<14} "
                f"{effect.baseline_probability:>8.3%} -> {effect.patched_probability:>8.3%} "
                f"({effect.probability_delta * 100:>+8.4f} pp, "
                f"logit {effect.logit_delta:>+8.4f})"
            )
        print("\nTop predictions: baseline -> patched")
        for baseline, patched in zip(
            patch.baseline_predictions,
            patch.patched_predictions,
            strict=True,
        ):
            print(
                f"{baseline.token!r:<14} {baseline.probability:>8.2%}   |   "
                f"{patched.token!r:<14} {patched.probability:>8.2%}"
            )
        return 0

    if args.attention:
        if not args.prompt:
            build_parser().error("--attention requires a prompt.")
        try:
            layer, head = _parse_head_spec(args.attention)
            attention = inspect_attention(
                predictor,
                args.prompt,
                layer,
                head,
                query_position=args.query_position,
            )
        except ValueError as error:
            build_parser().error(str(error))
        if args.json:
            print(json.dumps(attention.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(f"Attention pattern: L{layer}H{head}")
        print(f"Prompt:            {attention.prompt}")
        print(
            f"Query:             position {attention.query_position}, "
            f"token {attention.query_token!r}"
        )
        print(f"Normalized entropy:{attention.normalized_entropy:>10.4f}")
        print("\nSource-token attention")
        for source in attention.sources:
            bar = "#" * round(source.weight * 40)
            print(f"{source.position:>3} {source.token!r:<18} {source.weight:>8.2%} {bar}")
        return 0

    if args.profile_attention:
        try:
            layer, head = _parse_head_spec(args.profile_attention)
            profile = profile_attention_head(
                predictor,
                layer,
                head,
                BENCHMARK_SUITES[args.suite],
            )
        except ValueError as error:
            build_parser().error(str(error))
        if args.json:
            print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
            return 0
        print(f"Attention profile: L{layer}H{head}")
        print(f"Suite:             {args.suite}")
        print(f"Mean peak:         {profile.mean_peak_attention:.2%}")
        print(f"Mean entropy:      {profile.mean_normalized_entropy:.4f}")
        print(f"Mean self-weight:  {profile.mean_self_attention:.2%}")
        print(f"Mean previous:     {profile.mean_previous_token_attention:.2%}")
        print("\nTop source at the final query position")
        for case in profile.cases:
            top = max(case.attention.sources, key=lambda source: source.weight)
            print(
                f"{case.category:<8} {case.target!r:<14} -> "
                f"pos {top.position:>2} {top.token!r:<16} {top.weight:>7.2%}"
            )
        return 0

    if args.final_evaluation:
        try:
            final = run_final_evaluation(
                predictor,
                bootstrap_samples=args.bootstrap_samples,
            )
        except ValueError as error:
            build_parser().error(str(error))

        if args.json:
            print(json.dumps(final.to_dict(), indent=2, ensure_ascii=False))
            return 0

        print("Frozen final evaluation")
        print(f"Dataset fingerprint: {final.dataset_fingerprint}")
        print(f"Cases:               {final.case_count}")
        print(f"Candidates:          {final.candidate_count}")
        print(f"Intervention:        {final.mode} head-output ablation")
        print(
            f"Simultaneous CI:     {final.simultaneous_confidence:.2%} "
            f"(familywise alpha={final.familywise_alpha:.3f})"
        )
        print(f"Bootstrap samples:   {final.bootstrap_samples} per head")
        print("\nFinal ranking")
        print("Rank  Head       Capitals    Controls       Gap       Adjusted CI       Pass")
        for rank, result in enumerate(final.results, start=1):
            interval = f"[{result.simultaneous_ci_low:+.3f}, {result.simultaneous_ci_high:+.3f}]"
            print(
                f"{rank:>4}  L{result.layer}H{result.head:<5} "
                f"{result.capital_effect:>+10.4f} "
                f"{result.control_effect:>+11.4f} "
                f"{result.specificity_gap:>+9.4f} "
                f"{interval:>20} "
                f"{'YES' if result.passes_adjusted_interval else 'NO'}"
            )
        return 0

    if args.scan_all_heads:
        try:
            layer, head = _parse_head_spec(args.scan_all_heads)
            scan = scan_all_heads(
                predictor,
                selected_layer=layer,
                selected_head=head,
                mode=args.ablation_mode,
                cases=BENCHMARK_SUITES[args.suite],
                bootstrap_samples=args.bootstrap_samples,
            )
        except ValueError as error:
            build_parser().error(str(error))

        if args.json:
            print(json.dumps(scan.to_dict(), indent=2, ensure_ascii=False))
            return 0

        print(f"Exhaustive head scan: L{layer}H{head}")
        print(f"Intervention:         {args.ablation_mode} head-output ablation")
        print(f"Suite:                {args.suite}")
        print(f"Empirical rank:       {scan.selected_rank} / {scan.total_heads}")
        print(f"Empirical percentile: {scan.empirical_percentile:.2f}")
        print(f"Specificity gap:      {scan.selected.specificity_gap:+.4f}")
        print(
            f"Bootstrap 95% CI:     [{scan.specificity_ci_low:+.4f}, "
            f"{scan.specificity_ci_high:+.4f}] ({scan.bootstrap_samples} samples)"
        )
        print("\nMost capital-selective heads")
        print("Rank  Head       Capitals    Controls    Specificity gap")
        for rank, score in enumerate(scan.scores[:10], start=1):
            print(
                f"{rank:>4}  L{score.layer}H{score.head:<5} "
                f"{score.capital_effect:>+10.4f} "
                f"{score.control_effect:>+11.4f} "
                f"{score.specificity_gap:>+16.4f}"
            )
        return 0

    if args.benchmark_head:
        try:
            layer, head = _parse_head_spec(args.benchmark_head)
            benchmark = run_benchmark(
                predictor,
                layer,
                head,
                mode=args.ablation_mode,
                random_control_count=args.random_controls,
                cases=BENCHMARK_SUITES[args.suite],
            )
        except ValueError as error:
            build_parser().error(str(error))

        if args.json:
            print(json.dumps(benchmark.to_dict(), indent=2, ensure_ascii=False))
            return 0

        selected = benchmark.selected
        print(f"Head benchmark: L{selected.layer}H{selected.head}")
        print(f"Intervention:   {selected.mode} head-output ablation")
        print(f"Suite:          {args.suite}")
        print("\nSelected-head cases")
        print("Category  Target          Baseline      After    Effect (pp)   log P effect")
        for case in selected.cases:
            print(
                f"{case.category:<9} {case.target!r:<13} "
                f"{case.baseline_probability:>9.3%} "
                f"{case.ablated_probability:>9.3%} "
                f"{case.probability_delta * 100:>+12.4f} "
                f"{case.log_probability_delta:>+14.4f}"
            )
        print("\nAggregate log-probability effects (negative = suppression)")
        print("Head       Capitals    Controls    Specificity gap")
        print(
            f"L{selected.layer}H{selected.head:<5} "
            f"{selected.capital_effect:>+10.4f} "
            f"{selected.control_effect:>+11.4f} "
            f"{selected.specificity_gap:>+16.4f}"
        )
        for control in benchmark.random_controls:
            print(
                f"L{control.layer}H{control.head:<5} "
                f"{control.capital_effect:>+10.4f} "
                f"{control.control_effect:>+11.4f} "
                f"{control.specificity_gap:>+16.4f}"
            )
        print("\nSelected-head effects by held-out split")
        for split, effect in selected.split_effects.items():
            print(f"{split:<20} {effect:>+10.4f}")
        return 0

    if args.ablate:
        try:
            layer, head = _parse_head_spec(args.ablate)
            experiment = predictor.ablate_head(
                args.prompt,
                layer=layer,
                head=head,
                target_token=args.target,
                top_k=args.top_k,
                mode=args.ablation_mode,
            )
        except ValueError as error:
            build_parser().error(str(error))

        if args.json:
            print(json.dumps(experiment.to_dict(), indent=2, ensure_ascii=False))
            return 0

        print(f"Model:        {experiment.baseline.model}")
        print(f"Device:       {experiment.baseline.device}")
        print(
            f"Intervention: {experiment.mode} replacement of L{layer}H{head} "
            "at all token positions"
        )
        print(f"Target token: {experiment.target.token!r} (id {experiment.target.token_id})")
        print("\nTarget measurement")
        print(f"Baseline probability: {experiment.target.probability:>9.4%}")
        print(f"Ablated probability:  {experiment.ablated_target.probability:>9.4%}")
        print(f"Probability effect:   {experiment.probability_delta * 100:>+9.4f} percentage points")
        print(f"Logit effect:         {experiment.logit_delta:>+9.4f}")
        print("\nTop predictions after ablation")
        for prediction in experiment.ablated_predictions:
            print(_format_prediction(prediction))
        return 0

    report = predictor.predict(args.prompt, args.top_k, args.layers)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"Model:  {report.model}")
    print(f"Device: {report.device}")
    print(f"Tokens: {' | '.join(report.input_tokens)}")
    print("\nFinal next-token prediction")
    for prediction in report.predictions:
        print(_format_prediction(prediction))

    if report.layers:
        print("\nRaw logit-lens trace")
        for layer in report.layers:
            compact = ", ".join(
                f"{prediction.token!r} {prediction.probability:.1%}"
                for prediction in layer.predictions
            )
            print(f"Layer {layer.layer:>2}: {compact}")
    return 0
