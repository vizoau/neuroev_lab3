import argparse
import importlib.metadata
import json
import platform
import sys
from copy import deepcopy
from pathlib import Path

from src.ensemble import Ensemble
from src.environment import Budget, evaluate
from src.evaluation import reward_metrics, run_experiment
from src.utils import load_config, matching_run_config, write_csv, write_json


def experiment_variants(config):
    variants = []
    for name, updates, algorithm in [
        ("ncl", {}, "ncl"),
        ("random_search", {}, "random_search"),
        ("no_sharing", {"sharing_beta": 0.0}, "ncl"),
        ("mutation_strength", {"mutation_strength": config["mutation_strength_comparison"]}, "ncl"),
        ("mutation_probability", {"mutation_probability": config["mutation_probability_comparison"]}, "ncl"),
        ("sharing_beta", {"sharing_beta": config.get("sharing_beta_comparison", 0.6)}, "ncl"),
    ]:
        variant = deepcopy(config)
        variant.update(updates)
        variants.append((name, variant, algorithm))
    return variants


def save_summary(records, output_root):
    import numpy as np

    aggregates = {}
    for name in sorted({record["experiment"] for record in records}):
        matching = [record for record in records if record["experiment"] == name]
        aggregates[name] = {}
        for method in ["single", "vote", "mean"]:
            means = [record["test"][method]["mean"] for record in matching]
            aggregates[name][method] = {"mean_across_seeds": float(np.mean(means)),
                                        "std_across_seeds": float(np.std(means)), "runs": len(means)}
    write_json(Path(output_root) / "results" / "experiment_summary.json",
               {"runs": records, "aggregates": aggregates,
                "interpretation": "Descriptive comparisons only; additional batches may extend previously inspected results."})
    rows = []
    for record in records:
        for method, metrics in record["test"].items():
            rows.append({"experiment": record["experiment"], "seed": record["seed"], "method": method,
                         **{key: value for key, value in metrics.items() if key != "rewards"},
                         "training_evaluations": record["budget"]["training"]["unique_network_evaluations"],
                         "training_episodes": record["budget"]["training"]["episodes"],
                         "training_steps": record["budget"]["training"]["steps"],
                         "model": record["models"][method]})
    write_csv(Path(output_root) / "results" / "metrics" / "comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description="Evolutionary NCL, variant 10, CartPole-v1")
    parser.add_argument("--mode", choices=["train", "baseline", "experiments", "evaluate", "demo", "watch", "plots"], default="train")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", default=".")
    parser.add_argument("--model", default="models/ncl_seed_42/selected.npz")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed runs with matching settings; the seed list may change")
    args = parser.parse_args()
    config = load_config(args.config, args.quick)
    if args.quick and args.output == ".":
        args.output = "quick_run"
    if args.mode == "watch":
        from src.live_view import watch_ensemble
        watch_ensemble(Ensemble.load(args.model), config, args.model,
                       seed=args.seed,
                       noise_std=config["observation_noise_std"] if args.noise else 0.0)
        return
    if args.mode == "evaluate":
        budget = Budget()
        seeds = range(config["test_seed_start"], config["test_seed_start"] + config["test_episodes"])
        rewards, _ = evaluate(Ensemble.load(args.model), seeds, config, budget,
                              noise_std=config["observation_noise_std"] if args.noise else 0.0)
        result = {"model": args.model, "noise": args.noise,
                  "metrics": reward_metrics(rewards, config["max_episode_steps"]), "budget": budget.as_dict()}
        write_json(Path(args.output) / "results" / "reevaluation.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.mode == "demo":
        from src.visualization import create_demo
        create_demo(Ensemble.load(args.model), config, Path(args.output) / "results" / "demonstrations" / "manual",
                    config["observation_noise_std"] if args.noise else 0.0)
        return
    if args.mode == "plots":
        from src.visualization import create_figures
        summary = json.loads((Path(args.output) / "results" / "experiment_summary.json").read_text(encoding="utf-8"))
        create_figures(summary["runs"], args.output)
        return
    write_json(Path(args.output) / "results" / "runtime.json",
               {"python": sys.version, "platform": platform.platform(),
                "packages": {name: importlib.metadata.version(name) for name in
                             ["numpy", "gymnasium", "scikit-learn", "matplotlib", "pytest", "pillow"]}})
    variants = experiment_variants(config)
    if args.mode == "train":
        variants = variants[:1]
    if args.mode == "baseline":
        variants = variants[1:2]
    records = []
    for name, variant, algorithm in variants:
        for seed in ([args.seed] if args.seed is not None else config["training_seeds"]):
            saved = Path(args.output) / "results" / "metrics" / f"{name}_seed_{seed}" / "result.json"
            if args.resume and saved.exists():
                record = json.loads(saved.read_text(encoding="utf-8"))
                if not matching_run_config(record["config"], variant):
                    raise ValueError(f"Saved configuration differs: {saved}")
                print(f"Reusing {saved}", flush=True)
            else:
                record = run_experiment(variant, seed, name, args.output, algorithm)
            records.append(record)
            save_summary(records, args.output)
    from src.visualization import create_figures, create_research_assets
    create_figures(records, args.output)
    create_research_assets(records, args.output)


if __name__ == "__main__":
    main()
