import time
from pathlib import Path

import numpy as np

from .ensemble import build_ensembles
from .environment import Budget, evaluate
from .evolution import train
from .utils import episode_seeds, write_csv, write_json


def reward_metrics(rewards, max_steps=500):
    rewards = np.asarray(rewards, dtype=float)
    return {"mean": float(rewards.mean()), "std": float(rewards.std()), "min": float(rewards.min()),
            "max": float(rewards.max()), "full_length_fraction": float(np.mean(rewards >= max_steps)),
            "episodes": int(rewards.size), "rewards": rewards.tolist()}


def run_experiment(config, run_seed, name, output_root=".", algorithm="ncl"):
    start_time = time.perf_counter()
    output_root = Path(output_root)
    run_id = f"{name}_seed_{run_seed}"
    metrics_directory = output_root / "results" / "metrics" / run_id
    model_directory = output_root / "models" / run_id
    model_directory.mkdir(parents=True, exist_ok=True)
    training_seeds, validation_seeds, testing_seeds = episode_seeds(config, run_seed)
    write_json(output_root / "results" / "configs" / f"{run_id}.json", config)
    result = train(config, run_seed, training_seeds, algorithm)
    write_csv(metrics_directory / "history.csv", result["history"])
    write_json(metrics_directory / "selection_audit.json", result["audit"])
    np.savez_compressed(model_directory / "population.npz",
                        genomes=np.stack([network.genome for network in result["population"]]),
                        probes=result["probes"], training_rewards=result["training_rewards"],
                        hidden_neurons=config["hidden_neurons"])
    np.savez_compressed(model_directory / "snapshots.npz", **result["snapshots"])
    validation_budget, test_budget, robustness_budget = Budget(), Budget(), Budget()
    validation_rewards = np.array([evaluate(network, validation_seeds, config, validation_budget)[0]
                                   for network in result["population"]])
    policies, clustering, features = build_ensembles(result["population"], result["probes"],
                                                    validation_rewards, config["ensemble_size"], run_seed,
                                                    config["kmeans_n_init"])
    validation_results = {method: reward_metrics(evaluate(policy, validation_seeds, config, validation_budget)[0],
                                                config["max_episode_steps"])
                          for method, policy in policies.items()}
    selected_method = max(validation_results, key=lambda method: validation_results[method]["mean"])
    metadata = {"run_id": run_id, "seed": run_seed, "config": config, "training_seeds": training_seeds,
                "validation_seeds": validation_seeds, "selected_method": selected_method, "clustering": clustering}
    # Lock every policy, the selected method and configuration BEFORE accessing final test outcomes.
    model_paths = {}
    for method, policy in policies.items():
        path = model_directory / f"{method}.npz"
        policy.save(path, metadata)
        model_paths[method] = str(path)
    policies[selected_method].save(model_directory / "selected.npz", metadata)
    write_json(metrics_directory / "selection.json", metadata)
    test_results = {method: reward_metrics(evaluate(policy, testing_seeds, config, test_budget)[0],
                                         config["max_episode_steps"])
                    for method, policy in policies.items()}
    noisy_results = {}
    if name == "ncl":
        noisy_results = {method: reward_metrics(evaluate(policy, testing_seeds, config, robustness_budget,
                                                         noise_std=config["observation_noise_std"])[0],
                                                config["max_episode_steps"])
                         for method, policy in policies.items()}
    write_json(metrics_directory / "validation_population_rewards.json", validation_rewards.tolist())
    write_json(metrics_directory / "clustering.json", clustering)
    np.savez_compressed(metrics_directory / "cluster_features.npz", features=features)
    record = {"run_id": run_id, "experiment": name, "algorithm": algorithm, "seed": run_seed,
              "config": config, "training_seeds": training_seeds, "validation_seeds": validation_seeds,
              "test_seeds": testing_seeds, "noise_seeds": [config["noise_seed_start"] + seed for seed in testing_seeds],
              "budget": {"training": result["budget"], "validation": validation_budget.as_dict(),
                         "test": test_budget.as_dict(), "robustness": robustness_budget.as_dict()},
              "validation": validation_results, "test": test_results, "noisy_test": noisy_results,
              "selected_method": selected_method,
              "success": test_results[selected_method]["mean"] >= config["success_reward"],
              "models": model_paths, "selected_model": str(model_directory / "selected.npz"),
              "clustering": clustering, "complexity": result["population"][0].complexity(),
              "metrics_path": str(metrics_directory), "figures_path": str(output_root / "results" / "figures"),
              "seconds": time.perf_counter() - start_time}
    write_json(metrics_directory / "result.json", record)
    print(f"{run_id}: test { {method: round(metrics['mean'], 2) for method, metrics in test_results.items()} }, "
          f"selected={selected_method}", flush=True)
    return record
