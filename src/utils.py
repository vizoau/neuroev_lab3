import csv
import json
from pathlib import Path

import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_config(path="config.json", quick=False):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if quick:
        config.update(population_size=6, generations=3, offspring_per_generation=3,
                      training_episodes_per_network=2, ensemble_size=2, probe_size=64)
    for name in ["population_size", "offspring_per_generation", "hidden_neurons",
                 "training_episodes_per_network", "ensemble_size", "validation_episodes",
                 "test_episodes", "probe_size", "max_episode_steps", "kmeans_n_init"]:
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["generations"] < 1:
        raise ValueError("generations must be positive")
    if config["offspring_per_generation"] > config["population_size"]:
        raise ValueError("Parents are sampled without replacement: offspring <= population")
    if config["ensemble_size"] > config["population_size"]:
        raise ValueError("ensemble_size must not exceed population_size")
    for name in ["mutation_probability", "success_fraction"]:
        if not 0 <= config[name] <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    for name in ["mutation_strength", "initial_weight_scale", "sharing_beta", "observation_noise_std"]:
        if not np.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    return config


def matching_run_config(saved_config, requested_config):
    # Comparison settings schedule runs; each run already has its active parameters.
    schedule_settings = {"training_seeds", "sharing_beta_comparison",
                         "mutation_strength_comparison", "mutation_probability_comparison"}
    saved_settings = {name: value for name, value in saved_config.items() if name not in schedule_settings}
    requested_settings = {name: value for name, value in requested_config.items() if name not in schedule_settings}
    return saved_settings == requested_settings


def episode_seeds(config, run_seed):
    training = list(range(config["training_seed_start"] + run_seed * 100,
                          config["training_seed_start"] + run_seed * 100 + config["training_episodes_per_network"]))
    validation = list(range(config["validation_seed_start"], config["validation_seed_start"] + config["validation_episodes"]))
    testing = list(range(config["test_seed_start"], config["test_seed_start"] + config["test_episodes"]))
    if set(training) & set(validation) or set(training) & set(testing) or set(validation) & set(testing):
        raise ValueError("Training, validation and test seeds must not intersect")
    return training, validation, testing
