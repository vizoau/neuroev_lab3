import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .ensemble import Ensemble
from .environment import run_episode
from .neural_network import NeuralNetwork
from .utils import write_json


def read_history(record):
    with (Path(record["metrics_path"]) / "history.csv").open(encoding="utf-8") as stream:
        return [{key: float(value) if value else np.nan for key, value in row.items()}
                for row in csv.DictReader(stream)]


def create_figures(records, output_root="."):
    figure_directory = Path(output_root) / "results" / "figures"
    figure_directory.mkdir(parents=True, exist_ok=True)
    histories = {record["run_id"]: read_history(record) for record in records}
    dpi = records[0]["config"]["figure_dpi"]

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(figure_directory / f"{name}.png", dpi=dpi)
        plt.close(figure)

    for record in records:
        history = histories[record["run_id"]]
        generations = [row["generation"] for row in history]
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        for axis, best, mean, label in [(axes[0], "best_fitness", "mean_fitness", "Fitness (dimensionless)"),
                                         (axes[1], "best_reward", "mean_reward", "Return (steps)")]:
            axis.plot(generations, [row[best] for row in history], label="Best survivor")
            axis.plot(generations, [row[mean] for row in history], label="Survivor mean")
            axis.set(xlabel="Generation", ylabel=label)
            axis.grid(alpha=0.25)
            axis.legend()
        figure.suptitle(f"{record['run_id']}: beta={record['config']['sharing_beta']}, "
                       f"sigma={record['config']['mutation_strength']}, probability={record['config']['mutation_probability']}")
        save(figure, f"learning_{record['run_id']}")
        figure, axes = plt.subplots(1, 3, figsize=(14, 4))
        for axis, keys, label in [
            (axes[0], ["weight_norm_mean", "weight_abs_max"], "Weight magnitude"),
            (axes[1], ["behavior_disagreement", "weight_std"], "Disagreement / parameter std"),
            (axes[2], ["reward_profile_std"], "Return profile std (steps)")]:
            for key in keys:
                axis.plot(generations, [row[key] for row in history], label=key)
            axis.set(xlabel="Generation", ylabel=label)
            axis.legend(fontsize=8)
            axis.grid(alpha=0.25)
        figure.suptitle(f"Parameter and behavior dynamics: {record['run_id']} "
                       f"(fixed 4-{record['config']['hidden_neurons']}-2 topology)")
        save(figure, f"dynamics_{record['run_id']}")
        plot_snapshots(record, figure_directory, dpi)

    for comparison, alternative, title in [
        ("baseline", "random_search", "NCL vs Random Search: equal network-evaluation budget"),
        ("ablation", "no_sharing", "Sharing ablation: beta=0.3 vs beta=0"),
        ("mutation_strength", "mutation_strength", "Mutation strength: sigma=0.15 vs sigma=0.50"),
        ("mutation_probability", "mutation_probability", "Mutation probability: 0.10 vs 0.50"),
        ("sharing_beta", "sharing_beta", "Sharing weight: beta=0, beta=0.3 and increased beta")]:
        experiments = ["no_sharing", "ncl", alternative] if alternative == "sharing_beta" else ["ncl", alternative]
        matching = [record for record in records if record["experiment"] in experiments]
        if not any(record["experiment"] == alternative for record in matching):
            continue
        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        bar_width = 0.8 / len(experiments)
        for experiment_index, experiment in enumerate(experiments):
            experiment_records = [record for record in matching if record["experiment"] == experiment]
            if not experiment_records:
                continue
            evaluations = [row["unique_network_evaluations"]
                           for row in histories[experiment_records[0]["run_id"]]]
            for axis, metric in [(axes[0], "best_reward"), (axes[1], "behavior_disagreement")]:
                trajectories = np.array([[row[metric] for row in histories[record["run_id"]]]
                                         for record in experiment_records])
                average = trajectories.mean(axis=0)
                deviation = trajectories.std(axis=0)
                label = f"{experiment} ({len(experiment_records)} seeds)"
                if alternative == "sharing_beta":
                    label = f"beta={experiment_records[0]['config']['sharing_beta']} ({len(experiment_records)} seeds)"
                line, = axis.plot(evaluations, average, label=label)
                axis.fill_between(evaluations, average - deviation, average + deviation,
                                  color=line.get_color(), alpha=0.15)
            positions = np.arange(3) + (experiment_index - (len(experiments) - 1) / 2) * bar_width
            values = np.array([[record["test"][method]["mean"] for method in ["single", "vote", "mean"]]
                               for record in experiment_records])
            axes[2].bar(positions, values.mean(axis=0), yerr=values.std(axis=0), width=bar_width, label=label)
            for value_row in values:
                axes[2].scatter(positions, value_row, s=15, color="black", zorder=3)
        axes[0].set(xlabel="Evaluated networks", ylabel="Best training return (steps)")
        axes[1].set(xlabel="Evaluated networks", ylabel="Action disagreement fraction")
        axes[2].set(xticks=np.arange(3), xticklabels=["Single", "Vote", "Mean"], ylabel="Test return (steps)")
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend(fontsize=7)
        figure.suptitle(title + "; bands/bars: std across seeds; dots: individual runs")
        save(figure, comparison)

    ncl_records = [record for record in records if record["experiment"] == "ncl"]
    if ncl_records:
        columns = min(3, len(ncl_records))
        rows = (len(ncl_records) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows), squeeze=False)
        for axis, record in zip(axes.flat, ncl_records):
            positions = np.arange(3)
            for shift, key, label in [(-0.18, "test", "Clean"), (0.18, "noisy_test", "Angle noise std=0.02 rad")]:
                axis.bar(positions + shift, [record[key][method]["mean"] for method in ["single", "vote", "mean"]],
                         width=0.36, label=label)
            axis.set(xticks=positions, xticklabels=["Single", "Vote", "Mean"], ylabel="Test return (steps)",
                     title=f"NCL seed={record['seed']}; paired initial conditions")
            axis.legend(fontsize=8)
        for axis in list(axes.flat)[len(ncl_records):]:
            axis.set_visible(False)
        save(figure, "robustness")
    experiments = list(dict.fromkeys(record["experiment"] for record in records))
    figure, axis = plt.subplots(figsize=(12, 5))
    positions = np.arange(len(experiments))
    for offset, method in enumerate(["single", "vote", "mean"]):
        values_by_experiment = [[record["test"][method]["mean"] for record in records
                                 if record["experiment"] == experiment] for experiment in experiments]
        method_positions = positions + (offset - 1) * 0.25
        axis.bar(method_positions, [np.mean(values) for values in values_by_experiment],
                 yerr=[np.std(values) for values in values_by_experiment], width=0.25, label=method)
        for position, values in zip(method_positions, values_by_experiment):
            axis.scatter(np.full(len(values), position), values, s=12, color="black", alpha=0.5, zorder=3)
    axis.set(xticks=positions, xticklabels=experiments, ylabel="Test return (steps)",
             title="Single vs ensembles: means and std across seeds; dots: individual runs")
    axis.tick_params(axis="x", rotation=55, labelsize=8)
    axis.legend()
    save(figure, "single_vs_ensemble")


def plot_snapshots(record, figure_directory, dpi):
    path = Path(record["models"]["single"]).parent / "snapshots.npz"
    with np.load(path, allow_pickle=False) as snapshots:
        stages = sorted(snapshots.files, key=int)
        figure, axes = plt.subplots(2, len(stages), figsize=(5 * len(stages), 7), squeeze=False)
        for column, stage in enumerate(stages):
            network = NeuralNetwork(snapshots[stage], record["config"]["hidden_neurons"])
            axis = axes[0, column]
            layers = [4, network.hidden_neurons, 2]
            coordinates = [np.linspace(0.05, 0.95, count) for count in layers]
            for layer_index, weights in enumerate([network.input_weights, network.output_weights]):
                for source_index in range(weights.shape[0]):
                    for target_index in range(weights.shape[1]):
                        weight = weights[source_index, target_index]
                        axis.plot([layer_index, layer_index + 1],
                                  [coordinates[layer_index][source_index], coordinates[layer_index + 1][target_index]],
                                  color="tab:blue" if weight >= 0 else "tab:red",
                                  linewidth=0.3 + min(abs(weight), 2), alpha=0.5)
            for layer_index, positions in enumerate(coordinates):
                axis.scatter(np.full(len(positions), layer_index), positions, s=65, color="black", zorder=3)
            complexity = network.complexity()
            axis.set(title=f"Generation {stage}: {complexity['parameters']} parameters, {complexity['connections']} edges",
                     xticks=[0, 1, 2], xticklabels=["Inputs (4)", f"tanh ({network.hidden_neurons})", "Scores (2)"], yticks=[])
            axes[1, column].hist(network.genome, bins=15, color="tab:blue", edgecolor="white")
            axes[1, column].set(xlabel="Parameter value (includes biases)", ylabel="Count",
                                title=f"L2 norm={np.linalg.norm(network.genome):.2f}")
        figure.suptitle(f"Training-best network snapshots: {record['run_id']} (blue positive / red negative)")
        figure.tight_layout()
        figure.savefig(figure_directory / f"network_{record['run_id']}.png", dpi=dpi)
        plt.close(figure)


def create_demo(policy, config, output_prefix, noise_std=0.0):
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    episode = run_episode(policy, config["demo_seed"], config["max_episode_steps"], noise_std,
                          config["noise_seed_start"] + config["demo_seed"], collect=True, render=True,
                          frame_stride=config["demo_frame_stride"])
    frames = [Image.fromarray(frame) for frame in episode.pop("frames")]
    frames[0].save(output_prefix.with_suffix(".gif"), save_all=True, append_images=frames[1:],
                   duration=20 * config["demo_frame_stride"], loop=0)
    frames[0].save(output_prefix.with_suffix(".png"))
    selected_frames = [frames[0], frames[len(frames) // 2], frames[-1]]
    contact_sheet = Image.new("RGB", (selected_frames[0].width * 3, selected_frames[0].height), "white")
    for frame_index, frame in enumerate(selected_frames):
        contact_sheet.paste(frame, (frame_index * frame.width, 0))
    contact_sheet.save(Path(str(output_prefix) + "_frames.png"))
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    observations = np.asarray(episode["observations"])
    axes[0].plot(observations[:, 0], label="Cart position (m)")
    axes[0].plot(observations[:, 2], label="Observed pole angle (rad)")
    axes[0].set(ylabel="Observed value", title=f"Return={episode['reward']:.0f}, angle noise std={noise_std} rad")
    axes[0].legend()
    axes[1].step(np.arange(len(episode["actions"])), episode["actions"], where="post")
    axes[1].set(xlabel="Environment step (20 ms)", ylabel="Action", yticks=[0, 1])
    figure.tight_layout()
    figure.savefig(Path(str(output_prefix) + "_trajectory.png"), dpi=config["figure_dpi"])
    plt.close(figure)
    np.savez_compressed(output_prefix.with_suffix(".npz"), observations=episode.pop("observations"),
                        actions=episode.pop("actions"), rewards=episode.pop("rewards"))
    write_json(output_prefix.with_suffix(".json"), {**episode, "seed": config["demo_seed"],
                                                   "noise_std": noise_std,
                                                   "noise_seed": config["noise_seed_start"] + config["demo_seed"]})
    return episode["reward"]


def create_research_assets(records, output_root="."):
    output_root = Path(output_root)
    failures = []
    for record in records:
        for method, metrics in record["test"].items():
            if metrics["mean"] < record["config"]["success_reward"]:
                failures.append({"run_id": record["run_id"], "case": "below_success_threshold", "method": method,
                                 "mean": metrics["mean"], "minimum": metrics["min"],
                                 "config": record["config"], "model": record["models"][method],
                                 "evidence": record["metrics_path"],
                                 "possible_cause": "Finite search budget, fixed training trials and/or incompatible ensemble actions; causal attribution not established.",
                                 "correction_attempt": "No post-test retuning; predefined ablation and mutation comparisons retained."})
        if record["noisy_test"]:
            for method, metrics in record["noisy_test"].items():
                clean_mean = record["test"][method]["mean"]
                if metrics["mean"] < clean_mean:
                    failures.append({"run_id": record["run_id"], "case": "angle_noise_degradation", "method": method,
                                     "clean_mean": clean_mean, "noisy_mean": metrics["mean"],
                                     "config": record["config"], "model": record["models"][method],
                                     "evidence": record["metrics_path"],
                                     "possible_cause": "Changed action boundaries under observation noise; model not trained for noisy observations.",
                                     "correction_attempt": "No retraining, as required by the robustness protocol."})
    # Reproduce two different unsuccessful runs/scenarios with saved weights; no optimization follows.
    diagnostic_keys = set()
    diagnostic_count = 0
    for failure in failures:
        diagnostic_key = (failure["run_id"], failure["case"])
        if diagnostic_key in diagnostic_keys or diagnostic_count >= 2:
            continue
        diagnostic_keys.add(diagnostic_key)
        record = next(record for record in records if record["run_id"] == failure["run_id"])
        noisy = failure["case"] == "angle_noise_degradation"
        metrics = record["noisy_test" if noisy else "test"][failure["method"]]
        worst_index = int(np.argmin(metrics["rewards"]))
        diagnostic_config = dict(record["config"], demo_seed=record["test_seeds"][worst_index])
        prefix = output_root / "results" / "demonstrations" / f"failure_{diagnostic_count + 1}"
        observed_reward = create_demo(Ensemble.load(failure["model"]), diagnostic_config, prefix,
                                      record["config"]["observation_noise_std"] if noisy else 0.0)
        failure.update(diagnostic_seed=diagnostic_config["demo_seed"], diagnostic_reward=observed_reward,
                       reproduces_saved_episode=observed_reward == metrics["rewards"][worst_index],
                       demonstration=str(prefix.with_suffix(".gif")),
                       trajectory_plot=str(Path(str(prefix) + "_trajectory.png")),
                       comparison_plot=str(output_root / "results" / "figures" / "single_vs_ensemble.png"))
        diagnostic_count += 1
    write_json(output_root / "results" / "failure_cases.json", failures)
    ncl_records = [record for record in records if record["experiment"] == "ncl"]
    for record in ncl_records:
        config = record["config"]
        prefix = output_root / "results" / "demonstrations" / record["run_id"]
        with np.load(Path(record["models"]["single"]).parent / "snapshots.npz", allow_pickle=False) as snapshots:
            create_demo(NeuralNetwork(snapshots["0"], config["hidden_neurons"]), config, Path(str(prefix) + "_initial"))
        selected = Ensemble.load(record["selected_model"])
        create_demo(selected, config, Path(str(prefix) + "_trained"))
        create_demo(selected, config, Path(str(prefix) + "_noisy"), config["observation_noise_std"])
    # A genuinely untrained random network, unlike the best of the initial population.
    if ncl_records:
        config = ncl_records[0]["config"]
        untrained = NeuralNetwork.random(np.random.default_rng(config["training_seeds"][0]),
                                         config["hidden_neurons"], config["initial_weight_scale"])
        create_demo(untrained, config, output_root / "results" / "demonstrations" / "untrained")
