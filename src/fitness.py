import numpy as np


def fitness_scores(reward_matrix, beta=0.3, success_fraction=0.8, reward_scale=500):
    """Control adaptation of classification sharing, not the paper's NCL loss."""
    reward_matrix = np.asarray(reward_matrix, dtype=float)
    if reward_matrix.ndim != 2 or min(reward_matrix.shape) < 1:
        raise ValueError("Expected nonempty matrix: networks x trials")
    thresholds = success_fraction * reward_matrix.max(axis=0)
    successes = (reward_matrix >= thresholds) & (reward_matrix > 0)
    successful_counts = successes.sum(axis=0)
    sharing = (successes / np.maximum(1, successful_counts)).mean(axis=1)
    fitness = reward_matrix.mean(axis=1) / reward_scale + beta * sharing
    return fitness, sharing


def population_statistics(population, reward_matrix, probes):
    actions = np.array([np.argmax(network.forward(probes), axis=-1) for network in population])
    disagreements, correlations = [], []
    for first_index in range(len(population)):
        for second_index in range(first_index + 1, len(population)):
            disagreements.append(float(np.mean(actions[first_index] != actions[second_index])))
            first_rewards, second_rewards = reward_matrix[first_index], reward_matrix[second_index]
            if np.std(first_rewards) > 0 and np.std(second_rewards) > 0:
                correlations.append(float(np.corrcoef(first_rewards, second_rewards)[0, 1]))
    genomes = np.array([network.genome for network in population])
    return {"behavior_disagreement": float(np.mean(disagreements)) if disagreements else 0.0,
            "reward_profile_std": float(np.std(reward_matrix, axis=0).mean()),
            "reward_correlation": float(np.mean(correlations)) if correlations else None,
            "defined_correlation_pairs": len(correlations),
            "weight_norm_mean": float(np.linalg.norm(genomes, axis=1).mean()),
            "weight_std": float(genomes.std()), "weight_abs_max": float(np.abs(genomes).max())}
