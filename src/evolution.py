import time

import numpy as np

from .environment import Budget, evaluate
from .fitness import fitness_scores, population_statistics


def train(config, run_seed, training_seeds, algorithm="ncl"):
    from .neural_network import NeuralNetwork

    initial_generator = np.random.default_rng(run_seed)
    parent_generator = np.random.default_rng(run_seed + 1000000)
    mutation_generator = np.random.default_rng(run_seed + 2000000)
    random_search_generator = np.random.default_rng(run_seed + 3000000)
    probe_generator = np.random.default_rng(run_seed + 4000000)
    population = [NeuralNetwork.random(initial_generator, config["hidden_neurons"],
                                       config["initial_weight_scale"])
                  for _ in range(config["population_size"])]
    budget = Budget()
    start_time = time.perf_counter()
    reward_rows, initial_observations = [], []
    for network in population:
        rewards, observations = evaluate(network, training_seeds, config, budget, collect=True)
        reward_rows.append(rewards)
        initial_observations.extend(observations)
    initial_observations = np.asarray(initial_observations)
    probe_indices = probe_generator.choice(len(initial_observations),
                                            min(config["probe_size"], len(initial_observations)), replace=False)
    probes = initial_observations[probe_indices]
    reward_matrix = np.asarray(reward_rows)
    identifiers = list(range(len(population)))
    next_identifier = len(population)
    history, audit, snapshots = [], [], {}
    fitness_recomputations = 0
    beta = 0.0 if algorithm == "random_search" else config["sharing_beta"]

    for generation in range(config["generations"] + 1):
        if generation:
            parent_indices = parent_generator.choice(len(population), config["offspring_per_generation"], replace=False)
            offspring = []
            for parent_index in parent_indices:
                if algorithm == "random_search":
                    child = NeuralNetwork.random(random_search_generator, config["hidden_neurons"],
                                                 config["initial_weight_scale"])
                else:
                    child = population[parent_index].mutate(mutation_generator, config["mutation_probability"],
                                                             config["mutation_strength"])
                offspring.append(child)
            child_rewards = [evaluate(child, training_seeds, config, budget)[0] for child in offspring]
            population += offspring
            reward_matrix = np.vstack([reward_matrix, child_rewards])
            identifiers += list(range(next_identifier, next_identifier + len(offspring)))
            next_identifier += len(offspring)

        # Cached raw rewards remain valid; sharing and thresholds depend on ALL current candidates.
        fitness, sharing = fitness_scores(reward_matrix, beta, config["success_fraction"], config["max_episode_steps"])
        fitness_recomputations += len(population)
        selected_indices = np.argsort(-fitness, kind="stable")[:config["population_size"]]
        selected_identifiers = {identifiers[index] for index in selected_indices}
        for candidate_index, identifier in enumerate(identifiers):
            audit.append({"generation": generation, "candidate_id": identifier,
                          "episode_rewards": reward_matrix[candidate_index].tolist(),
                          "mean_reward": float(reward_matrix[candidate_index].mean()),
                          "fitness": float(fitness[candidate_index]), "sharing": float(sharing[candidate_index]),
                          "sharing_contribution": float(beta * sharing[candidate_index]),
                          "selected": identifier in selected_identifiers})
        population = [population[index] for index in selected_indices]
        reward_matrix = reward_matrix[selected_indices]
        identifiers = [identifiers[index] for index in selected_indices]
        # Log survivor fitness in its own population context, separately from candidate selection fitness.
        fitness, sharing = fitness_scores(reward_matrix, beta, config["success_fraction"], config["max_episode_steps"])
        fitness_recomputations += len(population)
        history.append({"generation": generation, "unique_network_evaluations": next_identifier,
                        "training_episodes": budget.episodes, "training_steps": budget.steps,
                        "best_fitness": float(fitness.max()), "mean_fitness": float(fitness.mean()),
                        "best_reward": float(reward_matrix.mean(axis=1).max()),
                        "mean_reward": float(reward_matrix.mean()), "mean_sharing": float(sharing.mean()),
                        "mean_sharing_contribution": float(beta * sharing.mean()),
                        **population_statistics(population, reward_matrix, probes)})
        if generation in {0, config["generations"] // 2, config["generations"]}:
            best_index = int(np.argmax(reward_matrix.mean(axis=1)))
            snapshots[str(generation)] = population[best_index].genome.copy()
        if generation % 10 == 0 or generation == config["generations"]:
            print(f"{algorithm} seed={run_seed} generation={generation}: "
                  f"best={history[-1]['best_reward']:.1f}, mean={history[-1]['mean_reward']:.1f}", flush=True)
    return {"population": population, "training_rewards": reward_matrix, "history": history,
            "audit": audit, "probes": probes, "snapshots": snapshots,
            "budget": {**budget.as_dict(), "unique_network_evaluations": next_identifier,
                       "fitness_individual_computations": fitness_recomputations,
                       "fitness_population_calls": 2 * (config["generations"] + 1),
                       "pretraining_episodes": 0, "seconds": time.perf_counter() - start_time}}
