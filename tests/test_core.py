import numpy as np
import pytest

from src.ensemble import Ensemble, build_ensembles
from src.environment import Budget, run_episode
from src.evolution import train
from src.fitness import fitness_scores, population_statistics
from src.neural_network import NeuralNetwork
from src.utils import episode_seeds, load_config, matching_run_config


def test_resume_allows_extended_seed_list_but_rejects_changed_settings():
    config = load_config()
    saved_config = {**config, "training_seeds": [42, 123]}
    assert matching_run_config(saved_config, config)
    assert not matching_run_config(saved_config, {**config, "sharing_beta": 0.0})
    assert not matching_run_config(saved_config, {**config, "generations": config["generations"] + 1})
    previous_config = {name: value for name, value in saved_config.items() if name != "sharing_beta_comparison"}
    assert matching_run_config(previous_config, config)
    assert matching_run_config(config, {**config, "sharing_beta_comparison": 1.0})
    assert not matching_run_config(config, {**config, "mutation_strength": 0.5})


def test_network_shapes_and_action():
    network = NeuralNetwork.random(np.random.default_rng(1))
    assert network.forward(np.zeros(4)).shape == (2,)
    assert network.forward(np.zeros((7, 4))).shape == (7, 2)
    assert network.act(np.zeros(4)) in (0, 1)
    assert network.complexity() == {"parameters": 58, "neurons": 14, "connections": 48, "biases": 10}
    with pytest.raises(ValueError):
        network.forward(np.zeros(3))


def test_mutation_and_copy():
    network = NeuralNetwork.random(np.random.default_rng(1))
    original = network.genome.copy()
    changed = network.mutate(np.random.default_rng(2), 1, 0.15)
    assert not np.array_equal(original, changed.genome)
    np.testing.assert_array_equal(original, network.genome)
    unchanged = network.mutate(np.random.default_rng(2), 0, 0.15)
    np.testing.assert_array_equal(original, unchanged.genome)
    copied = network.copy()
    copied.genome[0] += 1
    np.testing.assert_array_equal(original, network.genome)


def test_hand_computed_sharing():
    # Trial 1: two specialists, trial 2: one. Sharing = [1/4, 3/4, 0].
    rewards = [[500, 0], [500, 500], [0, 0]]
    fitness, sharing = fitness_scores(rewards)
    np.testing.assert_allclose(sharing, [0.25, 0.75, 0])
    np.testing.assert_allclose(fitness, [0.575, 1.225, 0])


def test_population_change_requires_recomputation():
    previous, _ = fitness_scores([[500, 500]])
    updated, _ = fitness_scores([[500, 500], [500, 500]])
    assert previous[0] == pytest.approx(1.3)
    assert updated[0] == pytest.approx(1.15)
    # Added stronger network also changes the adaptive success threshold.
    _, sharing = fitness_scores([[100], [500]])
    np.testing.assert_allclose(sharing, [0, 1])


def test_save_load_preserves_predictions(tmp_path):
    network = NeuralNetwork.random(np.random.default_rng(1))
    path = tmp_path / "network.npz"
    network.save(path)
    observations = np.random.default_rng(2).normal(size=(20, 4))
    np.testing.assert_array_equal(network.forward(observations), NeuralNetwork.load(path).forward(observations))
    ensemble = Ensemble([network, network.copy()], [1, 2], "mean")
    ensemble.save(tmp_path / "ensemble.npz", {"seed": 1})
    loaded = Ensemble.load(tmp_path / "ensemble.npz")
    assert [ensemble.act(observation) for observation in observations] == [loaded.act(observation) for observation in observations]


def test_clusters_and_degenerate_population():
    generator = np.random.default_rng(4)
    population = [NeuralNetwork.random(generator) for _ in range(6)]
    probes = generator.normal(size=(30, 4))
    policies, details, features = build_ensembles(population, probes, np.ones((6, 2)), 3, 42)
    assert len(policies["vote"].networks) == 3
    assert features.shape == (6, 60)
    policies, details, _ = build_ensembles([population[0].copy() for _ in range(4)], probes,
                                         np.ones((4, 2)), 4, 42)
    assert details["actual_clusters"] == 1
    assert details["reduced_clusters"]


def test_voting_tie_uses_best_member():
    left = NeuralNetwork(np.zeros(58))
    right = left.copy()
    right.output_bias[1] = 1
    assert Ensemble([right, left]).act(np.zeros(4)) == 1
    assert Ensemble([left, right]).act(np.zeros(4)) == 0


def test_episode_stops_and_counts():
    network = NeuralNetwork(np.zeros(58))
    budget = Budget()
    episode = run_episode(network, seed=5, max_steps=5, collect=True, budget=budget)
    assert episode["truncated"]
    assert episode["reward"] == 5
    assert len(episode["actions"]) == 5
    assert budget.as_dict() == {"episodes": 1, "steps": 5, "reset_calls": 1, "step_calls": 5}
    episode = run_episode(network, seed=5)
    assert episode["terminated"]
    assert episode["reward"] < 500


def test_seed_and_noise_reproducibility():
    network = NeuralNetwork.random(np.random.default_rng(42))
    first = run_episode(network, seed=123, noise_std=0.02, noise_seed=12, collect=True)
    second = run_episode(network, seed=123, noise_std=0.02, noise_seed=12, collect=True)
    assert first["reward"] == second["reward"]
    np.testing.assert_array_equal(first["observations"], second["observations"])


def test_noise_changes_only_observed_angle():
    class FixedEnvironment:
        def __init__(self):
            self.state = np.array([0.1, 0.2, 0.3, 0.4])

        def reset(self, seed=None):
            return self.state, {}

        def step(self, action):
            return self.state, 1.0, True, False, {}

    environment = FixedEnvironment()
    original_state = environment.state.copy()
    episode = run_episode(NeuralNetwork(np.zeros(58)), seed=1, noise_std=0.02,
                          noise_seed=2, collect=True, environment=environment)
    observed = episode["observations"][0]
    np.testing.assert_array_equal(environment.state, original_state)
    np.testing.assert_array_equal(observed[[0, 1, 3]], original_state[[0, 1, 3]])
    assert observed[2] != original_state[2]


def test_integration_and_training_reproducibility():
    config = load_config(quick=True)
    config.update(population_size=4, offspring_per_generation=2, generations=2,
                  max_episode_steps=30, training_episodes_per_network=2)
    training_seeds, validation_seeds, testing_seeds = episode_seeds(config, 42)
    assert not set(training_seeds) & set(validation_seeds + testing_seeds)
    first = train(config, 42, training_seeds)
    second = train(config, 42, training_seeds)
    assert first["history"] == second["history"]
    np.testing.assert_array_equal(first["population"][0].genome, second["population"][0].genome)
    assert first["budget"]["unique_network_evaluations"] == 8
    assert first["budget"]["episodes"] == 16
    assert len(first["audit"]) == 16
    statistics = population_statistics(first["population"], np.ones((4, 2)), first["probes"])
    assert statistics["reward_correlation"] is None
