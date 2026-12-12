import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .neural_network import NeuralNetwork


def calibrated_probabilities(network, observations, scale):
    outputs = network.forward(observations) / scale
    outputs = outputs - np.max(outputs, axis=-1, keepdims=True)
    exponentials = np.exp(outputs)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


class Ensemble:
    def __init__(self, networks, scales=None, method="vote"):
        if not networks or method not in {"vote", "mean", "single"}:
            raise ValueError("Expected nonempty ensemble and valid combination method")
        self.networks = networks
        self.scales = np.ones(len(networks)) if scales is None else np.asarray(scales)
        self.method = method

    def act(self, observation):
        if self.method == "single":
            return self.networks[0].act(observation)
        if self.method == "mean":
            probabilities = [calibrated_probabilities(network, observation, scale)
                             for network, scale in zip(self.networks, self.scales)]
            return int(np.argmax(np.mean(probabilities, axis=0)))
        votes = [network.act(observation) for network in self.networks]
        right_votes = sum(votes)
        if 2 * right_votes == len(votes):
            # Members are ordered by validation quality. The strongest breaks a tie.
            return votes[0]
        return int(2 * right_votes > len(votes))

    def save(self, path, metadata=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, genomes=np.stack([network.genome for network in self.networks]),
                            hidden_neurons=self.networks[0].hidden_neurons, scales=self.scales,
                            method=self.method, metadata=json.dumps(metadata or {}, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            networks = [NeuralNetwork(genome, int(data["hidden_neurons"])) for genome in data["genomes"]]
            return cls(networks, data["scales"].copy(), str(data["method"]))


def build_ensembles(population, probes, validation_rewards, requested_size, seed, n_init=10):
    scales = []
    for network in population:
        outputs = network.forward(probes)
        # Positive per-network temperature keeps argmax and removes arbitrary logit magnitude.
        scales.append(max(float(np.sqrt(np.mean((outputs[:, 1] - outputs[:, 0]) ** 2))), 1e-8))
    features = np.array([calibrated_probabilities(network, probes, scale).ravel()
                         for network, scale in zip(population, scales)])
    distinct_count = len(np.unique(np.round(features, decimals=10), axis=0))
    actual_size = min(requested_size, distinct_count)
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=actual_size, random_state=seed, n_init=n_init).fit_predict(features)
    quality = validation_rewards.mean(axis=1)
    representatives = [int(cluster_indices[np.argmax(quality[cluster_indices])])
                       for cluster_label in np.unique(labels)
                       for cluster_indices in [np.flatnonzero(labels == cluster_label)]]
    representatives.sort(key=lambda index: -quality[index])
    members = [population[index] for index in representatives]
    member_scales = [scales[index] for index in representatives]
    best_index = int(np.argmax(quality))
    policies = {"single": Ensemble([population[best_index]], method="single"),
                "vote": Ensemble(members, member_scales, "vote"),
                "mean": Ensemble(members, member_scales, "mean")}
    details = {"requested_clusters": requested_size, "actual_clusters": len(representatives),
               "distinct_feature_vectors": distinct_count, "labels": labels.tolist(),
               "representative_indices": representatives, "best_single_index": best_index,
               "scales": scales, "reduced_clusters": len(representatives) < requested_size}
    return policies, details, features
