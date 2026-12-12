from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NeuralNetwork:
    """Genome order: input weights, hidden biases, output weights, output biases."""

    genome: np.ndarray
    hidden_neurons: int = 8

    def __post_init__(self):
        self.genome = np.asarray(self.genome, dtype=float).copy()
        if self.genome.shape != (7 * self.hidden_neurons + 2,):
            raise ValueError("Genome does not match architecture 4 -> hidden -> 2")
        if not np.isfinite(self.genome).all():
            raise ValueError("Network parameters must be finite")
        boundary = 4 * self.hidden_neurons
        self.input_weights = self.genome[:boundary].reshape(4, self.hidden_neurons)
        self.hidden_bias = self.genome[boundary:boundary + self.hidden_neurons]
        boundary += self.hidden_neurons
        self.output_weights = self.genome[boundary:-2].reshape(self.hidden_neurons, 2)
        self.output_bias = self.genome[-2:]

    @classmethod
    def random(cls, generator, hidden_neurons=8, scale=0.5):
        return cls(generator.normal(0, scale, 7 * hidden_neurons + 2), hidden_neurons)

    def forward(self, observations):
        observations = np.asarray(observations, dtype=float)
        if observations.ndim not in (1, 2) or observations.shape[-1] != 4:
            raise ValueError("Expected observation (4,) or batch (count, 4)")
        hidden_values = np.tanh(observations @ self.input_weights + self.hidden_bias)
        return hidden_values @ self.output_weights + self.output_bias

    def act(self, observation):
        return int(np.argmax(self.forward(observation)))

    def copy(self):
        return NeuralNetwork(self.genome.copy(), self.hidden_neurons)

    def mutate(self, generator, probability, strength):
        if not 0 <= probability <= 1 or strength < 0:
            raise ValueError("Invalid mutation parameters")
        mutation_mask = generator.random(self.genome.size) < probability
        perturbations = generator.normal(0, strength, self.genome.size)
        return NeuralNetwork(self.genome + mutation_mask * perturbations, self.hidden_neurons)

    def complexity(self):
        return {"parameters": int(self.genome.size), "neurons": 4 + self.hidden_neurons + 2,
                "connections": 6 * self.hidden_neurons, "biases": self.hidden_neurons + 2}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, genome=self.genome, hidden_neurons=self.hidden_neurons)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["genome"], int(data["hidden_neurons"]))
