from dataclasses import dataclass

import gymnasium as gym
import numpy as np


@dataclass
class Budget:
    episodes: int = 0
    steps: int = 0
    reset_calls: int = 0
    step_calls: int = 0

    def as_dict(self):
        return vars(self).copy()


def run_episode(policy, seed=None, max_steps=500, noise_std=0.0, noise_seed=0,
                budget=None, collect=False, render=False, frame_stride=3, environment=None):
    owned_environment = environment is None
    if owned_environment:
        environment = gym.make("CartPole-v1", max_episode_steps=max_steps,
                               render_mode="rgb_array" if render else None)
    noise_generator = np.random.default_rng(noise_seed)
    observations, actions, rewards, frames = [], [], [], []
    total_reward = 0.0
    terminated = truncated = False
    try:
        observation, _ = environment.reset(seed=seed)
        if budget is not None:
            budget.episodes += 1
            budget.reset_calls += 1
        for step_index in range(max_steps):
            agent_observation = observation.copy()
            if noise_std:
                # Only the observed angle is changed; the simulator state is untouched.
                agent_observation[2] += noise_generator.normal(0, noise_std)
            if collect:
                observations.append(agent_observation.copy())
            if render and step_index % frame_stride == 0:
                frames.append(environment.render())
            action = policy.act(agent_observation)
            observation, reward, terminated, truncated, _ = environment.step(action)
            total_reward += float(reward)
            if budget is not None:
                budget.steps += 1
                budget.step_calls += 1
            if collect:
                actions.append(action)
                rewards.append(reward)
            if terminated or truncated:
                break
        return {"reward": total_reward, "terminated": bool(terminated), "truncated": bool(truncated),
                "observations": observations, "actions": actions, "rewards": rewards, "frames": frames}
    finally:
        if owned_environment:
            environment.close()


def evaluate(policy, seeds, config, budget=None, noise_std=0.0, collect=False):
    episode_rewards, observations = [], []
    environment = gym.make("CartPole-v1", max_episode_steps=config["max_episode_steps"])
    try:
        for seed in seeds:
            episode = run_episode(policy, seed, config["max_episode_steps"], noise_std,
                                  config["noise_seed_start"] + seed, budget, collect, environment=environment)
            episode_rewards.append(episode["reward"])
            observations.extend(episode["observations"])
    finally:
        environment.close()
    return np.array(episode_rewards), np.array(observations)
