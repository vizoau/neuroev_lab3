import gymnasium as gym
import numpy as np
import pytest

from src.ensemble import Ensemble
from src.environment import run_episode
from src.live_view import PlaybackEpisode
from src.neural_network import NeuralNetwork


@pytest.mark.parametrize("noise_std", [0.0, 0.02])
@pytest.mark.parametrize("method", ["vote", "mean", "single"])
def test_playback_matches_evaluation_and_can_repeat(noise_std, method):
    generator = np.random.default_rng(42)
    policy = Ensemble([NeuralNetwork.random(generator) for _ in range(4)], method=method)
    expected = run_episode(policy, seed=10, max_steps=30, noise_std=noise_std,
                           noise_seed=110, collect=True)
    environment = gym.make("CartPole-v1", max_episode_steps=30)
    try:
        episode = PlaybackEpisode(policy, environment, seed=10,
                                  noise_std=noise_std, noise_seed_start=100)
        for _ in range(2):
            actual_actions = []
            while not episode.finished:
                actual_actions.append(episode.action)
                episode.step()
            assert actual_actions == expected["actions"]
            assert episode.reward == expected["reward"]
            assert episode.terminated == expected["terminated"]
            assert episode.truncated == expected["truncated"]
            episode.step()
            assert episode.steps == len(actual_actions)
            episode.reset(10)
    finally:
        environment.close()


def test_viewer_controls_and_shutdown(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from src.live_view import watch_ensemble
    from src.utils import load_config

    controls = iter([pygame.K_SPACE, pygame.K_RIGHT, pygame.K_r,
                     pygame.K_n, pygame.K_UP, pygame.K_DOWN, pygame.K_ESCAPE])
    monkeypatch.setattr(pygame.event, "get", lambda: [
        pygame.event.Event(pygame.KEYDOWN, key=next(controls))])
    original_flip = pygame.display.flip

    def capture_frame():
        assert pygame.display.get_surface().get_size() == (1040, 640)
        pygame.image.save(pygame.display.get_surface(), tmp_path / "viewer.png")
        original_flip()

    monkeypatch.setattr(pygame.display, "flip", capture_frame)
    watch_ensemble(Ensemble.load("models/ncl_seed_42/vote.npz"), load_config("config.json"),
                   "models/ncl_seed_42/vote.npz")
    assert (tmp_path / "viewer.png").exists()
    assert not pygame.display.get_init()
