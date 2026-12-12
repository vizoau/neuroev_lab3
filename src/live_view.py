"""Interactive playback of a saved policy in the real CartPole simulator."""

from pathlib import Path

import gymnasium as gym
import numpy as np


class PlaybackEpisode:
    """Keep decisions fixed while paused, including observation noise."""

    def __init__(self, policy, environment, seed, noise_std=0.0, noise_seed_start=0):
        self.policy = policy
        self.environment = environment
        self.noise_std = noise_std
        self.noise_seed_start = noise_seed_start
        self.reset(seed)

    def reset(self, seed):
        self.seed = seed
        self.observation, _ = self.environment.reset(seed=seed)
        self.noise_generator = np.random.default_rng(self.noise_seed_start + seed)
        self.steps = 0
        self.reward = 0.0
        self.terminated = False
        self.truncated = False
        self.prepare_decision()

    @property
    def finished(self):
        return self.terminated or self.truncated

    def prepare_decision(self):
        self.agent_observation = self.observation.copy()
        if self.noise_std:
            self.agent_observation[2] += self.noise_generator.normal(0, self.noise_std)
        self.member_actions = [network.act(self.agent_observation) for network in self.policy.networks]
        self.action = self.policy.act(self.agent_observation)

    def step(self):
        if self.finished:
            return
        self.observation, reward, self.terminated, self.truncated, _ = self.environment.step(self.action)
        self.steps += 1
        self.reward += float(reward)
        if not self.finished:
            self.prepare_decision()


def watch_ensemble(policy, config, model_path, seed=None, noise_std=0.0):
    """Show simulation and member decisions; close the window to return."""
    import pygame

    environment = gym.make("CartPole-v1", max_episode_steps=config["max_episode_steps"],
                           render_mode="rgb_array")
    try:
        episode = PlaybackEpisode(policy, environment,
                                  config["demo_seed"] if seed is None else seed,
                                  noise_std, config["noise_seed_start"])
        pygame.display.init()
        pygame.font.init()
        window = pygame.display.set_mode((1040, 640))
        pygame.display.set_caption("CartPole — обученный ансамбль")
        font = pygame.font.SysFont("arial", 19)
        heading_font = pygame.font.SysFont("arial", 25, bold=True)
        clock = pygame.time.Clock()
        speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
        speed_index = 2
        paused = False
        running = True
        elapsed = 0.0
        frame = environment.render()

        def label(message, position, color=(222, 230, 242), heading=False):
            selected_font = heading_font if heading else font
            window.blit(selected_font.render(message, True, color), position)

        while running:
            frame_time = min(clock.tick(60) / 1000, 0.1)
            single_step = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        elapsed = 0.0
                    elif event.key == pygame.K_RIGHT:
                        paused = True
                        single_step = True
                    elif event.key in (pygame.K_r, pygame.K_n):
                        episode.reset(episode.seed + (event.key == pygame.K_n))
                        elapsed = 0.0
                        frame = environment.render()
                    elif event.key == pygame.K_UP:
                        speed_index = min(speed_index + 1, len(speeds) - 1)
                    elif event.key == pygame.K_DOWN:
                        speed_index = max(speed_index - 1, 0)
            if not running:
                break
            if not paused and not episode.finished:
                elapsed += frame_time * speeds[speed_index]
            if single_step and not episode.finished:
                episode.step()
                frame = environment.render()
                elapsed = 0.0
            while not paused and not episode.finished and elapsed >= environment.unwrapped.tau:
                episode.step()
                elapsed -= environment.unwrapped.tau
                frame = environment.render()

            window.fill((19, 28, 44))
            label("Балансировка стержня", (24, 18), heading=True)
            image_surface = pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))
            window.blit(image_surface, (20, 66))
            label(f"Модель: {Path(model_path).parent.name} / {Path(model_path).name}", (24, 482))
            label(f"Метод: {policy.method}   Сетей: {len(policy.networks)}   Seed: {episode.seed}", (24, 512))
            label(f"Шум наблюдаемого угла: {noise_std:g} рад", (24, 542))
            label("Состояние и решения", (650, 20), heading=True)
            status = "Пауза" if paused else "Воспроизведение"
            if episode.finished:
                status = "Стержень упал / выход за границу" if episode.terminated else "Лимит шагов достигнут"
            label(status, (650, 65), (110, 211, 174))
            label(f"Шаги: {episode.steps} / {config['max_episode_steps']}", (650, 96))
            label(f"Награда: {episode.reward:.0f}   Скорость: {speeds[speed_index]:g}x", (650, 126))
            label(f"Положение тележки: {episode.observation[0]:+.3f} м", (650, 156))
            label(f"Угол стержня: {np.degrees(episode.observation[2]):+.2f}°", (650, 186))
            label("Последнее действие:" if episode.finished else "Следующее действие:", (650, 225))
            direction = "ВЛЕВО" if episode.action == 0 else "ВПРАВО"
            label(direction, (650, 253), (255, 198, 108), heading=True)
            label("Решения сетей (по наблюдению):", (650, 299))
            # Fit all members in a bounded panel, even for large saved ensembles.
            member_count = len(episode.member_actions)
            row_height = min(27, 130 / member_count)
            member_font = pygame.font.SysFont("arial", max(10, min(18, int(row_height))))
            for member_index, member_action in enumerate(episode.member_actions):
                member_direction = "← влево" if member_action == 0 else "→ вправо"
                message = f"Сеть {member_index + 1}: {member_direction}"
                window.blit(member_font.render(message, True, (222, 230, 242)),
                            (650, 330 + member_index * row_height))
            if policy.method == "mean":
                label("Итог: среднее вероятностей сетей", (650, 466))
            elif policy.method == "vote":
                label("Итог: большинство; ничья — сеть 1", (650, 466))
            label("Space — пауза    → — один шаг", (650, 516))
            label("R — повтор    N — новый эпизод", (650, 546))
            label("↑ / ↓ — скорость    Esc — выход", (650, 576))
            pygame.display.flip()
    finally:
        environment.close()
        pygame.quit()
