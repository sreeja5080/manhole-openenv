from __future__ import annotations

import csv
import random
from statistics import mean

import numpy as np
import torch

from agent.dqn_agent import DQNAgent
from config import ProjectConfig, ensure_output_dirs
from env.manhole_env import ManholeEnv
from utils.visualization import plot_rewards


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_agent(env: ManholeEnv, agent: DQNAgent, episodes: int) -> float:
    evaluation_rewards: list[float] = []
    for episode_index in range(episodes):
        eval_seed = int(env.rng.integers(0, 1_000_000)) + episode_index
        state, _ = env.reset(seed=eval_seed)
        done = False
        episode_reward = 0.0

        while not done:
            action = agent.select_action(state, exploit=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            state = next_state
            done = terminated or truncated

        evaluation_rewards.append(episode_reward)

    return float(mean(evaluation_rewards))


def save_metrics(path: str, rewards: list[float], losses: list[float | None]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file_pointer:
        writer = csv.writer(file_pointer)
        writer.writerow(["episode", "reward", "loss"])
        for episode, reward in enumerate(rewards, start=1):
            loss_value = losses[episode - 1]
            writer.writerow([episode, reward, "" if loss_value is None else loss_value])


def main() -> None:
    config = ProjectConfig()
    ensure_output_dirs()
    set_global_seed(config.environment.seed)

    env = ManholeEnv(
        num_manholes=config.environment.num_manholes,
        max_steps=config.environment.max_steps,
        cleaning_budget=config.environment.cleaning_budget,
        overflow_threshold=config.environment.overflow_threshold,
        seed=config.environment.seed,
    )

    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        gamma=config.agent.gamma,
        learning_rate=config.agent.learning_rate,
        batch_size=config.agent.batch_size,
        buffer_size=config.agent.buffer_size,
        epsilon_start=config.agent.epsilon_start,
        epsilon_end=config.agent.epsilon_end,
        epsilon_decay=config.agent.epsilon_decay,
        target_update_steps=config.agent.target_update_steps,
        hidden_dim=config.agent.hidden_dim,
        train_start_size=config.agent.train_start_size,
        device=config.agent.device,
    )

    episode_rewards: list[float] = []
    episode_losses: list[float | None] = []

    for episode in range(1, config.training.episodes + 1):
        state, reset_info = env.reset(seed=config.environment.seed + episode)
        episode_reward = 0.0
        episode_loss_values: list[float] = []
        done = False
        final_info = {"remaining_budget": env.remaining_budget}

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                episode_loss_values.append(loss)

            episode_reward += reward
            state = next_state
            final_info = step_info

        agent.decay_epsilon()

        average_loss = mean(episode_loss_values) if episode_loss_values else None
        episode_rewards.append(episode_reward)
        episode_losses.append(average_loss)

        if episode == 1 or episode % config.training.log_interval == 0:
            recent_rewards = episode_rewards[-config.training.log_interval :]
            recent_average = mean(recent_rewards)
            print(
                f"Episode {episode:03d} | "
                f"Scenario: {reset_info['scenario']:<10} | "
                f"Reward: {episode_reward:7.2f} | "
                f"Avg({len(recent_rewards)}): {recent_average:7.2f} | "
                f"Epsilon: {agent.epsilon:0.3f} | "
                f"Budget left: {final_info['remaining_budget']}"
            )

    agent.save(str(config.training.model_path))
    save_metrics(str(config.training.metrics_path), episode_rewards, episode_losses)
    plot_rewards(
        rewards=episode_rewards,
        save_path=config.training.plot_path,
        window_size=config.training.moving_average_window,
        show=False,
    )

    evaluation_score = evaluate_agent(env, agent, config.training.evaluation_episodes)
    print(f"\nTraining finished. Model saved to: {config.training.model_path}")
    print(f"Reward plot saved to: {config.training.plot_path}")
    print(f"Metrics saved to: {config.training.metrics_path}")
    print(f"Average evaluation reward across {config.training.evaluation_episodes} episodes: {evaluation_score:.2f}")


if __name__ == "__main__":
    main()
