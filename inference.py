from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import app
from config import ProjectConfig

try:
    from agent.dqn_agent import DQNAgent
except ModuleNotFoundError:
    from dqn_agent import DQNAgent

try:
    from env.manhole_env import ManholeEnv
except ModuleNotFoundError:
    from manhole_env import ManholeEnv


@dataclass(slots=True)
class RuntimeConfig:
    hf_token: str
    api_base_url: str
    model_name: str


def get_runtime_config() -> RuntimeConfig:
    return RuntimeConfig(
        hf_token=os.getenv("HF_TOKEN", ""),
        api_base_url=os.getenv("API_BASE_URL", ""),
        model_name=os.getenv("MODEL_NAME", "smart-manhole-dqn"),
    )


def build_environment(config: ProjectConfig) -> ManholeEnv:
    return ManholeEnv(
        num_manholes=config.environment.num_manholes,
        max_steps=config.environment.max_steps,
        cleaning_budget=config.environment.cleaning_budget,
        overflow_threshold=config.environment.overflow_threshold,
        seed=config.environment.seed,
    )


def build_agent(config: ProjectConfig, env: ManholeEnv) -> DQNAgent:
    return DQNAgent(
        state_size=int(env.observation_space.shape[0]),
        action_size=int(env.action_space.n),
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


def resolve_model_path(model_path: Path) -> Path:
    candidate_paths = [
        model_path,
        Path("checkpoints") / model_path.name,
        Path(model_path.name),
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Model checkpoint not found in any expected location: {candidate_paths}. "
        "Upload 'dqn_manhole.pth' either in the 'checkpoints' folder or in the project root, "
        "or run 'python train.py' first."
    )


def decode_action_label(action: int, env: ManholeEnv) -> str:
    action_info = env._decode_action(action)  # noqa: SLF001 - shared env action decoding
    if action_info.target_manhole is None:
        return "Do nothing"

    readable = {
        "send_alert": "Send alert",
        "schedule_cleaning": "Schedule cleaning",
        "emergency_action": "Emergency action",
    }[action_info.action_name]
    return f"{readable} on manhole {action_info.target_manhole}"


def format_step_line(
    step_number: int,
    action_label: str,
    reward: float,
    info: dict[str, Any],
) -> str:
    risk_scores = ", ".join(f"{value:.2f}" for value in info["risk_scores"])
    water_levels = ", ".join(f"{value:.2f}" for value in info["water_levels"])
    return (
        f"[STEP] step={step_number:02d} action={action_label} reward={reward:.2f} "
        f"mean_risk={info['mean_risk']:.2f} remaining_budget={info['remaining_budget']} "
        f"water_levels=[{water_levels}] risk_scores=[{risk_scores}] overflow={info['overflow']}"
    )


def run_inference(
    scenario: str = "auto",
    seed: int = 42,
    max_steps: int = 12,
) -> dict[str, Any]:
    config = ProjectConfig()
    runtime = get_runtime_config()
    env = build_environment(config)
    agent = build_agent(config, env)

    resolved_model_path = resolve_model_path(config.training.model_path)
    agent.load(str(resolved_model_path))

    normalized_seed = int(seed)
    normalized_steps = int(max_steps)
    options = None if scenario == "auto" else {"scenario": scenario}
    state, reset_info = env.reset(seed=normalized_seed, options=options)

    step_logs: list[str] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    final_info: dict[str, Any] = {
        "remaining_budget": env.remaining_budget,
        "mean_risk": 0.0,
        "overflow": False,
        "risk_scores": [],
        "water_levels": [],
    }

    steps_to_run = max(1, min(normalized_steps, config.environment.max_steps))

    for step_index in range(1, steps_to_run + 1):
        action = agent.select_action(state, exploit=True)
        action_label = decode_action_label(action, env)
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_logs.append(format_step_line(step_index, action_label, reward, info))
        state = next_state
        final_info = info
        if terminated or truncated:
            break

    end_reason = "overflow" if terminated else "max_steps_reached" if truncated else "manual_stop"
    formatted_output = "\n".join(
        [
            (
                "[START] "
                f"scenario={reset_info['scenario']} "
                f"seed={normalized_seed} "
                f"runtime_model={runtime.model_name} "
                f"api_base_url={runtime.api_base_url or 'local'}"
            ),
            *step_logs,
            (
                "[END] "
                f"total_reward={total_reward:.2f} "
                f"steps_executed={len(step_logs)} "
                f"end_reason={end_reason} "
                f"final_budget={final_info['remaining_budget']} "
                f"overflow={final_info['overflow']}"
            ),
        ]
    )

    summary = {
        "scenario": reset_info["scenario"],
        "seed": normalized_seed,
        "steps_executed": len(step_logs),
        "total_reward": round(total_reward, 2),
        "end_reason": end_reason,
        "final_budget": final_info["remaining_budget"],
        "overflow": final_info["overflow"],
        "runtime_model": runtime.model_name,
        "api_base_url": runtime.api_base_url or "local",
        "hf_token_configured": bool(runtime.hf_token),
    }
    return {
        "formatted_output": formatted_output,
        "summary": summary,
        "step_logs": step_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained DQN inference for the smart manhole project.")
    parser.add_argument(
        "--scenario",
        default="auto",
        choices=["auto", "normal", "risky", "heavy_rain"],
        help="Initial condition scenario to simulate.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed used for environment reset.")
    parser.add_argument("--max-steps", type=int, default=12, help="Maximum rollout steps to display.")
    args = parser.parse_args()

    result = run_inference(
        scenario=args.scenario,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    print(result["formatted_output"])


if __name__ == "__main__":
    main()

@app.post("/openenv/reset")
def reset():
    return {"message": "reset successful"}