from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(slots=True)
class ActionInfo:
    action_name: str
    target_manhole: int | None
    budget_cost: int


class ManholeEnv(gym.Env[np.ndarray, int]):
    """Custom environment that simulates proactive manhole maintenance."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_manholes: int = 3,
        max_steps: int = 50,
        cleaning_budget: int = 6,
        overflow_threshold: float = 0.98,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.num_manholes = num_manholes
        self.max_steps = max_steps
        self.initial_cleaning_budget = cleaning_budget
        self.overflow_threshold = overflow_threshold

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_manholes * 5 + 2,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(1 + self.num_manholes * 3)

        self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.remaining_budget = self.initial_cleaning_budget
        self.scenario_name = "normal"

        self.water_level = np.zeros(self.num_manholes, dtype=np.float32)
        self.flow_rate = np.zeros(self.num_manholes, dtype=np.float32)
        self.gas_level = np.zeros(self.num_manholes, dtype=np.float32)
        self.rainfall_intensity = np.zeros(self.num_manholes, dtype=np.float32)
        self.blockage_history = np.zeros(self.num_manholes, dtype=np.float32)
        self.alert_memory = np.zeros(self.num_manholes, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.remaining_budget = self.initial_cleaning_budget
        self.alert_memory.fill(0.0)

        scenario = options.get("scenario") if options else None
        self.scenario_name = scenario or self.rng.choice(
            ["normal", "risky", "heavy_rain"],
            p=[0.4, 0.35, 0.25],
        ).item()

        if self.scenario_name == "normal":
            self.water_level = self.rng.uniform(0.12, 0.32, size=self.num_manholes).astype(np.float32)
            self.flow_rate = self.rng.uniform(0.60, 0.90, size=self.num_manholes).astype(np.float32)
            self.gas_level = self.rng.uniform(0.08, 0.25, size=self.num_manholes).astype(np.float32)
            self.rainfall_intensity = self.rng.uniform(0.00, 0.30, size=self.num_manholes).astype(np.float32)
            self.blockage_history = self.rng.uniform(0.05, 0.18, size=self.num_manholes).astype(np.float32)
        elif self.scenario_name == "risky":
            self.water_level = self.rng.uniform(0.35, 0.65, size=self.num_manholes).astype(np.float32)
            self.flow_rate = self.rng.uniform(0.20, 0.55, size=self.num_manholes).astype(np.float32)
            self.gas_level = self.rng.uniform(0.25, 0.55, size=self.num_manholes).astype(np.float32)
            self.rainfall_intensity = self.rng.uniform(0.10, 0.50, size=self.num_manholes).astype(np.float32)
            self.blockage_history = self.rng.uniform(0.35, 0.60, size=self.num_manholes).astype(np.float32)
        else:
            self.water_level = self.rng.uniform(0.30, 0.55, size=self.num_manholes).astype(np.float32)
            self.flow_rate = self.rng.uniform(0.35, 0.75, size=self.num_manholes).astype(np.float32)
            self.gas_level = self.rng.uniform(0.10, 0.35, size=self.num_manholes).astype(np.float32)
            self.rainfall_intensity = self.rng.uniform(0.65, 1.00, size=self.num_manholes).astype(np.float32)
            self.blockage_history = self.rng.uniform(0.20, 0.45, size=self.num_manholes).astype(np.float32)

        observation = self._get_observation()
        info = {
            "scenario": self.scenario_name,
            "risk_scores": self._compute_risk_scores().tolist(),
        }
        return observation, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.current_step += 1
        action_info = self._decode_action(action)

        pre_risk = self._compute_risk_scores()
        pre_water = self.water_level.copy()
        pre_gas = self.gas_level.copy()

        reward = 0.0
        reward += self._apply_action(action_info, pre_risk)
        self._update_environment_dynamics()

        post_risk = self._compute_risk_scores()
        overflow_flags = (self.water_level >= self.overflow_threshold) | (
            (self.water_level >= 0.90) & (self.blockage_history >= 0.92)
        )
        overflow = bool(np.any(overflow_flags))

        if action_info.action_name == "do_nothing":
            if float(np.max(pre_risk)) < 0.35:
                reward += 5.0
            elif float(np.max(pre_risk)) > 0.75:
                reward -= 6.0
        elif action_info.target_manhole is not None:
            idx = action_info.target_manhole
            risk_before = float(pre_risk[idx])
            risk_after = float(post_risk[idx])

            if action_info.action_name == "send_alert" and 0.55 <= risk_before < 0.80:
                reward += 5.0
            if action_info.action_name == "schedule_cleaning" and 0.60 <= risk_before < 0.85:
                reward += 5.0
            if action_info.action_name == "emergency_action" and risk_before >= 0.80:
                reward += 5.0

            if (risk_before >= 0.60) and (risk_after <= risk_before - 0.12) and not overflow:
                reward += 15.0

        if overflow:
            reward -= 10.0

        terminated = overflow
        truncated = self.current_step >= self.max_steps

        observation = self._get_observation()
        info = {
            "scenario": self.scenario_name,
            "action_name": action_info.action_name,
            "target_manhole": action_info.target_manhole,
            "remaining_budget": self.remaining_budget,
            "overflow": overflow,
            "overflow_flags": overflow_flags.tolist(),
            "risk_scores": post_risk.tolist(),
            "mean_risk": float(np.mean(post_risk)),
            "pre_water_levels": pre_water.tolist(),
            "pre_gas_levels": pre_gas.tolist(),
            "water_levels": self.water_level.tolist(),
            "flow_rates": self.flow_rate.tolist(),
            "gas_levels": self.gas_level.tolist(),
            "blockage_history": self.blockage_history.tolist(),
        }
        return observation, float(reward), terminated, truncated, info

    def render(self) -> None:
        risk_scores = self._compute_risk_scores()
        print(
            f"Step={self.current_step:02d} "
            f"Budget={self.remaining_budget} "
            f"Water={np.round(self.water_level, 2)} "
            f"Flow={np.round(self.flow_rate, 2)} "
            f"Gas={np.round(self.gas_level, 2)} "
            f"Risk={np.round(risk_scores, 2)}"
        )

    def _apply_action(self, action_info: ActionInfo, pre_risk: np.ndarray) -> float:
        if action_info.action_name == "do_nothing":
            return 0.0

        idx = action_info.target_manhole
        if idx is None:
            return 0.0

        if self.remaining_budget < action_info.budget_cost:
            return -5.0

        risk_value = float(pre_risk[idx])
        reward = 0.0

        if action_info.action_name == "send_alert":
            self.alert_memory[idx] = 3.0
            self.flow_rate[idx] = np.clip(self.flow_rate[idx] + 0.04, 0.0, 1.0)
            self.gas_level[idx] = np.clip(self.gas_level[idx] - 0.03, 0.0, 1.0)
            if risk_value >= 0.55 and self.water_level[idx] < self.overflow_threshold:
                reward += 10.0
            else:
                reward -= 5.0

        elif action_info.action_name == "schedule_cleaning":
            self.remaining_budget -= action_info.budget_cost
            self.blockage_history[idx] = np.clip(self.blockage_history[idx] - 0.40, 0.0, 1.0)
            self.flow_rate[idx] = np.clip(self.flow_rate[idx] + 0.25, 0.0, 1.0)
            self.gas_level[idx] = np.clip(self.gas_level[idx] - 0.10, 0.0, 1.0)
            self.water_level[idx] = np.clip(self.water_level[idx] - 0.08, 0.0, 1.0)
            if risk_value >= 0.60 and self.water_level[idx] < self.overflow_threshold:
                reward += 15.0
            else:
                reward -= 5.0

        elif action_info.action_name == "emergency_action":
            self.remaining_budget -= action_info.budget_cost
            self.water_level[idx] = np.clip(self.water_level[idx] - 0.25, 0.0, 1.0)
            self.blockage_history[idx] = np.clip(self.blockage_history[idx] - 0.25, 0.0, 1.0)
            self.flow_rate[idx] = np.clip(self.flow_rate[idx] + 0.18, 0.0, 1.0)
            self.gas_level[idx] = np.clip(self.gas_level[idx] - 0.25, 0.0, 1.0)
            if (
                self.water_level[idx] >= 0.55
                or self.gas_level[idx] >= 0.40
                or risk_value >= 0.75
            ):
                reward += 15.0
            else:
                reward -= 5.0

        return reward

    def _update_environment_dynamics(self) -> None:
        scenario_rain_shift = {
            "normal": -0.01,
            "risky": 0.01,
            "heavy_rain": 0.04,
        }[self.scenario_name]

        rain_noise = self.rng.normal(0.0, 0.03, size=self.num_manholes)
        self.rainfall_intensity = np.clip(
            0.88 * self.rainfall_intensity + scenario_rain_shift + rain_noise,
            0.0,
            1.0,
        ).astype(np.float32)

        alert_active = (self.alert_memory > 0.0).astype(np.float32)
        self.alert_memory = np.clip(self.alert_memory - 1.0, 0.0, 3.0)

        blockage_delta = (
            0.02
            + 0.08 * self.rainfall_intensity
            + 0.12 * (1.0 - self.flow_rate)
            + 0.05 * self.water_level
            - 0.04 * alert_active
            + self.rng.normal(0.0, 0.015, size=self.num_manholes)
        )
        self.blockage_history = np.clip(self.blockage_history + blockage_delta, 0.0, 1.0).astype(np.float32)

        flow_delta = (
            -0.06 * self.blockage_history
            - 0.04 * self.rainfall_intensity
            + 0.03 * alert_active
            + self.rng.normal(0.0, 0.015, size=self.num_manholes)
        )
        self.flow_rate = np.clip(self.flow_rate + flow_delta, 0.0, 1.0).astype(np.float32)

        water_delta = (
            0.12 * self.rainfall_intensity
            + 0.10 * (1.0 - self.flow_rate)
            + 0.08 * self.blockage_history
            - 0.05 * alert_active
            + self.rng.normal(0.0, 0.02, size=self.num_manholes)
        )
        self.water_level = np.clip(self.water_level + water_delta, 0.0, 1.0).astype(np.float32)

        gas_delta = (
            0.06 * (1.0 - self.flow_rate)
            + 0.07 * self.water_level
            + 0.03 * self.blockage_history
            - 0.02 * self.rainfall_intensity
            + self.rng.normal(0.0, 0.015, size=self.num_manholes)
        )
        self.gas_level = np.clip(self.gas_level + gas_delta, 0.0, 1.0).astype(np.float32)

    def _compute_risk_scores(self) -> np.ndarray:
        risk_scores = (
            0.30 * self.water_level
            + 0.25 * (1.0 - self.flow_rate)
            + 0.20 * self.gas_level
            + 0.15 * self.rainfall_intensity
            + 0.10 * self.blockage_history
        )
        return np.clip(risk_scores, 0.0, 1.0).astype(np.float32)

    def _get_observation(self) -> np.ndarray:
        stacked = np.stack(
            [
                self.water_level,
                self.flow_rate,
                self.gas_level,
                self.rainfall_intensity,
                self.blockage_history,
            ],
            axis=1,
        ).astype(np.float32)
        extras = np.array(
            [
                self.remaining_budget / max(1, self.initial_cleaning_budget),
                self.current_step / max(1, self.max_steps),
            ],
            dtype=np.float32,
        )
        return np.concatenate([stacked.flatten(), extras]).astype(np.float32)

    def _decode_action(self, action: int) -> ActionInfo:
        if action == 0:
            return ActionInfo("do_nothing", None, 0)

        manhole_index = (action - 1) // 3
        action_type = (action - 1) % 3

        if action_type == 0:
            return ActionInfo("send_alert", manhole_index, 0)
        if action_type == 1:
            return ActionInfo("schedule_cleaning", manhole_index, 1)
        return ActionInfo("emergency_action", manhole_index, 2)
