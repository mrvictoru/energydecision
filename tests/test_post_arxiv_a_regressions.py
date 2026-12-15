"""Regression tests for post-submission control changes (fixed RTG, provenance)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from AEMOBatteryEnv import AEMOBatteryTradingEnv
from decision import AEMOAgent


class _ConstantActionModel(torch.nn.Module):
    def __init__(self, act_dim: int = 1):
        super().__init__()
        self.act_dim = act_dim
        self.state_dim = 18
        self.context_len = 4
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.embed_timestep = torch.nn.Embedding(16, 1)

    def eval(self):
        return self

    def get_action(self, states, actions, rtg, timesteps, attention_mask=None):
        batch = states.shape[0]
        return torch.full((batch, self.act_dim), 0.5, dtype=torch.float32)


def _tiny_env() -> AEMOBatteryTradingEnv:
    n = 4
    ts = [datetime(2024, 1, 1) + timedelta(minutes=5 * i) for i in range(n)]
    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "SETTLEMENTDATE": ts,
            "RRP": [100.0] * n,
            "TOTALDEMAND": [1000.0] * n,
            "RRP_normalized": [0.5] * n,
            "DEMAND_normalized": [0.5] * n,
            **{f"FCAS_{s}": [0.0] * n for s in [
                "RAISEREG", "LOWERREG", "RAISE6SEC", "LOWER6SEC",
                "RAISE60SEC", "LOWER60SEC", "RAISE5MIN", "LOWER5MIN"]},
            "GEN_solar": [0.0] * n,
            "GEN_wind": [0.0] * n,
        }
    )
    return AEMOBatteryTradingEnv(
        aemo_data=df,
        battery_capacity=40.0,
        max_battery_flow=10.0,
        init_battery_level=2.0,
        max_step=n,
        step_duration=5.0 / 60.0,
        action_mode="simple",
        degradation_mode="none",
        random_episode_start=False,
    )


def test_fixed_rtg_prompt_stays_constant_while_reward_decay_changes():
    model = _ConstantActionModel(act_dim=1)
    env_fixed = _tiny_env()
    agent_fixed = AEMOAgent(
        env_fixed, algorithm="dt", model=model, rtg_value=11.0,
        rtg_mode="constant", rtg_update_mode="fixed",
    )
    agent_fixed.run_episode()
    assert set(agent_fixed.dt_rtgs_buffer) == {11.0}

    env_decay = _tiny_env()
    agent_decay = AEMOAgent(
        env_decay, algorithm="dt", model=model, rtg_value=11.0,
        rtg_mode="constant", rtg_update_mode="reward_decay",
    )
    agent_decay.run_episode()
    # Charging at positive prices gives negative rewards, so the inverse
    # discounted update moves the prompt away from the initial value.
    assert any(abs(v - 11.0) > 1e-6 for v in agent_decay.dt_rtgs_buffer)


def test_invalid_rtg_update_mode_rejected():
    try:
        AEMOAgent(_tiny_env(), algorithm="dt", model=_ConstantActionModel(),
                  rtg_update_mode="bogus")
    except ValueError as exc:
        assert "rtg_update_mode" in str(exc)
    else:
        raise AssertionError("expected ValueError")
