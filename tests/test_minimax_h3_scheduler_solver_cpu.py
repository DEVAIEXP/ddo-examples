"""MiniMax-H3 second-order multistep scheduler option `solver="sigma_2m"` (CPU only).

The option changes the output by design, so these tests check the math instead of a hash: the first step is the Euler
blend bitwise, a clean estimate that is linear in sigma is integrated exactly, and on a Gaussian data distribution,
whose sampling ODE has a closed-form solution, the error is far below Euler's at MiniMax-H3's few-step grids.
"""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def scheduling(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.scheduling_minimax_h3")


def sample_ode(scheduling, solver, grid_points, shift, denoiser, start):
    """Run the scheduler over its grid with a velocity built from `denoiser(x, sigma)` (x0 = x + sigma * v)."""
    scheduler = scheduling.MiniMaxH3Scheduler(shift=shift, solver=solver)
    scheduler.set_timesteps(grid_points)
    x = start.clone()
    for t in scheduler.timesteps:
        sigma = float(1 - t)
        velocity = (denoiser(x.double(), sigma) - x.double()) / sigma
        x = scheduler.step(velocity.to(x.dtype), t, x, return_dict=False)[0]
    return x


def test_default_is_euler_and_the_option_is_validated(scheduling):
    assert scheduling.MiniMaxH3Scheduler().config.solver == "euler"
    configured = scheduling.MiniMaxH3Scheduler.from_config(scheduling.MiniMaxH3Scheduler(shift=3.0).config,
                                                           solver="sigma_2m")
    assert configured.config.solver == "sigma_2m" and configured.shift == 3.0
    for kwargs in ({"solver": "dpmpp_3m"}, {"solver": "sigma_2m", "stochastic_sampling": True},
                   {"solver": "sigma_2m", "euler_update_form": "velocity"}):
        with pytest.raises(ValueError):
            scheduling.MiniMaxH3Scheduler(**kwargs)


def test_first_step_is_the_euler_blend_and_later_steps_differ(scheduling):
    import torch

    generator = torch.Generator().manual_seed(7)
    start = torch.randn(2, 64, 32, generator=generator)
    outputs = [torch.randn(2, 64, 32, generator=generator) for _ in range(3)]
    trajectories = {}
    for solver in ("euler", "sigma_2m"):
        scheduler = scheduling.MiniMaxH3Scheduler(solver=solver)
        scheduler.set_timesteps(12)
        x, states = start.clone(), []
        for t, output in zip(scheduler.timesteps, outputs):
            x = scheduler.step(output, t, x, return_dict=False)[0]
            states.append(x)
        trajectories[solver] = states
    assert torch.equal(trajectories["euler"][0], trajectories["sigma_2m"][0])
    assert not torch.equal(trajectories["euler"][1], trajectories["sigma_2m"][1])


def test_history_resets_with_a_new_schedule(scheduling):
    import torch

    scheduler = scheduling.MiniMaxH3Scheduler(solver="sigma_2m")
    scheduler.set_timesteps(6)
    sample = torch.ones(4)
    scheduler.step(torch.zeros(4), scheduler.timesteps[0], sample)
    assert scheduler._previous_denoised is not None
    scheduler.set_timesteps(6)
    assert scheduler._previous_denoised is None and scheduler._previous_sigma is None
    euler = scheduling.MiniMaxH3Scheduler()
    euler.set_timesteps(6)
    t = scheduler.timesteps[0]
    assert torch.equal(scheduler.step(torch.zeros(4), t, sample).prev_sample,
                       euler.step(torch.zeros(4), t, sample).prev_sample)


@pytest.mark.parametrize("shift", [12.0, 3.0])
def test_a_clean_estimate_linear_in_sigma_ends_exactly(scheduling, shift):
    import torch

    intercept, slope = torch.tensor([0.25, -1.5, 3.0], dtype=torch.float64), 2.0
    start = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)

    def denoiser(x, sigma):
        return intercept + slope * sigma + 0 * x

    second_order = sample_ode(scheduling, "sigma_2m", 12, shift, denoiser, start)
    euler = sample_ode(scheduling, "euler", 12, shift, denoiser, start)
    # The last step lands on x0 extrapolated to sigma = 0, which is exact for a linear estimate.
    torch.testing.assert_close(second_order, intercept, rtol=0, atol=1e-6)
    assert (euler - intercept).abs().min() > 0.1


@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_gaussian_data_error_is_far_below_euler_at_few_steps(scheduling, dtype_name):
    import torch

    dtype = getattr(torch, dtype_name)
    mean, std = 0.7, 0.5

    def denoiser(x, sigma):  # E[x0 | x_sigma] for x0 ~ N(mean, std**2), x_sigma = (1 - sigma) x0 + sigma noise
        alpha = 1 - sigma
        return mean + alpha * std**2 / (alpha**2 * std**2 + sigma**2) * (x - alpha * mean)

    noise = torch.randn(4096, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    exact = mean + std * noise  # the sampling ODE maps standard noise to data quantile by quantile
    errors = {}
    for solver in ("euler", "sigma_2m"):
        for grid_points in (12, 15):
            final = sample_ode(scheduling, solver, grid_points, 12.0, denoiser, noise.to(dtype))
            errors[solver, grid_points] = (final.double() - exact).abs().max().item()
    for grid_points in (12, 15):
        assert errors["sigma_2m", grid_points] < errors["euler", grid_points] / 5
