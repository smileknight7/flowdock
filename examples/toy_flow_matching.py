"""
Minimal 2D flow matching example.

This script is intentionally self-contained. It implements:
- toy target data sampling
- a time-conditioned MLP velocity field
- flow matching training
- Euler sampling from a Gaussian prior
- simple evaluation and optional plotting

Run:
    python examples/toy_flow_matching.py --steps 5000 --plot
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_two_moons(batch_size: int, device: torch.device, noise: float = 0.06) -> torch.Tensor:
    """Sample a simple two-moons distribution without sklearn."""
    half = batch_size // 2
    rest = batch_size - half

    theta_a = math.pi * torch.rand(half, device=device)
    moon_a = torch.stack([torch.cos(theta_a), torch.sin(theta_a)], dim=-1)

    theta_b = math.pi * torch.rand(rest, device=device)
    moon_b = torch.stack([1.0 - torch.cos(theta_b), 0.5 - torch.sin(theta_b)], dim=-1)

    x = torch.cat([moon_a, moon_b], dim=0)
    x = x + noise * torch.randn_like(x)
    x = 2.0 * (x - torch.tensor([0.5, 0.25], device=device))
    return x


def sample_ring(batch_size: int, device: torch.device, noise: float = 0.04) -> torch.Tensor:
    theta = 2.0 * math.pi * torch.rand(batch_size, device=device)
    radius = 1.5 + noise * torch.randn(batch_size, device=device)
    return torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=-1)


def sample_gaussian_mixture(batch_size: int, device: torch.device, noise: float = 0.15) -> torch.Tensor:
    centers = torch.tensor(
        [[-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5], [1.5, 1.5]],
        device=device,
    )
    idx = torch.randint(0, len(centers), (batch_size,), device=device)
    return centers[idx] + noise * torch.randn(batch_size, 2, device=device)


def sample_target(batch_size: int, device: torch.device, kind: str) -> torch.Tensor:
    if kind == "two_moons":
        return sample_two_moons(batch_size, device)
    if kind == "ring":
        return sample_ring(batch_size, device)
    if kind == "gaussian_mixture":
        return sample_gaussian_mixture(batch_size, device)
    raise ValueError(f"Unknown target kind: {kind}")


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Embed scalar time values in [0, 1] into sinusoidal features."""
    if dim % 2 != 0:
        raise ValueError("time embedding dimension must be even")

    half = dim // 2
    freqs = torch.exp(
        torch.linspace(math.log(1.0), math.log(1000.0), half, device=t.device)
    )
    angles = t * freqs.unsqueeze(0) * 2.0 * math.pi
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class VelocityMLP(nn.Module):
    """A small time-conditioned vector field v_theta(z_t, t)."""

    def __init__(self, hidden_dim: int = 128, time_dim: int = 32, n_layers: int = 4):
        super().__init__()
        self.time_dim = time_dim

        layers: list[nn.Module] = []
        in_dim = 2 + time_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_time_embedding(t, self.time_dim)
        return self.net(torch.cat([z_t, t_emb], dim=-1))


def flow_matching_batch(
    model: nn.Module,
    batch_size: int,
    device: torch.device,
    target: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Create one training batch and return the flow matching loss."""
    z1 = sample_target(batch_size, device, target)
    z0 = torch.randn_like(z1)
    t = torch.rand(batch_size, 1, device=device)

    zt = (1.0 - t) * z0 + t * z1
    target_vel = z1 - z0
    pred_vel = model(zt, t)

    loss = F.mse_loss(pred_vel, target_vel)
    info = {
        "loss": float(loss.detach().cpu()),
        "target_vel_norm": float(target_vel.norm(dim=-1).mean().detach().cpu()),
        "pred_vel_norm": float(pred_vel.norm(dim=-1).mean().detach().cpu()),
    }
    return loss, info


@torch.no_grad()
def sample_flow(
    model: nn.Module,
    n_samples: int,
    n_steps: int,
    device: torch.device,
    return_trajectory: bool = False,
) -> torch.Tensor:
    """Integrate the learned velocity field from t=0 to t=1."""
    model.eval()
    z = torch.randn(n_samples, 2, device=device)
    dt = 1.0 / n_steps

    trajectory = [z.detach().cpu()] if return_trajectory else None

    for step in range(n_steps):
        t_value = step / n_steps
        t = torch.full((n_samples, 1), t_value, device=device)
        vel = model(z, t)
        z = z + dt * vel
        if return_trajectory:
            trajectory.append(z.detach().cpu())

    if return_trajectory:
        return torch.stack(trajectory, dim=0)
    return z.detach().cpu()


@torch.no_grad()
def evaluate(model: nn.Module, args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    """Simple distribution-level diagnostics for learning progress."""
    generated = sample_flow(model, args.eval_samples, args.sample_steps, device)
    target = sample_target(args.eval_samples, device, args.target).cpu()
    prior = torch.randn_like(generated)

    return {
        "generated_mean_norm": float(generated.mean(dim=0).norm()),
        "generated_std_mean": float(generated.std(dim=0).mean()),
        "target_std_mean": float(target.std(dim=0).mean()),
        "prior_std_mean": float(prior.std(dim=0).mean()),
    }


def write_points_csv(path: Path, points: torch.Tensor, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "label"])
        for x, y in points.tolist():
            writer.writerow([x, y, label])


def maybe_plot(model: nn.Module, args: argparse.Namespace, device: torch.device, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped plot generation.")
        return

    generated = sample_flow(model, args.eval_samples, args.sample_steps, device)
    target = sample_target(args.eval_samples, device, args.target).cpu()
    prior = torch.randn_like(generated)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    panels = [("prior", prior), ("generated", generated), ("target", target)]
    for ax, (title, points) in zip(axes, panels):
        ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.5)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
    fig.tight_layout()

    plot_path = out_dir / "toy_flow_samples.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = VelocityMLP(
        hidden_dim=args.hidden_dim,
        time_dim=args.time_dim,
        n_layers=args.n_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for step in range(1, args.steps + 1):
        model.train()
        loss, info = flow_matching_batch(model, args.batch_size, device, args.target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.log_every == 0:
            print(
                f"step {step:05d} | "
                f"loss {info['loss']:.5f} | "
                f"target_vel_norm {info['target_vel_norm']:.3f} | "
                f"pred_vel_norm {info['pred_vel_norm']:.3f}"
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, args, device)
            print(
                f"eval step {step:05d} | "
                f"gen_std {metrics['generated_std_mean']:.3f} | "
                f"target_std {metrics['target_std_mean']:.3f} | "
                f"gen_mean_norm {metrics['generated_mean_norm']:.3f}"
            )

    checkpoint_path = out_dir / "toy_flow_mlp.pt"
    torch.save({"model": model.state_dict(), "args": vars(args)}, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    generated = sample_flow(model, args.eval_samples, args.sample_steps, device)
    target = sample_target(args.eval_samples, device, args.target).cpu()
    write_points_csv(out_dir / "generated_points.csv", generated, "generated")
    write_points_csv(out_dir / "target_points.csv", target, "target")
    print(f"Saved sample CSV files to {out_dir}")

    if args.plot:
        maybe_plot(model, args, device, out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a minimal 2D flow matching model.")
    parser.add_argument("--target", choices=["two_moons", "ring", "gaussian_mixture"], default="two_moons")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--time-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=100)
    parser.add_argument("--eval-samples", type=int, default=4096)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out-dir", default="outputs/toy_flow")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
