#!/usr/bin/env python3
"""Unified training monitor: training + TensorBoard + optional Pygame visualization.

Usage:
    python scripts/monitor.py [--timesteps N] [--rules basic|advanced] [--resume path]
    python scripts/monitor.py --headless  # No Pygame, just training + TensorBoard
    python scripts/monitor.py --no-tensorboard  # Pygame only, no TensorBoard

On exit: saves model, kills TensorBoard subprocess, prints summary.
"""

import argparse
import atexit
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from strikeforce.core.rules import RuleSet
from strikeforce.training.config import TrainingConfig


def find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """Find the most recently modified .zip model in checkpoint_dir."""
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        return None

    # Prefer final_model, then best_model, then latest timestamped checkpoint
    for preferred in ["final_model.zip", "best_model.zip"]:
        p = ckpt / preferred
        if p.exists():
            candidates = [p]
            break
    else:
        candidates = []

    # Also collect all sf1_*_steps.zip files
    candidates.extend(sorted(ckpt.glob("sf1_*_steps.zip"), key=lambda p: p.stat().st_mtime))

    if not candidates:
        return None

    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(latest)


def find_dual_checkpoints(checkpoint_dir: str) -> tuple[str | None, str | None]:
    """Find the latest soviet_model.zip and us_model.zip for dual mode."""
    ckpt = Path(checkpoint_dir)
    soviet = ckpt / "soviet_model.zip"
    us = ckpt / "us_model.zip"
    return (
        str(soviet) if soviet.exists() else None,
        str(us) if us.exists() else None,
    )


def find_free_port(start: int = 6006) -> int:
    """Find an available port starting from `start`."""
    import socket
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def launch_tensorboard(log_dir: str, port: int) -> subprocess.Popen | None:
    """Start TensorBoard as a background subprocess."""
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "tensorboard", "--logdir", log_dir,
             "--port", str(port), "--bind_all"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return proc
    except Exception as e:
        print(f"Warning: Could not start TensorBoard: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Strike Force One - Unified Training Monitor",
    )
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total training timesteps")
    parser.add_argument("--rules", choices=["basic", "advanced", "expert"],
                        default="basic", help="Rule set")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to model to resume training")
    parser.add_argument("--auto-resume", action="store_true", default=True,
                        help="Automatically resume from the latest checkpoint (default: on)")
    parser.add_argument("--fresh", action="store_true",
                        help="Start fresh, ignoring existing checkpoints")
    parser.add_argument("--batch", type=int, default=1024,
                        help="Steps per training batch (Pygame mode)")
    parser.add_argument("--speed", type=int, default=2, choices=range(5),
                        help="Pygame animation speed (0=slow, 4=instant)")
    parser.add_argument("--self-play", action="store_true",
                        help="Use self-play (single model, frozen copy as opponent)")
    parser.add_argument("--dual", action="store_true",
                        help="Dual self-play: separate Soviet and US models")
    parser.add_argument("--show-every", type=int, default=1,
                        help="Training batches between demo games (default: 1)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without Pygame visualization")
    parser.add_argument("--no-tensorboard", action="store_true",
                        help="Skip auto-launching TensorBoard")
    parser.add_argument("--tb-port", type=int, default=6006,
                        help="TensorBoard port (default: 6006)")
    args = parser.parse_args()

    rules_map = {
        "basic": RuleSet.basic,
        "advanced": RuleSet.advanced,
        "expert": RuleSet.expert,
    }
    rules = rules_map[args.rules]()

    config = TrainingConfig(total_timesteps=args.timesteps)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Auto-resume: find latest checkpoint if no explicit --resume given
    model_path = args.resume
    if model_path is None and args.auto_resume and not args.fresh:
        model_path = find_latest_checkpoint(config.checkpoint_dir)
        if model_path:
            print(f"Auto-resuming from: {model_path}")
        else:
            print("No checkpoint found, starting fresh.")

    # Launch TensorBoard
    tb_proc = None
    if not args.no_tensorboard:
        port = find_free_port(args.tb_port)
        tb_proc = launch_tensorboard(config.log_dir, port)
        if tb_proc:
            print(f"TensorBoard started at http://localhost:{port}")

            def cleanup_tb():
                if tb_proc and tb_proc.poll() is None:
                    tb_proc.terminate()
                    try:
                        tb_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        tb_proc.kill()
            atexit.register(cleanup_tb)

    start_time = time.time()

    # Resolve dual mode checkpoint paths
    soviet_path = None
    us_path = None
    if args.dual and not args.fresh:
        soviet_path, us_path = find_dual_checkpoints(config.checkpoint_dir)
        if soviet_path and us_path:
            print(f"Auto-resuming dual: {soviet_path}, {us_path}")
        elif soviet_path or us_path:
            print("Warning: only one dual model found, starting both fresh.")
            soviet_path = us_path = None
        else:
            print("No dual checkpoints found, starting fresh.")

    try:
        if args.dual:
            if args.headless:
                from strikeforce.training.train import train_dual
                print(f"Starting dual headless training: {args.timesteps:,} steps, {args.rules} rules")
                train_dual(
                    config=config,
                    rules=rules,
                    soviet_model_path=soviet_path,
                    us_model_path=us_path,
                )
            else:
                from scripts.train_and_watch import run_training_viewer
                print(f"Starting dual training with live visualization: {args.timesteps:,} steps")
                run_training_viewer(
                    rules=rules,
                    steps_per_batch=args.batch,
                    total_timesteps=args.timesteps,
                    model_path=model_path,
                    speed_idx=args.speed,
                    dual_mode=True,
                    soviet_model_path=soviet_path,
                    us_model_path=us_path,
                    show_every=args.show_every,
                )
        elif args.headless:
            from strikeforce.training.train import train
            print(f"Starting headless training: {args.timesteps:,} steps, {args.rules} rules")
            train(
                config=config,
                rules=rules,
                opponent_type="random",
                model_path=model_path,
                self_play=args.self_play,
            )
        else:
            from scripts.train_and_watch import run_training_viewer
            print(f"Starting training with live visualization: {args.timesteps:,} steps")
            run_training_viewer(
                rules=rules,
                steps_per_batch=args.batch,
                total_timesteps=args.timesteps,
                model_path=model_path,
                speed_idx=args.speed,
                show_every=args.show_every,
            )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        elapsed = time.time() - start_time
        mins = elapsed / 60

        print(f"\n{'='*50}")
        print(f"Training Summary")
        print(f"{'='*50}")
        print(f"Duration: {mins:.1f} minutes")
        print(f"Rules: {args.rules}")
        print(f"Target timesteps: {args.timesteps:,}")
        if not args.no_tensorboard and tb_proc:
            print(f"TensorBoard logs: {config.log_dir}")
        print(f"Checkpoints: {config.checkpoint_dir}")
        print(f"{'='*50}")

        # Kill TensorBoard
        if tb_proc and tb_proc.poll() is None:
            tb_proc.terminate()
            print("TensorBoard stopped.")


if __name__ == "__main__":
    main()
