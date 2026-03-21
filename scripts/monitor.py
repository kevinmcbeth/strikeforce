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

from strikeforce.core.rules import RuleSet
from strikeforce.training.config import TrainingConfig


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
    parser.add_argument("--batch", type=int, default=1024,
                        help="Steps per training batch (Pygame mode)")
    parser.add_argument("--speed", type=int, default=2, choices=range(5),
                        help="Pygame animation speed (0=slow, 4=instant)")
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

    try:
        if args.headless:
            # Headless mode: use the standard training pipeline
            from strikeforce.training.train import train
            print(f"Starting headless training: {args.timesteps:,} steps, {args.rules} rules")
            model = train(
                config=config,
                rules=rules,
                opponent_type="random",
                model_path=args.resume,
            )
        else:
            # Pygame mode: use train_and_watch
            from scripts.train_and_watch import run_training_viewer
            print(f"Starting training with live visualization: {args.timesteps:,} steps")
            run_training_viewer(
                rules=rules,
                steps_per_batch=args.batch,
                total_timesteps=args.timesteps,
                model_path=args.resume,
                speed_idx=args.speed,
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
