#!/usr/bin/env python3
"""Train a Strike Force One RL agent."""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strikeforce.core.rules import RuleSet
from strikeforce.training.config import TrainingConfig
from strikeforce.training.train import train
from strikeforce.training.evaluate import evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Train Strike Force One RL agent")
    parser.add_argument("--rules", choices=["basic", "advanced", "expert"], default="basic")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--opponent", choices=["random", "aggressive"], default="random")
    parser.add_argument("--model", type=str, default=None, help="Continue training from model")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate instead of train")
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--fast-test", action="store_true", help="Quick smoke test")
    args = parser.parse_args()

    rules_map = {"basic": RuleSet.basic, "advanced": RuleSet.advanced, "expert": RuleSet.expert}
    rules = rules_map[args.rules]()

    if args.evaluate:
        if not args.model:
            model_path = os.path.join(args.checkpoint_dir, "best_model.zip")
        else:
            model_path = args.model
        evaluate_model(model_path, n_games=args.eval_games, rules=rules, opponent_type=args.opponent)
        return

    if args.fast_test:
        config = TrainingConfig.fast_test()
    else:
        config = TrainingConfig(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            checkpoint_dir=args.checkpoint_dir,
        )

    train(config=config, rules=rules, opponent_type=args.opponent, model_path=args.model)


if __name__ == "__main__":
    main()
