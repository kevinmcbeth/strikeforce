#!/usr/bin/env python3
"""Launch Strike Force One in Pygame."""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strikeforce.core.rules import RuleSet
from strikeforce.ui.app import run_game


def main():
    parser = argparse.ArgumentParser(description="Play Strike Force One")
    parser.add_argument(
        "--rules",
        choices=["basic", "advanced", "expert"],
        default="basic",
        help="Rule set to use (default: basic)",
    )
    args = parser.parse_args()

    rules_map = {
        "basic": RuleSet.basic,
        "advanced": RuleSet.advanced,
        "expert": RuleSet.expert,
    }
    rules = rules_map[args.rules]()
    run_game(rules)


if __name__ == "__main__":
    main()
