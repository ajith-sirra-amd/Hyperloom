# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Require eight unoccupied MI355X GPUs before taking the runner."""

import json
from pathlib import Path
import sys


def main():
    cards = list(json.loads(Path(sys.argv[1]).read_text()).values())
    if len(cards) != 8 or any("MI355X" not in card.get("Card Series", "") for card in cards):
        raise SystemExit("This run requires exactly eight MI355X GPUs")
    if any(float(card["GPU use (%)"]) > 0 or int(card["VRAM Total Used Memory (B)"]) > 2 * 1024**3 for card in cards):
        raise SystemExit("GPUs are occupied; refusing to interfere with another workload")


if __name__ == "__main__":
    main()
