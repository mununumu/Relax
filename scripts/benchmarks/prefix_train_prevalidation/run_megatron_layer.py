#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import sys

from scripts.benchmarks.prefix_train_prevalidation.run_megatron_step import main


if __name__ == "__main__":
    defaults = ["--layers", "1", "--no-load-checkpoint", "--no-full-recompute", "--compare-d0"]
    sys.argv[1:1] = defaults
    main()
