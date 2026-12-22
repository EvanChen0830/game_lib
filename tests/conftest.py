"""Shared set-up: few threads, so that test files can run side by side."""

import torch

torch.set_num_threads(2)
