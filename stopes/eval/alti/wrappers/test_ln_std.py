# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Regression test for the LayerNorm std used by ALTI's attention decomposition.

``_get_contributions_module`` in ``transformer_wrapper.py`` reconstructs the
LayerNorm output by dividing the mean-centered attention output by
``(x + eps).std(dim=-1)``. ``torch.nn.LayerNorm`` normalizes with the *biased*
(population) standard deviation, so that reconstruction must use
``unbiased=False``.  The default ``unbiased=True`` (Bessel's correction) makes
the reconstruction diverge from the real LayerNorm output, with an error that
grows as the sequence length shrinks.
"""

import torch
from torch import nn

BATCH = 2
SEQ_LEN = 5  # short sequence -> large Bessel's correction error
EMBED_DIM = 16
ATOL = 1e-4


def _reconstruct_layer_norm(
    x: torch.Tensor, ln: nn.LayerNorm, unbiased: bool
) -> torch.Tensor:
    """Mirror the reconstruction formula used in ``_get_contributions_module``."""
    ln_std_coef = 1 / (x + ln.eps).std(-1, unbiased=unbiased).unsqueeze(-1)
    mean_centered = x - x.mean(-1, keepdim=True)
    return mean_centered * ln.weight * ln_std_coef + ln.bias


def test_layer_norm_reconstruction_uses_biased_std() -> None:
    torch.manual_seed(0)
    ln = nn.LayerNorm(EMBED_DIM)
    x = torch.randn(BATCH, SEQ_LEN, EMBED_DIM)
    y_true = ln(x)

    # unbiased=False matches the (biased) std actually used by LayerNorm.
    recon_biased = _reconstruct_layer_norm(x, ln, unbiased=False)
    assert torch.allclose(recon_biased, y_true, atol=ATOL)

    # The default unbiased=True does not match.
    recon_unbiased = _reconstruct_layer_norm(x, ln, unbiased=True)
    assert not torch.allclose(recon_unbiased, y_true, atol=ATOL)
