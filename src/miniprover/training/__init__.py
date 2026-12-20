"""Pre-training, mid-training and SFT share one trainer and one loss.

The phase is a config choice: which shard the batches come from, whether a
loss mask is applied, and which learning-rate schedule is used. RL is a
separate loop and does not live here.
"""

from .batch import Batch, sample_batch, sample_mixture

__all__ = ["Batch", "sample_batch", "sample_mixture"]
