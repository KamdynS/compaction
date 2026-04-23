"""
RoPE re-rotation utilities for KV cache manipulation.

Key insight: Qwen2 uses "half-split" RoPE where dimensions [0:d/2] and [d/2:d]
are rotated together, not interleaved pairs. The rotation formula is:

    k_rotated[0:d/2]  = k[0:d/2] * cos(m*theta) - k[d/2:d] * sin(m*theta)
    k_rotated[d/2:d]  = k[d/2:d] * cos(m*theta) + k[0:d/2] * sin(m*theta)

To shift from position m to position n (delta = n - m), we apply the delta
rotation to the already-rotated cached K.
"""

import torch
from typing import Tuple


def get_rope_params(model) -> Tuple[torch.Tensor, float]:
    """
    Extract RoPE parameters from a HuggingFace model.

    Returns:
        inv_freq: The inverse frequency tensor [head_dim/2]
        attention_scaling: Scaling factor applied to cos/sin
    """
    rotary_emb = model.model.rotary_emb
    inv_freq = rotary_emb.inv_freq
    attention_scaling = getattr(rotary_emb, 'attention_scaling', 1.0)
    return inv_freq, attention_scaling


def compute_rope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute cos and sin for RoPE at given positions.

    Args:
        positions: Position indices, shape [seq_len] or [batch, seq_len]
        inv_freq: Inverse frequencies, shape [head_dim/2]
        attention_scaling: Scaling factor
        dtype: Output dtype

    Returns:
        cos: shape [..., head_dim]
        sin: shape [..., head_dim]
    """
    # Ensure positions is 2D: [batch, seq_len]
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)

    # Use float64 for higher precision in RoPE computation
    # This matches the model's internal behavior (force float32 in rotary_emb.forward)
    # but we go higher to minimize accumulated error in re-rotation
    inv_freq_expanded = inv_freq[None, :, None].double()
    positions_expanded = positions[:, None, :].double()

    # freqs: [batch, head_dim/2, seq_len]
    freqs = inv_freq_expanded @ positions_expanded
    # transpose to [batch, seq_len, head_dim/2]
    freqs = freqs.transpose(1, 2)

    # Duplicate for full head_dim: [batch, seq_len, head_dim]
    emb = torch.cat((freqs, freqs), dim=-1)

    cos = emb.cos() * attention_scaling
    sin = emb.sin() * attention_scaling

    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims - matches Qwen2 implementation."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_rotation(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE rotation to key tensor.

    Args:
        k: Key tensor, shape [batch, num_heads, seq_len, head_dim]
        cos: Cosine values, shape [batch, seq_len, head_dim] or broadcastable
        sin: Sine values, shape [batch, seq_len, head_dim] or broadcastable

    Returns:
        Rotated key tensor
    """
    # Unsqueeze cos/sin to broadcast over heads dimension
    # k: [batch, num_heads, seq_len, head_dim]
    # cos/sin after unsqueeze: [batch, 1, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    return (k * cos) + (rotate_half(k) * sin)


def shift_rope(
    k: torch.Tensor,
    delta_positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """
    Shift the RoPE rotation of cached K tensors by delta positions.

    This is the core operation for rolling compaction: when tokens move
    from position m to position n, we apply R(delta) where delta = n - m.

    Args:
        k: Cached key tensor, shape [batch, num_heads, seq_len, head_dim]
           Already has R(old_positions) applied.
        delta_positions: Position deltas for each token, shape [seq_len]
                        delta = new_position - old_position (usually negative)
        inv_freq: Inverse frequencies from the model
        attention_scaling: Scaling factor from the model

    Returns:
        Re-rotated key tensor with R(new_positions) applied
    """
    batch_size, num_heads, seq_len, head_dim = k.shape

    # Compute cos/sin for the delta positions
    # delta_positions: [seq_len] -> use as positions
    cos, sin = compute_rope_cos_sin(
        delta_positions,
        inv_freq,
        attention_scaling,
        dtype=k.dtype,
    )
    # cos, sin: [1, seq_len, head_dim]

    # Apply the delta rotation
    k_shifted = apply_rope_rotation(k, cos, sin)

    return k_shifted


def shift_rope_uniform(
    k: torch.Tensor,
    delta: int,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """
    Shift RoPE by a uniform delta for all positions in the tensor.

    Convenience function when all tokens shift by the same amount.

    Args:
        k: Cached key tensor, shape [batch, num_heads, seq_len, head_dim]
        delta: Uniform position shift (new_pos - old_pos)
        inv_freq: Inverse frequencies from the model
        attention_scaling: Scaling factor from the model

    Returns:
        Re-rotated key tensor
    """
    seq_len = k.shape[2]
    delta_positions = torch.full((seq_len,), delta, device=k.device, dtype=torch.long)
    return shift_rope(k, delta_positions, inv_freq, attention_scaling)
