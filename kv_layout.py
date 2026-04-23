"""
KV Cache Layout Tracking and Manipulation.

The KVLayout class tracks which tokens are at which positions in the cache,
and provides operations for compaction with re-rotation.
"""

import torch
from dataclasses import dataclass, field
from typing import Literal, List, Optional, Tuple
from transformers import DynamicCache
from rope_utils import shift_rope, get_rope_params


@dataclass
class Span:
    """A contiguous span of tokens in the sequence."""
    kind: Literal["original", "summary"]
    token_ids: List[int]
    # For "original": cache positions for these tokens (can differ from sequence position)
    cache_positions: Optional[List[int]] = None
    # For "summary": what content this summarizes (for debugging)
    summarizes: Optional[str] = None

    def __len__(self):
        return len(self.token_ids)


@dataclass
class KVLayout:
    """
    Tracks the mapping between sequence positions and cache positions.

    After a compaction event, some tokens move to new sequence positions,
    but their K/V entries in the cache still have old positional encodings.
    This class tracks what re-rotations are needed.
    """
    spans: List[Span] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(len(s) for s in self.spans)

    @property
    def all_token_ids(self) -> List[int]:
        result = []
        for span in self.spans:
            result.extend(span.token_ids)
        return result

    def get_sequence_positions(self) -> List[int]:
        """Get sequence position for each token (0-indexed from start)."""
        positions = []
        pos = 0
        for span in self.spans:
            for _ in span.token_ids:
                positions.append(pos)
                pos += 1
        return positions

    def get_cache_positions(self) -> List[int]:
        """Get cache position for each token (where it was originally cached)."""
        positions = []
        for span in self.spans:
            if span.cache_positions is not None:
                positions.extend(span.cache_positions)
            else:
                # For summary spans, cache positions = sequence positions
                # (they were just computed at their current position)
                start = len(positions)
                positions.extend(range(start, start + len(span)))
        return positions


class CacheManager:
    """
    Manages KV cache manipulation with re-rotation.

    Provides operations for:
    - Creating a new cache from a sequence
    - Re-rotating K entries when positions change
    - Replacing spans (for compaction)
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.inv_freq, self.attention_scaling = get_rope_params(model)
        self.num_layers = model.config.num_hidden_layers

    def create_initial_cache(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[DynamicCache, KVLayout, torch.Tensor]:
        """
        Run initial forward pass to create cache and layout.

        Returns:
            cache: The DynamicCache with K/V for all tokens
            layout: KVLayout tracking positions
            logits: Output logits for the sequence
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True,
            )

        cache = outputs.past_key_values
        logits = outputs.logits

        # Create layout: single "original" span
        token_list = input_ids[0].tolist()
        seq_len = len(token_list)
        layout = KVLayout(spans=[
            Span(
                kind="original",
                token_ids=token_list,
                cache_positions=list(range(seq_len)),
            )
        ])

        return cache, layout, logits

    def rerotate_cache(
        self,
        cache: DynamicCache,
        old_positions: List[int],
        new_positions: List[int],
    ) -> DynamicCache:
        """
        Re-rotate K entries in the cache for position changes.

        Args:
            cache: The DynamicCache to modify
            old_positions: Original positions of tokens
            new_positions: New positions of tokens

        Returns:
            New DynamicCache with re-rotated K entries
        """
        # Compute per-token deltas
        deltas = [new - old for old, new in zip(old_positions, new_positions)]

        # Group tokens by delta for efficient batch rotation
        delta_to_indices = {}
        for idx, delta in enumerate(deltas):
            if delta != 0:
                if delta not in delta_to_indices:
                    delta_to_indices[delta] = []
                delta_to_indices[delta].append(idx)

        # Apply re-rotation to each layer
        new_key_cache = []
        new_value_cache = []

        for layer_idx in range(self.num_layers):
            layer = cache.layers[layer_idx]
            k = layer.keys.clone()  # [batch, heads, seq, head_dim]
            v = layer.values.clone()  # [batch, heads, seq, head_dim]

            # Apply rotation for each delta group
            for delta, indices in delta_to_indices.items():
                for idx in indices:
                    # Extract the token's K slice
                    k_slice = k[:, :, idx:idx+1, :]

                    # Create delta tensor for this position
                    delta_tensor = torch.tensor([delta], device=k.device, dtype=torch.long)

                    # Apply rotation
                    k_rotated = shift_rope(
                        k_slice,
                        delta_tensor,
                        self.inv_freq.to(k.device),
                        self.attention_scaling,
                    )

                    # Write back
                    k[:, :, idx:idx+1, :] = k_rotated

            new_key_cache.append(k)
            new_value_cache.append(v)

        # Create new DynamicCache
        new_cache = DynamicCache()
        for layer_idx in range(self.num_layers):
            new_cache.update(
                new_key_cache[layer_idx],
                new_value_cache[layer_idx],
                layer_idx,
            )

        return new_cache

    def replace_span_noop(
        self,
        cache: DynamicCache,
        layout: KVLayout,
        span_start: int,
        span_end: int,
    ) -> Tuple[DynamicCache, KVLayout]:
        """
        No-op compaction: replace a span with itself, re-rotating as needed.

        This is for testing - the output should be identical to the original.

        Args:
            cache: Current KV cache
            layout: Current layout
            span_start: Start index of span to "replace" (sequence position)
            span_end: End index (exclusive) of span to "replace"

        Returns:
            new_cache: Re-rotated cache
            new_layout: Updated layout
        """
        # Get current positions
        old_cache_positions = layout.get_cache_positions()
        old_seq_positions = layout.get_sequence_positions()

        # In a no-op, sequence positions don't change, so we need to
        # ensure cache positions align with sequence positions

        # The new positions are simply 0, 1, 2, ... for all tokens
        total_tokens = layout.total_tokens
        new_positions = list(range(total_tokens))

        # Re-rotate the cache
        new_cache = self.rerotate_cache(cache, old_cache_positions, new_positions)

        # Create new layout with aligned positions
        new_layout = KVLayout(spans=[
            Span(
                kind="original",
                token_ids=layout.all_token_ids,
                cache_positions=new_positions,
            )
        ])

        return new_cache, new_layout

    def compute_logits_with_cache(
        self,
        cache: DynamicCache,
        layout: KVLayout,
        next_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute logits using the provided cache.

        If next_token_ids is provided, computes logits for those tokens
        using the cache as context. Otherwise, just returns the last
        token's logits from a fresh forward pass.
        """
        # Build input_ids from layout
        all_tokens = layout.all_token_ids
        input_ids = torch.tensor([all_tokens], device=self.model.device)

        if next_token_ids is not None:
            # Continue generation: use cache for context
            seq_len = cache.get_seq_length()
            position_ids = torch.arange(
                seq_len, seq_len + next_token_ids.shape[1],
                device=self.model.device
            ).unsqueeze(0)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=next_token_ids,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
            return outputs.logits
        else:
            # Recompute from scratch using the layout's token sequence
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    use_cache=False,
                    return_dict=True,
                )
            return outputs.logits
