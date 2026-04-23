"""
Rolling Compaction with KV Re-rotation.

This module implements the core compaction mechanism:
1. Generate a summary of a span using the same model
2. Replace the span in the KV cache with the summary's KV
3. Re-rotate surviving tokens to their new positions
"""

import torch
from dataclasses import dataclass
from typing import List, Tuple, Optional
from transformers import DynamicCache
from kv_layout import KVLayout, Span, CacheManager
from rope_utils import get_rope_params, shift_rope


# Summarization prompt - preserves facts while being concise
SUMMARY_PROMPT = """Summarize the following content concisely.
Preserve: all facts, names, numbers, code identifiers, and unresolved questions.
Be brief but complete.

Content:
{content}

Summary:"""


@dataclass
class CompactionConfig:
    """Configuration for compaction behavior."""
    # When total tokens exceed this, trigger compaction
    compaction_threshold: int = 500
    # Target summary length as fraction of original
    summary_ratio: float = 0.2
    # Maximum tokens to compact in one event
    max_compact_tokens: int = 200
    # Minimum tokens to leave after compaction
    min_surviving_tokens: int = 50


class RollingCompactor:
    """
    Implements rolling compaction with KV re-rotation.

    The compactor maintains a conversation's KV cache and applies
    incremental compaction as the context grows.
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[CompactionConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or CompactionConfig()
        self.cache_mgr = CacheManager(model, tokenizer)
        self.inv_freq, self.attention_scaling = get_rope_params(model)
        self.num_layers = model.config.num_hidden_layers

        # Current state
        self.cache: Optional[DynamicCache] = None
        self.layout: Optional[KVLayout] = None
        self.full_text_history: List[str] = []  # For debugging

    def reset(self):
        """Reset the compactor state."""
        self.cache = None
        self.layout = None
        self.full_text_history = []

    def add_turn(
        self,
        text: str,
        role: str = "user",
    ) -> Tuple[str, bool]:
        """
        Add a turn to the conversation.

        Args:
            text: The text content of the turn
            role: "user" or "assistant"

        Returns:
            response: The model's response (if role="user")
            compacted: Whether compaction was triggered
        """
        self.full_text_history.append(f"[{role}]: {text}")

        # Tokenize the new content
        if role == "user":
            # Format as a prompt
            formatted = f"User: {text}\nAssistant:"
        else:
            formatted = f" {text}"

        new_tokens = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]

        compacted = False

        if self.cache is None:
            # First turn - initialize cache
            self.cache, self.layout, _ = self.cache_mgr.create_initial_cache(new_tokens)
        else:
            # Add to existing cache
            current_len = self.layout.total_tokens
            new_len = new_tokens.shape[1]
            total_len = current_len + new_len

            # Check if compaction needed
            if total_len > self.config.compaction_threshold:
                compacted = self._do_compaction()

            # Now add the new tokens
            self._append_tokens(new_tokens)

        # Generate response if user turn
        response = ""
        if role == "user":
            response = self._generate_response()
            self.full_text_history.append(f"[assistant]: {response}")

        return response, compacted

    def _append_tokens(self, new_tokens: torch.Tensor):
        """Append new tokens to the cache."""
        seq_len = self.cache.get_seq_length()
        new_len = new_tokens.shape[1]

        # Compute position IDs for new tokens
        position_ids = torch.arange(
            seq_len, seq_len + new_len,
            device=new_tokens.device,
        ).unsqueeze(0)

        # Forward pass to get new KV
        with torch.no_grad():
            outputs = self.model(
                input_ids=new_tokens,
                position_ids=position_ids,
                past_key_values=self.cache,
                use_cache=True,
            )

        # Update cache (it's modified in-place by the model)
        self.cache = outputs.past_key_values

        # Update layout
        new_token_list = new_tokens[0].tolist()
        new_positions = list(range(seq_len, seq_len + new_len))

        # Add new span or extend last span
        if self.layout.spans and self.layout.spans[-1].kind == "original":
            # Extend the last span
            self.layout.spans[-1].token_ids.extend(new_token_list)
            self.layout.spans[-1].cache_positions.extend(new_positions)
        else:
            # Add new span
            self.layout.spans.append(Span(
                kind="original",
                token_ids=new_token_list,
                cache_positions=new_positions,
            ))

    def _do_compaction(self) -> bool:
        """
        Perform rolling compaction on the oldest uncompacted content.

        Returns True if compaction was performed.
        """
        # Find the first non-summary span
        first_original_idx = None
        for i, span in enumerate(self.layout.spans):
            if span.kind == "original":
                first_original_idx = i
                break

        if first_original_idx is None:
            return False  # Nothing to compact

        # Get the span to compact
        span_to_compact = self.layout.spans[first_original_idx]
        tokens_to_compact = min(
            len(span_to_compact),
            self.config.max_compact_tokens,
        )

        if tokens_to_compact < 10:  # Too small to bother
            return False

        # Decode the tokens to get text for summarization
        token_ids = span_to_compact.token_ids[:tokens_to_compact]
        text_to_summarize = self.tokenizer.decode(token_ids)

        # Generate summary
        summary_text = self._generate_summary(text_to_summarize)
        summary_tokens = self.tokenizer(
            summary_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0].tolist()

        # Perform cache surgery
        self._replace_span_with_summary(
            first_original_idx,
            tokens_to_compact,
            summary_tokens,
            text_to_summarize,
        )

        return True

    def _generate_summary(self, text: str) -> str:
        """Generate a summary of the given text."""
        prompt = SUMMARY_PROMPT.format(content=text)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        # Target length
        original_tokens = len(self.tokenizer.encode(text))
        target_tokens = max(10, int(original_tokens * self.config.summary_ratio))

        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                max_new_tokens=target_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        # Extract just the generated summary
        summary = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return summary.strip()

    def _replace_span_with_summary(
        self,
        span_idx: int,
        num_tokens: int,
        summary_tokens: List[int],
        original_text: str,
    ):
        """
        Replace the first num_tokens of a span with a summary.

        This is the core cache surgery operation:
        1. Remove old tokens from cache
        2. Insert summary tokens at the start
        3. Re-rotate surviving tokens
        """
        span = self.layout.spans[span_idx]
        old_len = num_tokens
        new_len = len(summary_tokens)
        delta = new_len - old_len  # Usually negative (summary is shorter)

        # Build new sequence layout
        # Old: [span[:num_tokens], span[num_tokens:], remaining_spans...]
        # New: [summary, span[num_tokens:] shifted, remaining_spans... shifted]

        # Compute position shifts for surviving tokens
        # All tokens after the compacted region shift by delta
        old_cache_positions = self.layout.get_cache_positions()
        new_cache_positions = []

        # Summary will be at positions [0, 1, ..., new_len-1]
        # The summary span is new (will be freshly computed)

        # Calculate where surviving tokens go
        surviving_start_old = span.cache_positions[num_tokens] if num_tokens < len(span) else None

        # First, build new K/V for summary
        summary_tensor = torch.tensor([summary_tokens], device=self.model.device)
        summary_positions = torch.arange(new_len, device=self.model.device).unsqueeze(0)

        with torch.no_grad():
            summary_out = self.model(
                input_ids=summary_tensor,
                position_ids=summary_positions,
                use_cache=True,
            )
        summary_cache = summary_out.past_key_values

        # Now perform cache surgery
        new_key_cache = []
        new_value_cache = []

        for layer_idx in range(self.num_layers):
            old_k = self.cache.layers[layer_idx].keys
            old_v = self.cache.layers[layer_idx].values
            sum_k = summary_cache.layers[layer_idx].keys
            sum_v = summary_cache.layers[layer_idx].values

            # Keep tokens after the compacted region
            surviving_k = old_k[:, :, num_tokens:, :]
            surviving_v = old_v[:, :, num_tokens:, :]

            # Re-rotate surviving K tokens
            if surviving_k.shape[2] > 0:
                # Old positions: num_tokens, num_tokens+1, ...
                # New positions: new_len, new_len+1, ...
                # Delta: new_len - num_tokens = delta
                seq_len_surviving = surviving_k.shape[2]
                delta_tensor = torch.full(
                    (seq_len_surviving,),
                    delta,
                    device=surviving_k.device,
                    dtype=torch.long,
                )

                surviving_k = shift_rope(
                    surviving_k,
                    delta_tensor,
                    self.inv_freq.to(surviving_k.device),
                    self.attention_scaling,
                )

            # Concatenate: [summary, surviving]
            new_k = torch.cat([sum_k, surviving_k], dim=2)
            new_v = torch.cat([sum_v, surviving_v], dim=2)

            new_key_cache.append(new_k)
            new_value_cache.append(new_v)

        # Create new cache
        new_cache = DynamicCache()
        for layer_idx in range(self.num_layers):
            new_cache.update(
                new_key_cache[layer_idx],
                new_value_cache[layer_idx],
                layer_idx,
            )

        self.cache = new_cache

        # Update layout
        new_spans = []

        # Add summary span
        new_spans.append(Span(
            kind="summary",
            token_ids=summary_tokens,
            cache_positions=list(range(new_len)),
            summarizes=original_text,
        ))

        # Add remaining part of the compacted span (if any)
        if num_tokens < len(span):
            remaining_tokens = span.token_ids[num_tokens:]
            remaining_positions = list(range(new_len, new_len + len(remaining_tokens)))
            new_spans.append(Span(
                kind="original",
                token_ids=remaining_tokens,
                cache_positions=remaining_positions,
            ))

        # Add other spans with shifted positions
        current_pos = new_len + (len(span) - num_tokens)
        for other_span in self.layout.spans[span_idx + 1:]:
            shifted_positions = list(range(current_pos, current_pos + len(other_span)))
            new_spans.append(Span(
                kind=other_span.kind,
                token_ids=other_span.token_ids,
                cache_positions=shifted_positions,
                summarizes=other_span.summarizes,
            ))
            current_pos += len(other_span)

        self.layout = KVLayout(spans=new_spans)

    def _generate_response(self, max_tokens: int = 100) -> str:
        """Generate assistant response."""
        # Simple greedy generation
        generated_tokens = []

        for _ in range(max_tokens):
            seq_len = self.cache.get_seq_length()
            if len(generated_tokens) == 0:
                # First token - use cache directly
                # We need a dummy input to get next token logits
                # Actually the cache already has all context
                # We need to generate from the last position
                position_ids = torch.tensor([[seq_len - 1]])

                # Get logits from the last cached position
                # Actually, we should just sample from the cache
                # This requires knowing what the last token was
                last_token = self.layout.all_token_ids[-1]
                input_ids = torch.tensor([[last_token]])
            else:
                # Continue with previous generated token
                input_ids = torch.tensor([[generated_tokens[-1]]])
                position_ids = torch.tensor([[seq_len]])

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )

            self.cache = outputs.past_key_values
            logits = outputs.logits[0, -1, :]
            next_token = logits.argmax().item()

            if next_token == self.tokenizer.eos_token_id:
                break

            generated_tokens.append(next_token)

            # Update layout
            seq_len = self.cache.get_seq_length()
            if self.layout.spans[-1].kind == "original":
                self.layout.spans[-1].token_ids.append(next_token)
                self.layout.spans[-1].cache_positions.append(seq_len - 1)
            else:
                self.layout.spans.append(Span(
                    kind="original",
                    token_ids=[next_token],
                    cache_positions=[seq_len - 1],
                ))

        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

    @property
    def current_length(self) -> int:
        """Get current total token count."""
        return self.layout.total_tokens if self.layout else 0

    def get_stats(self) -> dict:
        """Get current state statistics."""
        if self.layout is None:
            return {"total_tokens": 0, "num_spans": 0, "num_summaries": 0}

        num_summaries = sum(1 for s in self.layout.spans if s.kind == "summary")
        return {
            "total_tokens": self.layout.total_tokens,
            "num_spans": len(self.layout.spans),
            "num_summaries": num_summaries,
            "cache_seq_len": self.cache.get_seq_length() if self.cache else 0,
        }
