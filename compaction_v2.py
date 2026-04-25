"""
Rolling Compaction v2: Cycle-based design.

Key insight: Rolling compaction should do the SAME total summarization as
traditional, but SPREAD over multiple turns to amortize prefill cost.

Cycle flow:
1. Normal operation until 85% of context limit (configurable via cycle_trigger_ratio)
2. START compaction cycle: plan N chunks to compact over N turns
3. Each turn: compact ONE chunk, re-rotate surviving KV
4. After N turns: cycle complete, back to normal operation
5. Same information loss as traditional, but amortized cost + KV reuse
"""

import os
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from transformers import DynamicCache
from rope_utils import get_rope_params, shift_rope
import time

# Optional Anthropic import
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


SUMMARY_PROMPT = """Summarize this conversation segment concisely.
Preserve ALL: names, numbers, dates, technical terms, and specific facts.
Be brief but keep every concrete detail.

Content:
{content}

Summary:"""


CLAUDE_SUMMARY_PROMPT = """Summarize this conversation segment. You MUST preserve ALL specific details:
- Project names, person names, company names
- Numbers, versions, percentages, dates
- Technical terms, database names, framework names
- Regions, configurations, settings

Be concise but DO NOT omit any concrete facts. If someone said "us-east-2", include "us-east-2". If they said "PostgreSQL 16", include "PostgreSQL 16".

Content to summarize:
{content}

Concise summary preserving all facts:"""


class ClaudeSummarizer:
    """Summarizer using Claude API."""

    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.call_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def summarize(self, text: str, target_ratio: float = 0.3) -> str:
        """Generate summary using Claude."""
        prompt = CLAUDE_SUMMARY_PROMPT.format(content=text)

        # Estimate target length (words, roughly)
        word_count = len(text.split())
        target_words = max(20, int(word_count * target_ratio))

        response = self.client.messages.create(
            model=self.model,
            max_tokens=target_words * 2,  # tokens > words
            messages=[{"role": "user", "content": prompt}]
        )

        self.call_count += 1
        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens

        return response.content[0].text.strip()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "api_calls": self.call_count,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
        }


@dataclass
class CompactionMetrics:
    """Detailed metrics for a single turn."""
    turn_idx: int
    # Token counts
    tokens_before: int
    tokens_after: int
    tokens_generated: int
    # KV cache metrics
    kv_entries_total: int
    kv_entries_reused: int  # Entries kept from previous turn
    kv_entries_fresh: int   # Entries computed this turn
    kv_reuse_rate: float
    # Compaction info
    in_compaction_cycle: bool
    compaction_event: bool
    tokens_compacted: int
    summary_tokens: int
    # Timing
    wall_clock_ms: float
    # Summary (for inspection)
    summary_text: Optional[str] = None
    original_text: Optional[str] = None


@dataclass
class CompactionCycle:
    """Tracks state of an ongoing compaction cycle."""
    active: bool = False
    chunks_planned: int = 0
    chunks_completed: int = 0
    # What content to compact in each remaining chunk
    pending_chunks: List[Tuple[int, int]] = field(default_factory=list)  # (start_idx, end_idx)
    # Cumulative token shift from prior compaction steps in this cycle
    # (total original tokens removed - total summary tokens inserted)
    cumulative_shift: int = 0


@dataclass
class CycleConfig:
    """Configuration for cycle-based compaction."""
    context_limit: int = 2000          # Max tokens before must compact
    cycle_trigger_ratio: float = 0.85  # Start cycle at 85% of limit
    chunks_per_cycle: int = 4          # Spread compaction over N turns
    summary_ratio: float = 0.3         # Summary = 30% of original
    min_chunk_tokens: int = 50         # Don't compact chunks smaller than this
    use_claude: bool = False           # Use Claude API for summarization
    claude_model: str = "claude-sonnet-4-20250514"  # Claude model to use


class RollingCompactorV2:
    """
    Cycle-based rolling compaction with proper KV reuse tracking.
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[CycleConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or CycleConfig()
        self.inv_freq, self.attention_scaling = get_rope_params(model)
        self.num_layers = model.config.num_hidden_layers

        # State
        self.cache: Optional[DynamicCache] = None
        self.token_ids: List[int] = []  # All token IDs in current sequence
        self.cache_positions: List[int] = []  # Where each token's KV lives

        # Compaction cycle state
        self.cycle = CompactionCycle()

        # Tracking
        self.turn_count: int = 0
        self.summaries_log: List[Dict[str, Any]] = []
        self.metrics_log: List[CompactionMetrics] = []

        # KV tracking for reuse metrics
        self.kv_entries_last_turn: int = 0

        # Claude summarizer (optional)
        self.claude_summarizer: Optional[ClaudeSummarizer] = None
        if self.config.use_claude:
            self.claude_summarizer = ClaudeSummarizer(model=self.config.claude_model)

    def reset(self):
        """Reset all state."""
        self.cache = None
        self.token_ids = []
        self.cache_positions = []
        self.cycle = CompactionCycle()
        self.turn_count = 0
        self.summaries_log = []
        self.metrics_log = []
        self.kv_entries_last_turn = 0

    def add_turn(self, text: str, role: str = "user") -> Tuple[str, CompactionMetrics]:
        """
        Add a turn to the conversation.

        Returns response and detailed metrics.
        """
        start_time = time.time()
        self.turn_count += 1

        tokens_before = len(self.token_ids)

        # Format input
        if role == "user":
            formatted = f"User: {text}\nAssistant:"
        else:
            formatted = f" {text}"

        new_tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

        # Check if we need to start or continue a compaction cycle
        compaction_event = False
        tokens_compacted = 0
        summary_tokens = 0
        summary_text = None
        original_text = None

        projected_length = len(self.token_ids) + len(new_tokens)
        trigger_threshold = int(self.config.context_limit * self.config.cycle_trigger_ratio)

        # Start cycle if approaching limit and not already in one
        if not self.cycle.active and projected_length >= trigger_threshold:
            self._start_compaction_cycle()

        # Execute one compaction step if in cycle
        if self.cycle.active and self.cycle.pending_chunks:
            compaction_event = True
            tokens_compacted, summary_tokens, summary_text, original_text = self._execute_compaction_step()

        # Add the new tokens
        logits = self._append_tokens(new_tokens)

        # Generate response if user turn
        response = ""
        tokens_generated = 0
        if role == "user":
            response, tokens_generated = self._generate_response(logits)

        # Compute metrics
        tokens_after = len(self.token_ids)
        kv_after = self.cache.get_seq_length() if self.cache else 0

        # KV reuse calculation
        # Reused = entries that existed before this turn and still exist
        # Fresh = entries computed this turn
        kv_fresh = len(new_tokens) + tokens_generated + summary_tokens
        kv_reused = max(0, kv_after - kv_fresh)
        kv_reuse_rate = kv_reused / kv_after if kv_after > 0 else 0.0

        elapsed_ms = (time.time() - start_time) * 1000

        metrics = CompactionMetrics(
            turn_idx=self.turn_count,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_generated=tokens_generated,
            kv_entries_total=kv_after,
            kv_entries_reused=kv_reused,
            kv_entries_fresh=kv_fresh,
            kv_reuse_rate=kv_reuse_rate,
            in_compaction_cycle=self.cycle.active,
            compaction_event=compaction_event,
            tokens_compacted=tokens_compacted,
            summary_tokens=summary_tokens,
            wall_clock_ms=elapsed_ms,
            summary_text=summary_text,
            original_text=original_text,
        )

        self.metrics_log.append(metrics)
        self.kv_entries_last_turn = kv_after

        return response, metrics

    def _start_compaction_cycle(self):
        """Plan a compaction cycle."""
        total_tokens = len(self.token_ids)

        # How much do we need to compact to get below trigger threshold?
        target = int(self.config.context_limit * 0.5)  # Compact down to 50%
        to_compact = total_tokens - target

        if to_compact <= 0:
            return

        # Divide into chunks
        chunk_size = max(
            self.config.min_chunk_tokens,
            to_compact // self.config.chunks_per_cycle
        )

        # Plan chunks (from oldest to newest)
        chunks = []
        pos = 0
        remaining = to_compact

        while remaining > 0 and pos < total_tokens:
            chunk_end = min(pos + chunk_size, total_tokens)
            actual_size = chunk_end - pos

            if actual_size >= self.config.min_chunk_tokens:
                chunks.append((pos, chunk_end))
                remaining -= actual_size

            pos = chunk_end

            if len(chunks) >= self.config.chunks_per_cycle:
                break

        if chunks:
            self.cycle = CompactionCycle(
                active=True,
                chunks_planned=len(chunks),
                chunks_completed=0,
                pending_chunks=chunks,
            )

    def _execute_compaction_step(self) -> Tuple[int, int, str, str]:
        """
        Execute one step of the compaction cycle.

        Returns: (tokens_compacted, summary_tokens, summary_text, original_text)
        """
        if not self.cycle.pending_chunks:
            return 0, 0, "", ""

        # Get next chunk to compact (indices relative to original sequence)
        start_idx, end_idx = self.cycle.pending_chunks.pop(0)

        # Adjust indices by cumulative shift from prior compaction steps.
        # Each prior step replaced N original tokens with M summary tokens,
        # shifting everything after it left by (N - M).
        start_idx = max(0, start_idx - self.cycle.cumulative_shift)
        end_idx = min(end_idx - self.cycle.cumulative_shift, len(self.token_ids))

        if end_idx <= start_idx:
            return 0, 0, "", ""

        tokens_to_compact = self.token_ids[start_idx:end_idx]
        original_text = self.tokenizer.decode(tokens_to_compact)

        # Generate summary
        summary_text = self._generate_summary(original_text)
        summary_tokens_list = self.tokenizer.encode(summary_text, add_special_tokens=False)

        # Log the summary
        self.summaries_log.append({
            "turn": self.turn_count,
            "original_tokens": len(tokens_to_compact),
            "summary_tokens": len(summary_tokens_list),
            "original_text": original_text[:500],
            "summary_text": summary_text,
        })

        # Perform cache surgery
        self._replace_chunk_with_summary(start_idx, end_idx, summary_tokens_list)

        # Update cycle state
        self.cycle.chunks_completed += 1
        self.cycle.cumulative_shift += len(tokens_to_compact) - len(summary_tokens_list)
        if not self.cycle.pending_chunks:
            self.cycle.active = False

        return len(tokens_to_compact), len(summary_tokens_list), summary_text, original_text

    def _generate_summary(self, text: str) -> str:
        """Generate summary of text."""
        # Use Claude if configured
        if self.claude_summarizer:
            return self.claude_summarizer.summarize(text, self.config.summary_ratio)

        # Fall back to local model
        prompt = SUMMARY_PROMPT.format(content=text)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        target_len = max(10, int(len(self.tokenizer.encode(text)) * self.config.summary_ratio))

        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                max_new_tokens=target_len,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        summary = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return summary.strip()

    def _replace_chunk_with_summary(
        self,
        start_idx: int,
        end_idx: int,
        summary_tokens: List[int],
    ):
        """Replace a chunk with its summary, re-rotating surviving KV.

        Handles three regions of the cache:
        - Prefix: tokens [0, start_idx) — kept unchanged
        - Chunk: tokens [start_idx, end_idx) — replaced with summary KV
        - Tail: tokens [end_idx, ...) — kept, K vectors re-rotated by delta
        """
        old_len = end_idx - start_idx
        new_len = len(summary_tokens)
        delta = new_len - old_len  # Usually negative

        # Generate KV for summary at positions [start_idx, start_idx + new_len)
        summary_tensor = torch.tensor([summary_tokens], device=self.model.device)
        summary_positions = torch.arange(
            start_idx, start_idx + new_len, device=self.model.device
        ).unsqueeze(0)

        with torch.no_grad():
            summary_out = self.model(
                input_ids=summary_tensor,
                position_ids=summary_positions,
                use_cache=True,
            )
        summary_cache = summary_out.past_key_values

        # Build new cache
        new_key_cache = []
        new_value_cache = []

        for layer_idx in range(self.num_layers):
            old_k = self.cache.layers[layer_idx].keys
            old_v = self.cache.layers[layer_idx].values
            sum_k = summary_cache.layers[layer_idx].keys
            sum_v = summary_cache.layers[layer_idx].values

            # Prefix: tokens before the compacted chunk (unchanged)
            prefix_k = old_k[:, :, :start_idx, :]
            prefix_v = old_v[:, :, :start_idx, :]

            # Tail: tokens after the compacted chunk (need re-rotation)
            tail_k = old_k[:, :, end_idx:, :]
            tail_v = old_v[:, :, end_idx:, :]

            # Re-rotate tail K vectors by delta positions
            if tail_k.shape[2] > 0:
                seq_len_tail = tail_k.shape[2]
                delta_tensor = torch.full(
                    (seq_len_tail,),
                    delta,
                    device=tail_k.device,
                    dtype=torch.long,
                )
                tail_k = shift_rope(
                    tail_k,
                    delta_tensor,
                    self.inv_freq.to(tail_k.device),
                    self.attention_scaling,
                )

            # Concatenate: [prefix, summary, tail]
            new_k = torch.cat([prefix_k, sum_k, tail_k], dim=2)
            new_v = torch.cat([prefix_v, sum_v, tail_v], dim=2)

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

        # Update token tracking
        prefix_tokens = self.token_ids[:start_idx]
        tail_tokens = self.token_ids[end_idx:]
        self.token_ids = prefix_tokens + list(summary_tokens) + tail_tokens
        self.cache_positions = list(range(len(self.token_ids)))

    def _append_tokens(self, new_tokens: List[int]) -> torch.Tensor:
        """Append new tokens to sequence and cache.

        Returns the output logits from the forward pass. The last logit
        (logits[0, -1]) predicts the next token after the appended sequence.
        """
        if self.cache is None:
            # First tokens - full prefill
            input_ids = torch.tensor([new_tokens])
            with torch.no_grad():
                outputs = self.model(input_ids, use_cache=True)
            self.cache = outputs.past_key_values
            self.token_ids = new_tokens
            self.cache_positions = list(range(len(new_tokens)))
        else:
            # Incremental
            seq_len = self.cache.get_seq_length()
            input_ids = torch.tensor([new_tokens])
            position_ids = torch.arange(seq_len, seq_len + len(new_tokens)).unsqueeze(0)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            self.cache = outputs.past_key_values
            self.token_ids.extend(new_tokens)
            self.cache_positions.extend(range(seq_len, seq_len + len(new_tokens)))

        return outputs.logits

    def _generate_response(self, logits: torch.Tensor, max_tokens: int = 50) -> Tuple[str, int]:
        """Generate response autoregressively.

        Args:
            logits: Logits from the previous forward pass. logits[0, -1] is
                    used to predict the first generated token, avoiding a
                    redundant forward pass on the last input token.
            max_tokens: Maximum tokens to generate.
        """
        generated = []
        current_logits = logits

        for _ in range(max_tokens):
            next_token = current_logits[0, -1].argmax().item()
            if next_token == self.tokenizer.eos_token_id:
                break

            generated.append(next_token)
            self.token_ids.append(next_token)

            # Feed this token to create its KV cache entry and get next logits
            seq_len = self.cache.get_seq_length()
            input_ids = torch.tensor([[next_token]])
            position_ids = torch.tensor([[seq_len]])

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )

            self.cache = outputs.past_key_values
            self.cache_positions.append(seq_len)
            current_logits = outputs.logits

        return self.tokenizer.decode(generated, skip_special_tokens=True), len(generated)

    def get_stats(self) -> Dict[str, Any]:
        """Get current state stats."""
        return {
            "total_tokens": len(self.token_ids),
            "cache_seq_len": self.cache.get_seq_length() if self.cache else 0,
            "cycle_active": self.cycle.active,
            "cycle_progress": f"{self.cycle.chunks_completed}/{self.cycle.chunks_planned}" if self.cycle.active else "N/A",
            "summaries_count": len(self.summaries_log),
        }


class TraditionalCompactorV2:
    """
    Traditional compaction with same metrics tracking for fair comparison.

    Same trigger point as rolling, but compacts everything at once.
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[CycleConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or CycleConfig()

        self.cache: Optional[DynamicCache] = None
        self.token_ids: List[int] = []
        self.turn_count: int = 0
        self.summaries_log: List[Dict[str, Any]] = []
        self.metrics_log: List[CompactionMetrics] = []
        self.kv_entries_last_turn: int = 0

        # Claude summarizer (optional)
        self.claude_summarizer: Optional[ClaudeSummarizer] = None
        if self.config.use_claude:
            self.claude_summarizer = ClaudeSummarizer(model=self.config.claude_model)

    def reset(self):
        self.cache = None
        self.token_ids = []
        self.turn_count = 0
        self.summaries_log = []
        self.metrics_log = []
        self.kv_entries_last_turn = 0

    def add_turn(self, text: str, role: str = "user") -> Tuple[str, CompactionMetrics]:
        """Add a turn with same interface as rolling."""
        start_time = time.time()
        self.turn_count += 1

        tokens_before = len(self.token_ids)

        if role == "user":
            formatted = f"User: {text}\nAssistant:"
        else:
            formatted = f" {text}"

        new_tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

        compaction_event = False
        tokens_compacted = 0
        summary_tokens = 0
        summary_text = None
        original_text = None

        # Check if compaction needed - SAME trigger as rolling
        projected_length = len(self.token_ids) + len(new_tokens)
        trigger_threshold = int(self.config.context_limit * self.config.cycle_trigger_ratio)

        if projected_length >= trigger_threshold and len(self.token_ids) > 0:
            # Traditional: compact EVERYTHING at once
            compaction_event = True
            original_text = self.tokenizer.decode(self.token_ids)
            tokens_compacted = len(self.token_ids)

            summary_text = self._generate_summary(original_text)
            summary_tokens_list = self.tokenizer.encode(summary_text, add_special_tokens=False)
            summary_tokens = len(summary_tokens_list)

            self.summaries_log.append({
                "turn": self.turn_count,
                "original_tokens": tokens_compacted,
                "summary_tokens": summary_tokens,
                "original_text": original_text[:500],
                "summary_text": summary_text,
            })

            # Full cache wipe and re-prefill
            self.cache = None
            self.token_ids = summary_tokens_list

            # Prefill summary
            input_ids = torch.tensor([self.token_ids])
            with torch.no_grad():
                outputs = self.model(input_ids, use_cache=True)
            self.cache = outputs.past_key_values

        # Add new tokens
        logits = self._append_tokens(new_tokens)

        # Generate response
        response = ""
        tokens_generated = 0
        if role == "user":
            response, tokens_generated = self._generate_response(logits)

        tokens_after = len(self.token_ids)
        kv_after = self.cache.get_seq_length() if self.cache else 0

        # Traditional: on compaction, NO reuse (everything re-prefilled)
        if compaction_event:
            kv_reused = 0
            kv_fresh = kv_after
        else:
            kv_fresh = len(new_tokens) + tokens_generated
            kv_reused = max(0, kv_after - kv_fresh)

        kv_reuse_rate = kv_reused / kv_after if kv_after > 0 else 0.0

        elapsed_ms = (time.time() - start_time) * 1000

        metrics = CompactionMetrics(
            turn_idx=self.turn_count,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_generated=tokens_generated,
            kv_entries_total=kv_after,
            kv_entries_reused=kv_reused,
            kv_entries_fresh=kv_fresh,
            kv_reuse_rate=kv_reuse_rate,
            in_compaction_cycle=False,
            compaction_event=compaction_event,
            tokens_compacted=tokens_compacted,
            summary_tokens=summary_tokens,
            wall_clock_ms=elapsed_ms,
            summary_text=summary_text,
            original_text=original_text,
        )

        self.metrics_log.append(metrics)
        self.kv_entries_last_turn = kv_after

        return response, metrics

    def _generate_summary(self, text: str) -> str:
        # Use Claude if configured
        if self.claude_summarizer:
            return self.claude_summarizer.summarize(text, self.config.summary_ratio)

        # Fall back to local model
        prompt = SUMMARY_PROMPT.format(content=text)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        target_len = max(20, int(len(self.tokenizer.encode(text)) * self.config.summary_ratio))

        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                max_new_tokens=target_len,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

    def _append_tokens(self, new_tokens: List[int]) -> torch.Tensor:
        """Append new tokens and return output logits."""
        if self.cache is None:
            input_ids = torch.tensor([new_tokens])
            with torch.no_grad():
                outputs = self.model(input_ids, use_cache=True)
            self.cache = outputs.past_key_values
            self.token_ids = new_tokens
        else:
            seq_len = self.cache.get_seq_length()
            input_ids = torch.tensor([new_tokens])
            position_ids = torch.arange(seq_len, seq_len + len(new_tokens)).unsqueeze(0)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            self.cache = outputs.past_key_values
            self.token_ids.extend(new_tokens)

        return outputs.logits

    def _generate_response(self, logits: torch.Tensor, max_tokens: int = 50) -> Tuple[str, int]:
        """Generate response using logits from _append_tokens for the first token."""
        generated = []
        current_logits = logits

        for _ in range(max_tokens):
            next_token = current_logits[0, -1].argmax().item()
            if next_token == self.tokenizer.eos_token_id:
                break

            generated.append(next_token)
            self.token_ids.append(next_token)

            # Feed token to create its KV entry and get next logits
            seq_len = self.cache.get_seq_length()
            input_ids = torch.tensor([[next_token]])
            position_ids = torch.tensor([[seq_len]])

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )

            self.cache = outputs.past_key_values
            current_logits = outputs.logits

        return self.tokenizer.decode(generated, skip_special_tokens=True), len(generated)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_tokens": len(self.token_ids),
            "cache_seq_len": self.cache.get_seq_length() if self.cache else 0,
            "summaries_count": len(self.summaries_log),
        }
