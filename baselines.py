"""
Baseline implementations for comparison:
1. Traditional compaction: summarize + full re-prefill
2. No compaction: full context, fail if exceeded
"""

import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from transformers import DynamicCache
from compaction import SUMMARY_PROMPT, CompactionConfig


@dataclass
class TurnMetrics:
    """Metrics for a single turn."""
    turn_idx: int
    tokens_in_sequence: int
    kv_entries_reused: int
    kv_entries_fresh: int
    prefill_tokens: int
    wall_clock_ms: float
    compaction_event: bool
    response: str = ""


class TraditionalCompactor:
    """
    Traditional compaction baseline: full summarization + KV cache wipe.

    When context exceeds threshold, summarize the entire history,
    discard all KV, and re-prefill from scratch.
    """

    def __init__(self, model, tokenizer, config: Optional[CompactionConfig] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or CompactionConfig()

        # State
        self.cache: Optional[DynamicCache] = None
        self.history_text: str = ""
        self.history_tokens: List[int] = []
        self.turn_count: int = 0

    def reset(self):
        self.cache = None
        self.history_text = ""
        self.history_tokens = []
        self.turn_count = 0

    def add_turn(self, text: str, role: str = "user") -> Tuple[str, TurnMetrics]:
        """Add a turn and optionally compact."""
        import time

        start_time = time.time()
        self.turn_count += 1

        # Format the turn
        if role == "user":
            formatted = f"User: {text}\nAssistant:"
        else:
            formatted = f" {text}"

        new_tokens = self.tokenizer.encode(formatted, add_special_tokens=False)
        self.history_text += formatted
        self.history_tokens.extend(new_tokens)

        compacted = False
        kv_reused = 0
        kv_fresh = 0
        prefill_tokens = 0

        # Check if compaction needed
        if len(self.history_tokens) > self.config.compaction_threshold:
            # Traditional: summarize everything and re-prefill
            summary = self._generate_summary(self.history_text)
            self.history_text = f"[Summary: {summary}]\n"
            self.history_tokens = self.tokenizer.encode(self.history_text, add_special_tokens=False)

            # Full cache wipe and re-prefill
            self.cache = None
            compacted = True
            kv_reused = 0
            prefill_tokens = len(self.history_tokens)

        # Prefill/update cache
        if self.cache is None:
            # Full prefill
            input_ids = torch.tensor([self.history_tokens])
            with torch.no_grad():
                outputs = self.model(input_ids, use_cache=True)
            self.cache = outputs.past_key_values
            kv_fresh = len(self.history_tokens)
            if prefill_tokens == 0:
                prefill_tokens = len(self.history_tokens)
        else:
            # Incremental update - add new tokens to existing cache
            kv_reused = self.cache.get_seq_length()
            seq_len = kv_reused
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
            kv_fresh = len(new_tokens)
            prefill_tokens = len(new_tokens)

        # Generate response if user turn
        response = ""
        if role == "user":
            response = self._generate_response()
            self.history_text += response
            resp_tokens = self.tokenizer.encode(response, add_special_tokens=False)
            self.history_tokens.extend(resp_tokens)

        elapsed_ms = (time.time() - start_time) * 1000

        metrics = TurnMetrics(
            turn_idx=self.turn_count,
            tokens_in_sequence=len(self.history_tokens),
            kv_entries_reused=kv_reused,
            kv_entries_fresh=kv_fresh,
            prefill_tokens=prefill_tokens,
            wall_clock_ms=elapsed_ms,
            compaction_event=compacted,
            response=response,
        )

        return response, metrics

    def _generate_summary(self, text: str) -> str:
        """Generate summary of the entire history."""
        prompt = SUMMARY_PROMPT.format(content=text)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        target_tokens = max(20, int(len(self.history_tokens) * self.config.summary_ratio))

        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                max_new_tokens=target_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        summary = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return summary.strip()

    def _generate_response(self, max_tokens: int = 50) -> str:
        """Generate response using current cache."""
        generated = []
        cache = self.cache

        for _ in range(max_tokens):
            seq_len = cache.get_seq_length()
            last_token = self.history_tokens[-1] if not generated else generated[-1]
            input_ids = torch.tensor([[last_token]])
            position_ids = torch.tensor([[seq_len]])

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
            cache = outputs.past_key_values
            next_token = outputs.logits[0, -1].argmax().item()

            if next_token == self.tokenizer.eos_token_id:
                break
            generated.append(next_token)

        self.cache = cache
        return self.tokenizer.decode(generated, skip_special_tokens=True)


class NoCompactionBaseline:
    """
    No compaction baseline: full context until exceeded.

    Runs without any compaction. Fails gracefully if context is exceeded.
    """

    def __init__(self, model, tokenizer, max_context: int = 4096):
        self.model = model
        self.tokenizer = tokenizer
        self.max_context = max_context

        # State
        self.cache: Optional[DynamicCache] = None
        self.history_tokens: List[int] = []
        self.turn_count: int = 0
        self.exceeded: bool = False

    def reset(self):
        self.cache = None
        self.history_tokens = []
        self.turn_count = 0
        self.exceeded = False

    def add_turn(self, text: str, role: str = "user") -> Tuple[str, TurnMetrics]:
        """Add a turn without any compaction."""
        import time

        start_time = time.time()
        self.turn_count += 1

        if self.exceeded:
            # Already exceeded, return empty
            return "", TurnMetrics(
                turn_idx=self.turn_count,
                tokens_in_sequence=len(self.history_tokens),
                kv_entries_reused=0,
                kv_entries_fresh=0,
                prefill_tokens=0,
                wall_clock_ms=0,
                compaction_event=False,
                response="[CONTEXT EXCEEDED]",
            )

        # Format the turn
        if role == "user":
            formatted = f"User: {text}\nAssistant:"
        else:
            formatted = f" {text}"

        new_tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

        # Check if would exceed context
        if len(self.history_tokens) + len(new_tokens) > self.max_context:
            self.exceeded = True
            elapsed_ms = (time.time() - start_time) * 1000
            return "", TurnMetrics(
                turn_idx=self.turn_count,
                tokens_in_sequence=len(self.history_tokens),
                kv_entries_reused=0,
                kv_entries_fresh=0,
                prefill_tokens=0,
                wall_clock_ms=elapsed_ms,
                compaction_event=False,
                response="[CONTEXT EXCEEDED]",
            )

        self.history_tokens.extend(new_tokens)
        kv_reused = 0
        kv_fresh = 0
        prefill_tokens = 0

        # Update cache
        if self.cache is None:
            # First turn - full prefill
            input_ids = torch.tensor([self.history_tokens])
            with torch.no_grad():
                outputs = self.model(input_ids, use_cache=True)
            self.cache = outputs.past_key_values
            kv_fresh = len(self.history_tokens)
            prefill_tokens = len(self.history_tokens)
        else:
            # Incremental
            kv_reused = self.cache.get_seq_length()
            seq_len = kv_reused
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
            kv_fresh = len(new_tokens)
            prefill_tokens = len(new_tokens)

        # Generate response
        response = ""
        if role == "user":
            response = self._generate_response()
            resp_tokens = self.tokenizer.encode(response, add_special_tokens=False)
            self.history_tokens.extend(resp_tokens)

        elapsed_ms = (time.time() - start_time) * 1000

        metrics = TurnMetrics(
            turn_idx=self.turn_count,
            tokens_in_sequence=len(self.history_tokens),
            kv_entries_reused=kv_reused,
            kv_entries_fresh=kv_fresh,
            prefill_tokens=prefill_tokens,
            wall_clock_ms=elapsed_ms,
            compaction_event=False,
            response=response,
        )

        return response, metrics

    def _generate_response(self, max_tokens: int = 50) -> str:
        """Generate response."""
        generated = []
        cache = self.cache

        for _ in range(max_tokens):
            seq_len = cache.get_seq_length()
            last_token = self.history_tokens[-1] if not generated else generated[-1]
            input_ids = torch.tensor([[last_token]])
            position_ids = torch.tensor([[seq_len]])

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
            cache = outputs.past_key_values
            next_token = outputs.logits[0, -1].argmax().item()

            if next_token == self.tokenizer.eos_token_id:
                break
            generated.append(next_token)

        self.cache = cache
        return self.tokenizer.decode(generated, skip_special_tokens=True)
