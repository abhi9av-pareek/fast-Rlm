from dataclasses import dataclass
from typing import Union, Dict, Any, Optional

@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_cost: float = 0.0
    llm_calls: int = 0
    llm_time: float = 0.0
    python_time: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def completion_tokens_per_second(self) -> float:
        if self.llm_time <= 0:
            return 0.0
        return self.completion_tokens / self.llm_time


class UsageAccumulator:
    def __init__(
        self,
        prompt_price_per_million: float = 0.15,
        cached_price_per_million: float = 0.05,
        completion_price_per_million: float = 0.60,
    ):
        self.stats = UsageStats()
        self.prompt_price_per_million = prompt_price_per_million
        self.cached_price_per_million = cached_price_per_million
        self.completion_price_per_million = completion_price_per_million

    def accumulate(self, other: Optional[Union[Dict[str, Any], UsageStats]]) -> None:
        if not other:
            return

        if isinstance(other, dict):
            prompt = other.get("prompt_tokens") or 0
            completion = other.get("completion_tokens") or 0
            cached = other.get("cached_tokens") or 0
            reasoning = other.get("reasoning_tokens") or 0
            llm_calls = other.get("llm_calls") or 0
            llm_time = other.get("llm_time") or 0.0
            python_time = other.get("python_time") or 0.0

            # Determine cost: use supplied cost or estimate it
            cost = other.get("total_cost") or other.get("cost")
            if cost is None:
                # Estimate cost
                active_prompt = max(0, prompt - cached)
                cost = (
                    (active_prompt * self.prompt_price_per_million) +
                    (cached * self.cached_price_per_million) +
                    (completion * self.completion_price_per_million)
                ) / 1_000_000

            self.stats.prompt_tokens += prompt
            self.stats.completion_tokens += completion
            self.stats.cached_tokens += cached
            self.stats.reasoning_tokens += reasoning
            self.stats.total_cost += float(cost)
            self.stats.llm_calls += llm_calls
            self.stats.llm_time += llm_time
            self.stats.python_time += python_time

        elif isinstance(other, UsageStats):
            self.stats.prompt_tokens += other.prompt_tokens
            self.stats.completion_tokens += other.completion_tokens
            self.stats.cached_tokens += other.cached_tokens
            self.stats.reasoning_tokens += other.reasoning_tokens
            self.stats.total_cost += other.total_cost
            self.stats.llm_calls += other.llm_calls
            self.stats.llm_time += other.llm_time
            self.stats.python_time += other.python_time
