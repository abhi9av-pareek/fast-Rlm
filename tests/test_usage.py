import unittest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fast_rlm.usage import UsageStats, UsageAccumulator


class TestUsageTracker(unittest.TestCase):
    def test_initial_usage(self):
        stats = UsageStats()
        self.assertEqual(stats.prompt_tokens, 0)
        self.assertEqual(stats.completion_tokens, 0)
        self.assertEqual(stats.cached_tokens, 0)
        self.assertEqual(stats.reasoning_tokens, 0)
        self.assertEqual(stats.total_cost, 0.0)
        self.assertEqual(stats.llm_calls, 0)
        self.assertEqual(stats.llm_time, 0.0)
        self.assertEqual(stats.python_time, 0.0)
        self.assertEqual(stats.total_tokens, 0)
        self.assertEqual(stats.completion_tokens_per_second, 0.0)

    def test_accumulation_multiple_calls(self):
        accumulator = UsageAccumulator()
        
        # Call 1
        accumulator.accumulate({
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "cached_tokens": 300,
            "reasoning_tokens": 40,
            "cost": 0.015,
            "llm_calls": 1,
            "llm_time": 2.5,
            "python_time": 0.1,
        })

        # Call 2
        accumulator.accumulate({
            "prompt_tokens": 2000,
            "completion_tokens": 400,
            "cached_tokens": 600,
            "reasoning_tokens": 80,
            "cost": 0.030,
            "llm_calls": 1,
            "llm_time": 3.5,
            "python_time": 0.2,
        })

        stats = accumulator.stats
        self.assertEqual(stats.prompt_tokens, 3000)
        self.assertEqual(stats.completion_tokens, 600)
        self.assertEqual(stats.cached_tokens, 900)
        self.assertEqual(stats.reasoning_tokens, 120)
        self.assertAlmostEqual(stats.total_cost, 0.045)
        self.assertEqual(stats.llm_calls, 2)
        self.assertEqual(stats.llm_time, 6.0)
        self.assertAlmostEqual(stats.python_time, 0.3)
        self.assertEqual(stats.total_tokens, 3600)
        self.assertAlmostEqual(stats.completion_tokens_per_second, 100.0)

    def test_cost_estimation_fallback(self):
        # Without cost provided, should estimate
        accumulator = UsageAccumulator(
            prompt_price_per_million=0.20,
            cached_price_per_million=0.10,
            completion_price_per_million=0.80,
        )

        accumulator.accumulate({
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "cached_tokens": 400,
            "reasoning_tokens": 100,
            # no cost provided
        })

        # active prompt = 600 * 0.20 / 1M = 0.000120
        # cached = 400 * 0.10 / 1M = 0.000040
        # completion = 500 * 0.80 / 1M = 0.000400
        # Estimated cost = 0.000560
        self.assertAlmostEqual(accumulator.stats.total_cost, 0.000560)

    def test_zero_time_edge_case(self):
        stats = UsageStats(completion_tokens=100, llm_time=0.0)
        self.assertEqual(stats.completion_tokens_per_second, 0.0)

    def test_backward_compatibility_json_logs(self):
        # Legacy logs only had prompt_tokens, completion_tokens, cached_tokens, cost, total_tokens.
        # Check that accumulator handles them gracefully (using fallback pricing for cost if missing, or using the supplied cost).
        accumulator = UsageAccumulator(
            prompt_price_per_million=0.15,
            cached_price_per_million=0.05,
            completion_price_per_million=0.60
        )

        # Legacy dict with cost
        legacy_data_with_cost = {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "cached_tokens": 0,
            "total_tokens": 600,
            "cost": 0.002,
        }
        accumulator.accumulate(legacy_data_with_cost)
        self.assertEqual(accumulator.stats.total_cost, 0.002)

        # Legacy dict without cost
        legacy_data_no_cost = {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "cached_tokens": 200,
            "total_tokens": 1200,
        }
        accumulator.accumulate(legacy_data_no_cost)
        # Estimated for legacy_data_no_cost:
        # active prompt = 800 * 0.15 / 1M = 0.000120
        # cached = 200 * 0.05 / 1M = 0.000010
        # completion = 200 * 0.60 / 1M = 0.000120
        # Estimated = 0.000250
        # Cumulative cost = 0.002 + 0.000250 = 0.00225
        self.assertAlmostEqual(accumulator.stats.total_cost, 0.00225)


if __name__ == "__main__":
    unittest.main()
