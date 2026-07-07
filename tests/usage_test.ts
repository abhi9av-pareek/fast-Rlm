import { assertEquals, assertNotEquals, assert } from "jsr:@std/assert@^1.0.0";
import { trackUsage, trackPythonTime, getTotalUsage, resetUsage, PROMPT_PRICE_PER_M, CACHED_PRICE_PER_M, COMPLETION_PRICE_PER_M } from "../src/usage.ts";
import type { Usage } from "../src/call_llm.ts";

Deno.test("initial usage is zeroed", () => {
    resetUsage();
    const u = getTotalUsage();
    assertEquals(u.prompt_tokens, 0);
    assertEquals(u.completion_tokens, 0);
    assertEquals(u.total_tokens, 0);
    assertEquals(u.cached_tokens, 0);
    assertEquals(u.reasoning_tokens, 0);
    assertEquals(u.cost, undefined);
    assertEquals(u.llm_calls, 0);
    assertEquals(u.llm_time, 0);
    assertEquals(u.python_time, 0);
});

Deno.test("accumulation across multiple LLM calls", () => {
    resetUsage();

    const call1: Usage = {
        prompt_tokens: 1000,
        completion_tokens: 200,
        total_tokens: 1200,
        cached_tokens: 500,
        reasoning_tokens: 50,
        cost: undefined,
    };
    trackUsage(call1, 2.5);

    const call2: Usage = {
        prompt_tokens: 2000,
        completion_tokens: 400,
        total_tokens: 2400,
        cached_tokens: 1000,
        reasoning_tokens: 100,
        cost: 0.05,
    };
    trackUsage(call2, 3.5);

    const total = getTotalUsage();
    assertEquals(total.prompt_tokens, 3000);
    assertEquals(total.completion_tokens, 600);
    assertEquals(total.total_tokens, 3600);
    assertEquals(total.cached_tokens, 1500);
    assertEquals(total.reasoning_tokens, 150);
    assertEquals(total.llm_calls, 2);
    assertEquals(total.llm_time, 6.0);

    // Call 1 cost estimated: prompt_active = 500, cached = 500, comp = 200
    // prompt_active_cost = 500 * 0.15 / 1M = 0.000075
    // cached_cost = 500 * 0.05 / 1M = 0.000025
    // completion_cost = 200 * 0.60 / 1M = 0.000120
    // Call 1 Cost = 0.000220
    // Call 2 cost is explicitly 0.05
    // Total cost = 0.050220
    assertEquals(total.cost, 0.050220);
});

Deno.test("Python timing accumulation", () => {
    resetUsage();
    trackPythonTime(1.23);
    trackPythonTime(2.45);
    const u = getTotalUsage();
    assertEquals(u.python_time, 3.68);
});

Deno.test("zero-time edge cases", () => {
    resetUsage();
    // Timing is 0
    const call: Usage = {
        prompt_tokens: 10,
        completion_tokens: 5,
        total_tokens: 15,
        cached_tokens: 0,
        reasoning_tokens: 0,
        cost: 0,
    };
    trackUsage(call, 0.0);
    const total = getTotalUsage();
    assertEquals(total.llm_time, 0.0);
    assertEquals(total.llm_calls, 1);
});
