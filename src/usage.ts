/**
 * Global usage tracker across all subagents
 */

import type { Usage } from "./call_llm.ts";

export const PROMPT_PRICE_PER_M = 0.15;
export const CACHED_PRICE_PER_M = 0.05;
export const COMPLETION_PRICE_PER_M = 0.60;

let globalUsage: Usage = {
    prompt_tokens: 0,
    completion_tokens: 0,
    total_tokens: 0,
    cached_tokens: 0,
    reasoning_tokens: 0,
    cost: undefined,
    llm_calls: 0,
    llm_time: 0,
    python_time: 0,
};

// Running count of LLM calls across ALL agents (root + every sub-agent) and
// every backend (openai/vertex/acp). Backs the max_global_calls budget — the
// stop gap that works for ACP, where token/cost usage is always zero.
let globalCalls = 0;

export function trackCall(): void {
    globalCalls += 1;
}

export function getTotalCalls(): number {
    return globalCalls;
}

export function trackUsage(usage: Usage, durationSeconds?: number): void {
    globalUsage.prompt_tokens += usage.prompt_tokens || 0;
    globalUsage.completion_tokens += usage.completion_tokens || 0;
    globalUsage.total_tokens += usage.total_tokens || 0;
    globalUsage.cached_tokens += usage.cached_tokens || 0;
    globalUsage.reasoning_tokens += usage.reasoning_tokens || 0;
    
    // Determine cost: use supplied cost or estimate it
    let cost = usage.cost;
    if (cost === undefined || cost === null || cost === 0) {
        const promptActive = Math.max(0, (usage.prompt_tokens || 0) - (usage.cached_tokens || 0));
        cost = (
            promptActive * PROMPT_PRICE_PER_M +
            (usage.cached_tokens || 0) * CACHED_PRICE_PER_M +
            (usage.completion_tokens || 0) * COMPLETION_PRICE_PER_M
        ) / 1000000;
    }
    globalUsage.cost = (globalUsage.cost ?? 0) + cost;

    if (durationSeconds !== undefined) {
        globalUsage.llm_time = (globalUsage.llm_time ?? 0) + durationSeconds;
        globalUsage.llm_calls = (globalUsage.llm_calls ?? 0) + 1;
    }
}

export function trackPythonTime(durationSeconds: number): void {
    globalUsage.python_time = (globalUsage.python_time ?? 0) + durationSeconds;
}

export function getTotalUsage(): Usage {
    return { ...globalUsage };
}

export function resetUsage(): void {
    globalUsage = {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        cached_tokens: 0,
        reasoning_tokens: 0,
        cost: undefined,
        llm_calls: 0,
        llm_time: 0,
        python_time: 0,
    };
    globalCalls = 0;
}
