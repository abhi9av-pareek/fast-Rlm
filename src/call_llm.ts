import { OpenAI } from "openai";
import chalk from "npm:chalk@5";
import { buildSystemPrompt, PromptOptions } from "./prompt.ts";
import { createVertexClient, refreshVertexClient, isVertexModel, stripVertexPrefix } from "./vertex.ts";
import { confirmAcpDelegation, generateAcpCode, isAcpModel } from "./acp.ts";
import { anthropicApiKey, confirmAnthropicDelegation, generateAnthropicCode, isAnthropicModel } from "./anthropic.ts";

const DEFAULT_MAX_RETRIES = 3;
const DEFAULT_TIMEOUT_MS = 600000;

export interface ApiRetryOptions {
    maxRetries?: number;
    timeout?: number;
}

export interface Usage {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    cached_tokens: number;
    reasoning_tokens: number;
    cost: number | undefined;
    llm_calls?: number;
    llm_time?: number;
    python_time?: number;
}


export interface CodeReturn {
    code: string;
    success: boolean;
    message: any;
    usage: Usage;
}

// The default backend is any OpenAI-compatible API (OpenAI, DeepSeek, OpenRouter,
// or anything else via RLM_MODEL_BASE_URL) — OpenRouter is just the default base
// URL, not a requirement. The key resolves from RLM_MODEL_API_KEY, then
// OPENAI_API_KEY, then OPENROUTER_API_KEY.
const apiKey = Deno.env.get("RLM_MODEL_API_KEY") || Deno.env.get("OPENAI_API_KEY") || Deno.env.get("OPENROUTER_API_KEY");

function getBaseURL(modelName: string): string {
    const envBaseURL = Deno.env.get("RLM_MODEL_BASE_URL");
    if (envBaseURL) {
        return envBaseURL;
    }
    if (/^qwen/i.test(modelName) || /^llama/i.test(modelName) || modelName.includes("local")) {
        return "http://localhost:11434/v1";
    }
    return "https://openrouter.ai/api/v1";
}

const vertexMode = Deno.env.get("RLM_VERTEX_AI") === "1";

function requireModelApiKey(modelName?: string, resolvedBaseURL?: string): string {
    if (!apiKey) {
        const isLocal = (modelName && (/^qwen/i.test(modelName) || /^llama/i.test(modelName) || modelName.includes("local"))) ||
                        (resolvedBaseURL && (resolvedBaseURL.includes("localhost") || resolvedBaseURL.includes("127.0.0.1")));
        if (isLocal) {
            return "local";
        }
        throw new Error(
            "No API key for the OpenAI-compatible backend. Set RLM_MODEL_API_KEY " +
            "(or OPENAI_API_KEY) to your key, e.g.: export RLM_MODEL_API_KEY='sk-...'. " +
            "Point it at any OpenAI-compatible endpoint (OpenAI, DeepSeek, OpenRouter, …) " +
            "via RLM_MODEL_BASE_URL.\n" +
            "For Vertex AI, set RLM_VERTEX_AI=1 and GOOGLE_CLOUD_PROJECT instead.\n" +
            "For Anthropic models, set ANTHROPIC_API_KEY instead.\n" +
            "(ACP agents such as acp:opencode need no API key.)",
        );
    }
    return apiKey;
}

let vertexClient: OpenAI | null = null;

export async function generate_code(
    messages: any[],
    model_name: string,
    is_leaf_agent: boolean = false,
    options?: ApiRetryOptions,
    promptOpts?: PromptOptions,
    // Arbitrary extra params (temperature, top_p, seed, ...) spread into the
    // chat.completions.create call. Passed end-to-end from run(llm_kwargs=...).
    llmKwargs?: Record<string, unknown> | null
): Promise<CodeReturn> {
    const isReasoning = /qwen3|deepseek-r1|reasoning/i.test(model_name);
    const resolvedPromptOpts = {
        isReasoningModel: isReasoning,
        ...(promptOpts ?? {})
    };

    // ACP agents (e.g. "acp:codex") are a separate backend — see acp.ts.
    if (isAcpModel(model_name)) {
        return generateAcpCode(messages, model_name, is_leaf_agent, options, resolvedPromptOpts, llmKwargs);
    }

    const resolvedBaseURL = getBaseURL(model_name);

    // Claude models prefer the native Anthropic API (anthropic.ts) when a key is
    // set; on any failure fall through to the OpenAI/OpenRouter path below with the
    // original model string. Explicit Vertex (prefix or RLM_VERTEX_AI) wins.
    if (isAnthropicModel(model_name) && anthropicApiKey() && !isVertexModel(model_name) && !vertexMode) {
        try {
            return await generateAnthropicCode(messages, model_name, is_leaf_agent, options, resolvedPromptOpts, llmKwargs);
        } catch (error) {
            const msg = error instanceof Error ? error.message : String(error);
            console.error(chalk.yellow(`⚠ Anthropic endpoint unavailable (${msg}); falling back to ${resolvedBaseURL}`));
        }
    }

    const maxRetries = options?.maxRetries ?? DEFAULT_MAX_RETRIES;
    const timeout = options?.timeout ?? DEFAULT_TIMEOUT_MS;

    let client: OpenAI;
    let resolvedModel = model_name;

    if (isVertexModel(model_name) || vertexMode) {
        resolvedModel = isVertexModel(model_name) ? stripVertexPrefix(model_name) : model_name;
        if (!vertexClient) {
            vertexClient = await createVertexClient({ maxRetries, timeout });
        } else {
            vertexClient = await refreshVertexClient(vertexClient, { maxRetries, timeout });
        }
        client = vertexClient;
    } else {
        client = new OpenAI({
            apiKey: requireModelApiKey(model_name, resolvedBaseURL),
            baseURL: resolvedBaseURL,
            maxRetries: maxRetries,
            timeout: timeout,
        });
    }

    try {
        // deno-lint-ignore no-explicit-any
        const createParams: any = {
            model: resolvedModel,
            messages: [
                { role: "system", content: buildSystemPrompt(is_leaf_agent, resolvedPromptOpts) },
                ...messages
            ],
            ...(llmKwargs ?? {}),
        };
        const completion = await client.chat.completions.create(createParams);

        const content = completion.choices[0].message.content || "";

        const replMatches = [...content.matchAll(/```repl([\s\S]*?)```/g)];
        let code = replMatches.map(m => m[1].trim()).join("\n");

        const usage: Usage = {
            prompt_tokens: completion.usage?.prompt_tokens ?? 0,
            completion_tokens: completion.usage?.completion_tokens ?? 0,
            total_tokens: completion.usage?.total_tokens ?? 0,
            cached_tokens: completion.usage?.prompt_tokens_details?.cached_tokens ?? 0,
            reasoning_tokens: completion.usage?.completion_tokens_details?.reasoning_tokens ?? 0,
            cost: (completion.usage as any)?.cost ?? undefined,
        };

        if (!code) {
            return {
                code: "",
                success: false,
                message: completion.choices[0].message,
                usage,
            };
        }

        return {
            code,
            success: true,
            message: completion.choices[0].message,
            usage,
        };
    } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        console.error(chalk.red(`✖ API call failed: ${msg}`));
        throw error;
    }
}

export interface ConfirmResult {
    approve: boolean;
    reason: string;
    usage: Usage;
}

/**
 * Compression-guard self-check. Reuses the subagent's exact opening prefix
 * (same system prompt + same probe messages) so the provider KV-cache is shared
 * with the real run, then appends a YES/NO confirmation question. Parsing is
 * fail-open: anything not clearly starting with "NO" is treated as approval.
 */
export async function confirmDelegation(
    baseMessages: any[],
    confirmQuestion: string,
    model_name: string,
    is_leaf_agent: boolean,
    options?: ApiRetryOptions,
    promptOpts?: PromptOptions,
    llmKwargs?: Record<string, unknown> | null
): Promise<ConfirmResult> {
    const isReasoning = /qwen3|deepseek-r1|reasoning/i.test(model_name);
    const resolvedPromptOpts = {
        isReasoningModel: isReasoning,
        ...(promptOpts ?? {})
    };

    const resolvedBaseURL = getBaseURL(model_name);

    if (isAcpModel(model_name)) {
        return confirmAcpDelegation(baseMessages, confirmQuestion, model_name, is_leaf_agent, options, resolvedPromptOpts, llmKwargs);
    }

    if (isAnthropicModel(model_name) && anthropicApiKey() && !isVertexModel(model_name) && !vertexMode) {
        try {
            return await confirmAnthropicDelegation(baseMessages, confirmQuestion, model_name, is_leaf_agent, options, resolvedPromptOpts, llmKwargs);
        } catch (error) {
            const msg = error instanceof Error ? error.message : String(error);
            console.error(chalk.yellow(`⚠ Anthropic endpoint unavailable (${msg}); falling back to ${resolvedBaseURL}`));
        }
    }

    let client: OpenAI;
    let resolvedModel = model_name;

    if (isVertexModel(model_name) || vertexMode) {
        resolvedModel = isVertexModel(model_name) ? stripVertexPrefix(model_name) : model_name;
        if (!vertexClient) {
            vertexClient = await createVertexClient({
                maxRetries: options?.maxRetries ?? DEFAULT_MAX_RETRIES,
                timeout: options?.timeout ?? DEFAULT_TIMEOUT_MS,
            });
        } else {
            vertexClient = await refreshVertexClient(vertexClient, {
                maxRetries: options?.maxRetries ?? DEFAULT_MAX_RETRIES,
                timeout: options?.timeout ?? DEFAULT_TIMEOUT_MS,
            });
        }
        client = vertexClient;
    } else {
        client = new OpenAI({
            apiKey: requireModelApiKey(model_name, resolvedBaseURL),
            baseURL: resolvedBaseURL,
            maxRetries: options?.maxRetries ?? DEFAULT_MAX_RETRIES,
            timeout: options?.timeout ?? DEFAULT_TIMEOUT_MS,
        });
    }

    // deno-lint-ignore no-explicit-any
    const createParams: any = {
        model: resolvedModel,
        messages: [
            { role: "system", content: buildSystemPrompt(is_leaf_agent, resolvedPromptOpts) },
            ...baseMessages,
            { role: "user", content: confirmQuestion },
        ],
        ...(llmKwargs ?? {}),
    };
    const completion = await client.chat.completions.create(createParams);
    const content = (completion.choices[0].message.content || "").trim();

    const usage: Usage = {
        prompt_tokens: completion.usage?.prompt_tokens ?? 0,
        completion_tokens: completion.usage?.completion_tokens ?? 0,
        total_tokens: completion.usage?.total_tokens ?? 0,
        cached_tokens: completion.usage?.prompt_tokens_details?.cached_tokens ?? 0,
        reasoning_tokens: completion.usage?.completion_tokens_details?.reasoning_tokens ?? 0,
        cost: (completion.usage as any)?.cost ?? undefined,
    };

    // Fail-open: only an explicit "NO" (as the first word) rejects.
    const firstWord = content.replace(/^[^a-zA-Z]+/, "").slice(0, 4).toUpperCase();
    const approve = !firstWord.startsWith("NO");
    return { approve, reason: content || "(no reason given)", usage };
}

if (import.meta.main) {
    // Test with a dummy context
    const query_context = "Just return fibonacci sequence";
    const out = await generate_code([
        { "role": "user", "content": query_context },
    ], "gpt-5-mini"
    );
    console.log(out)

}

