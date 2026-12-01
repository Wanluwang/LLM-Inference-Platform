
export type ChatMessage = {
  role: "system" | "user" | "assistant";
  content: string;
};

type StreamChunk = {
  text: string;
  finish_reason: string | null;
  request_id: string | null;
};

type StreamChatParams = {
  model: string;
  messages: ChatMessage[];
  temperature: number;
  onToken: (text: string) => void;
};

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export async function streamChatCompletion({
  model,
  messages,
  temperature,
  onToken,
}: StreamChatParams): Promise<void> {
  const response = await fetch(
    `${API_BASE}/v1/chat/completions/stream`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages,
        temperature,
        max_tokens: 2048,
        stream: true,
      }),
    }
  );

  if (!response.ok) {
    throw new Error(`API Error: ${response.status}`);
  }

  if (!response.body) {
    throw new Error("Response body is empty");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();

    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";

    for (const event of events) {
      const data = event
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trim())
        .join("\n");

      if (!data) continue;

      if (data === "[DONE]") {
        return;
      }

      const chunk = JSON.parse(data) as StreamChunk;

      if (chunk.text) {
        onToken(chunk.text);
      }
    }
  }
}


export type ModelInfo = {
  id: string;
  object: string;
  status: string;
};

type ModelListResponse = {
  object: string;
  data: ModelInfo[];
};

export async function getModels(): Promise<ModelInfo[]> {
  const response = await fetch(`${API_BASE}/v1/models`);

  if (!response.ok) {
    throw new Error(`Failed to fetch models: ${response.status}`);
  }

  const result: ModelListResponse = await response.json();

  return result.data;
}


const ADMIN_API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

// KV Cache Stats
export type KVCacheStats = {
  cache_size: number;
  max_memory_mb: number;
  memory_used_mb: number;
  memory_utilization: number;
  block_size: number;
  total_lookups: number;
  cache_hits: number;
  hit_rate: number;
  total_tokens: number;
  tokens_saved: number;
  tokens_saved_ratio: number;
};

export async function getKVCacheStats(): Promise<KVCacheStats> {
  const response = await fetch(`${ADMIN_API_BASE}/v1/kv-cache/stats`);

  if (!response.ok) {
    throw new Error(`Failed to fetch KV Cache stats: ${response.status}`);
  }

  return response.json();
}

// Routing Stats
export type RoutingModelStats = {
  endpoint: string;
  active_requests: number;
  cost_per_1k: number;
  quality_score: number;
  p95_latency: number;
};

export type RoutingStats = {
  strategy: string;
  total_models: number;
  total_active_requests: number;
  models: Record<string, RoutingModelStats>;
};

export async function getRoutingStats(): Promise<RoutingStats> {
  const response = await fetch(`${ADMIN_API_BASE}/v1/routing/stats`);

  if (!response.ok) {
    throw new Error(`Failed to fetch routing stats: ${response.status}`);
  }

  return response.json();
}

// Batch Scheduler Stats
export type BatchStats = {
  queue_size: number;
  max_batch_size: number;
  max_wait_ms: number;
  effective_max_wait_ms: number;
  adaptive: boolean;
  batches_processed: number;
  requests_processed: number;
  requests_failed: number;
  average_batch_size: number;
  average_wait_time_ms: number;
  average_processing_time_ms: number;
  max_queue_size: number;
  recent_batches: {
    batch_size: number;
    average_wait_time_ms: number;
  }[];
};

export async function getBatchStats(): Promise<BatchStats> {
  const response = await fetch(`${ADMIN_API_BASE}/v1/batch/stats`);

  if (!response.ok) {
    throw new Error(`Failed to fetch batch stats: ${response.status}`);
  }

  return response.json();
}

// Prefetch Model
export type PrefetchResult = {
  model_id: string;
  status: string;
  loaded_at: number;
  last_accessed: number;
  access_count: number;
};

export async function prefetchModel(
  modelId: string
): Promise<PrefetchResult> {
  const response = await fetch(
    `${ADMIN_API_BASE}/v1/cold-start/prefetch/${encodeURIComponent(modelId)}`,
    {
      method: "POST",
    }
  );

  if (!response.ok) {
    throw new Error(`Failed to prefetch model: ${response.status}`);
  }

  return response.json();
}

export async function getMetricsText(): Promise<string> {
  const response = await fetch(`${ADMIN_API_BASE}/metrics`);

  if (!response.ok) {
    throw new Error(`Failed to fetch metrics: ${response.status}`);
  }

  return response.text();
}

