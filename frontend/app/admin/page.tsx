
"use client";

import { useCallback, useEffect, useState } from "react";

import {
  getModels,
  getKVCacheStats,
  getRoutingStats,
  getBatchStats,
  prefetchModel,
  type ModelInfo,
  type KVCacheStats,
  type RoutingStats,
  type BatchStats,
} from "@/lib/api";

import { useMetricsHistory } from "@/lib/useMetricsHistory";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";

export default function AdminPage() {
  // Metrics history Hook must be called inside the component
  const metricsHistory = useMetricsHistory();

  // Dashboard states
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [kvStats, setKvStats] = useState<KVCacheStats | null>(null);
  const [routingStats, setRoutingStats] = useState<RoutingStats | null>(null);
  const [batchStats, setBatchStats] = useState<BatchStats | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [prefetching, setPrefetching] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");

  // Load dashboard data
  const loadDashboard = useCallback(async () => {
    try {
      const [modelData, kvData, routingData, batchData] =
        await Promise.all([
          getModels(),
          getKVCacheStats(),
          getRoutingStats(),
          getBatchStats(),
        ]);

      setModels(modelData);
      setKvStats(kvData);
      setRoutingStats(routingData);
      setBatchStats(batchData);

      setSelectedModel((current) => {
        if (current && modelData.some((model) => model.id === current)) {
          return current;
        }

        return modelData[0]?.id ?? "";
      });

      setError(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to load dashboard."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  // Refresh dashboard every 5 seconds
  useEffect(() => {
    void loadDashboard();

    const interval = window.setInterval(() => {
      void loadDashboard();
    }, 5000);

    return () => window.clearInterval(interval);
  }, [loadDashboard]);

  // Prefetch selected model
  const handlePrefetch = async () => {
    if (!selectedModel || prefetching) return;

    setPrefetching(true);
    setError(null);

    try {
      await prefetchModel(selectedModel);
      await loadDashboard();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Prefetch failed."
      );
    } finally {
      setPrefetching(false);
    }
  };

  if (loading) {
    return (
      <p className="text-slate-400">
        Loading dashboard...
      </p>
    );
  }

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div>
        <h1 className="text-3xl font-bold">
          Admin Dashboard
        </h1>

        <p className="mt-2 text-slate-400">
          Monitor models, KV Cache, routing, and batch scheduling.
        </p>
      </div>

      {/* Error Message */}
      {error && (
        <p className="rounded-lg border border-red-800 bg-red-950 p-3 text-red-300">
          {error}
        </p>
      )}

      {/* KV Cache */}
      <section className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-lg font-semibold">
          KV Cache
        </h2>

        <p className="mt-3 text-3xl font-bold text-blue-400">
          {((kvStats?.hit_rate ?? 0) * 100).toFixed(1)}%
        </p>

        <p className="text-sm text-slate-400">
          Hit Rate
        </p>
      </section>

      {/* Loaded Models and Prefetch */}
      <section className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-lg font-semibold">
          Loaded Models
        </h2>

        <div className="mt-3 space-y-2">
          {models.length === 0 ? (
            <p className="text-sm text-slate-400">
              No models loaded.
            </p>
          ) : (
            models.map((model) => (
              <div
                key={model.id}
                className="flex justify-between rounded-lg bg-slate-800 p-3"
              >
                <span>{model.id}</span>

                <span className="text-sm text-green-400">
                  {model.status}
                </span>
              </div>
            ))
          )}
        </div>

        <div className="mt-4 flex gap-3">
          <select
            value={selectedModel}
            onChange={(event) =>
              setSelectedModel(event.target.value)
            }
            disabled={models.length === 0 || prefetching}
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2"
          >
            {models.map((model) => (
              <option key={model.id} value={model.id}>
                {model.id}
              </option>
            ))}
          </select>

          <button
            onClick={() => void handlePrefetch()}
            disabled={!selectedModel || prefetching}
            className="rounded-lg bg-blue-600 px-4 py-2 hover:bg-blue-500 disabled:opacity-50"
          >
            {prefetching ? "Prefetching..." : "Prefetch"}
          </button>
        </div>
      </section>

      {/* Model Routing */}
      <section className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-lg font-semibold">
          Model Routing
        </h2>

        <div className="mt-3 grid grid-cols-2 gap-4 md:grid-cols-3">
          <div>
            <p className="text-sm text-slate-400">
              Strategy
            </p>
            <p className="font-semibold">
              {routingStats?.strategy ?? "-"}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Total Models
            </p>
            <p className="font-semibold">
              {routingStats?.total_models ?? 0}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Active Requests
            </p>
            <p className="font-semibold">
              {routingStats?.total_active_requests ?? 0}
            </p>
          </div>
        </div>
      </section>

      {/* Batch Scheduler */}
      <section className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-lg font-semibold">
          Batch Scheduler
        </h2>

        <div className="mt-3 grid grid-cols-2 gap-4 md:grid-cols-3">
          <div>
            <p className="text-sm text-slate-400">
              Queue Size
            </p>
            <p className="font-semibold">
              {batchStats?.queue_size ?? 0}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Batches Processed
            </p>
            <p className="font-semibold">
              {batchStats?.batches_processed ?? 0}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Requests Processed
            </p>
            <p className="font-semibold">
              {batchStats?.requests_processed ?? 0}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Average Batch Size
            </p>
            <p className="font-semibold">
              {batchStats?.average_batch_size ?? 0}
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Average Wait Time
            </p>
            <p className="font-semibold">
              {(batchStats?.average_wait_time_ms ?? 0).toFixed(2)} ms
            </p>
          </div>

          <div>
            <p className="text-sm text-slate-400">
              Failed Requests
            </p>
            <p className="font-semibold">
              {batchStats?.requests_failed ?? 0}
            </p>
          </div>
        </div>
      </section>
      {/* Metrics Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">

        {/* Latency Chart */}
        <section className="rounded-xl border border-slate-700 bg-slate-900 p-5">
          <h2 className="mb-2 text-lg font-semibold">
            Request Latency
          </h2>

          <p className="mb-4 text-sm text-slate-400">
            Average latency per 5-second interval (ms)
          </p>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={metricsHistory}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#334155"
                />

                <XAxis
                  dataKey="time"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />

                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "8px",
                  }}
                  formatter={(value) => [
                    `${value} ms`,
                    "Latency",
                  ]}
                />

                <Line
                  type="monotone"
                  dataKey="latencyMs"
                  name="Latency"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* QPS Chart */}
        <section className="rounded-xl border border-slate-700 bg-slate-900 p-5">
          <h2 className="mb-2 text-lg font-semibold">
            Requests Per Second
          </h2>

          <p className="mb-4 text-sm text-slate-400">
            Throughput per 5-second interval
          </p>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricsHistory}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#334155"
                />

                <XAxis
                  dataKey="time"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />

                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "8px",
                  }}
                  formatter={(value) => [
                    `${value} req/s`,
                    "QPS",
                  ]}
                />

                <Bar
                  dataKey="qps"
                  name="QPS"
                  fill="#818cf8"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}
