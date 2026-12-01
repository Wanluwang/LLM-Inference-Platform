
"use client";

import { useEffect, useRef, useState } from "react";
import { getMetricsText } from "./api";
import { parsePrometheusMetrics } from "./metrics";

export type MetricsSample = {
  time: string;
  qps: number;
  latencyMs: number;
};

export function useMetricsHistory() {
  const [history, setHistory] = useState<MetricsSample[]>([]);

  const previousRef = useRef<{
    timestamp: number;
    requestTotal: number;
    durationSum: number;
    durationCount: number;
  } | null>(null);

  useEffect(() => {
    let active = true;

    async function collectMetrics() {
      try {
        const text = await getMetricsText();
        const current = parsePrometheusMetrics(text);
        const now = Date.now();

        const previous = previousRef.current;

        if (previous) {
          const elapsedSeconds = (now - previous.timestamp) / 1000;

          // Handle counter reset after backend restart
          const requestDelta =
            current.requestTotal >= previous.requestTotal
              ? current.requestTotal - previous.requestTotal
              : current.requestTotal;

          const durationSumDelta =
            current.durationSum >= previous.durationSum
              ? current.durationSum - previous.durationSum
              : current.durationSum;

          const durationCountDelta =
            current.durationCount >= previous.durationCount
              ? current.durationCount - previous.durationCount
              : current.durationCount;

          const qps =
            elapsedSeconds > 0 ? requestDelta / elapsedSeconds : 0;

          const latencyMs =
            durationCountDelta > 0
              ? (durationSumDelta / durationCountDelta) * 1000
              : 0;

          if (active) {
            setHistory((old) =>
              [
                ...old,
                {
                  time: new Date(now).toLocaleTimeString(),
                  qps: Number(qps.toFixed(2)),
                  latencyMs: Number(latencyMs.toFixed(2)),
                },
              ].slice(-20),
            );
          }
        }

        previousRef.current = {
          timestamp: now,
          requestTotal: current.requestTotal,
          durationSum: current.durationSum,
          durationCount: current.durationCount,
        };
      } catch (error) {
        console.error("Failed to collect Prometheus metrics:", error);
      }
    }

    collectMetrics();

    const interval = setInterval(collectMetrics, 5000);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  return history;
}
