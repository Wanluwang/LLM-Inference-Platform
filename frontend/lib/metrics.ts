
export type PrometheusMetrics = {
  requestTotal: number;
  durationSum: number;
  durationCount: number;
};

export function parsePrometheusMetrics(
  metricsText: string,
): PrometheusMetrics {
  let requestTotal = 0;
  let durationSum = 0;
  let durationCount = 0;

  const lines = metricsText.split("\n");

  for (const line of lines) {
    const trimmed = line.trim();

    // Ignore comments and empty lines
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }

    // Separate metric name / labels from its value
    const match = trimmed.match(/^([^{\s]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$/);

    if (!match) {
      continue;
    }

    const metricName = match[1];
    const value = Number(match[2]);

    if (!Number.isFinite(value)) {
      continue;
    }

    if (metricName === "llm_request_total") {
      // Sum all model/status combinations
      requestTotal += value;
    } else if (
      metricName === "llm_request_duration_seconds_sum"
    ) {
      durationSum += value;
    } else if (
      metricName === "llm_request_duration_seconds_count"
    ) {
      durationCount += value;
    }
  }

  return {
    requestTotal,
    durationSum,
    durationCount,
  };
}
const sample = `
# HELP llm_request_total Total requests
# TYPE llm_request_total counter
llm_request_total{model="llama-3",status="success"} 10
llm_request_total{model="llama-3",status="error"} 2
llm_request_duration_seconds_sum{engine="mock",model="llama-3"} 4.2
llm_request_duration_seconds_count{engine="mock",model="llama-3"} 10
`;

console.log(parsePrometheusMetrics(sample));
