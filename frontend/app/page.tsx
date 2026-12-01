
import Link from "next/link";
import {
  Activity,
  Cpu,
  Database,
  Clock3,
  MessageSquare,
  Settings2,
  ArrowUpRight,
  Zap,
  Network,
  Layers3,
  Terminal,
  Server,
  GitBranch,
} from "lucide-react";

const metrics = [
  {
    title: "Throughput",
    value: "128.5",
    unit: "req / sec",
    description: "Inference requests per second",
    icon: Activity,
    accent: "text-violet-400",
    glow: "bg-violet-500/10",
  },
  {
    title: "GPU Utilization",
    value: "76%",
    unit: "utilization",
    description: "Average accelerator usage",
    icon: Cpu,
    accent: "text-cyan-400",
    glow: "bg-cyan-500/10",
  },
  {
    title: "KV Cache Hit Rate",
    value: "85.2%",
    unit: "hit rate",
    description: "Prefix cache efficiency",
    icon: Database,
    accent: "text-emerald-400",
    glow: "bg-emerald-500/10",
  },
  {
    title: "Cold Start",
    value: "1.2s",
    unit: "avg. load time",
    description: "Average model loading time",
    icon: Clock3,
    accent: "text-amber-400",
    glow: "bg-amber-500/10",
  },
];

const capabilities = [
  {
    icon: GitBranch,
    title: "Intelligent Model Routing",
    description:
      "Route requests across models based on latency, cost, and workload.",
    color: "text-violet-400",
  },
  {
    icon: Layers3,
    title: "Continuous Batching",
    description:
      "Group incoming requests to improve GPU throughput and utilization.",
    color: "text-cyan-400",
  },
  {
    icon: Database,
    title: "KV Cache Management",
    description:
      "Reuse shared prefixes and manage cache resources efficiently.",
    color: "text-emerald-400",
  },
  {
    icon: Server,
    title: "Model Lifecycle",
    description:
      "Manage model loading, unloading, and warm pools on demand.",
    color: "text-amber-400",
  },
];

export default function HomePage() {
  return (
    <main className="relative space-y-12 overflow-hidden pb-12">
      {/* Background glow */}
      <div className="pointer-events-none absolute -right-40 -top-40 h-96 w-96 rounded-full bg-violet-600/10 blur-3xl" />
      <div className="pointer-events-none absolute -left-40 top-96 h-96 w-96 rounded-full bg-blue-600/10 blur-3xl" />

      {/* Hero */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-800 bg-slate-950">
        <div className="absolute inset-0 bg-gradient-to-br from-violet-600/10 via-transparent to-cyan-500/10" />

        <div className="relative grid gap-10 p-8 sm:p-10 lg:grid-cols-[1.2fr_0.8fr] lg:p-14">
          <div className="flex flex-col justify-center">
            <div className="mb-7 flex w-fit items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.8)]" />
              <span className="text-xs font-semibold tracking-wider text-violet-300">
                AI INFERENCE INFRASTRUCTURE
              </span>
            </div>

            <h1 className="max-w-2xl text-4xl font-bold leading-tight tracking-tight text-white sm:text-5xl lg:text-6xl">
              One API.
              <br />
              Every Model.
              <br />
              <span className="bg-gradient-to-r from-violet-400 via-blue-400 to-cyan-400 bg-clip-text text-transparent">
                Smarter Inference.
              </span>
            </h1>

            <p className="mt-6 max-w-xl text-base leading-8 text-slate-400">
              A unified inference layer for modern AI applications.
              Intelligent routing, request scheduling, KV cache
              management, and model lifecycle orchestration — in one platform.
            </p>

            <div className="mt-9 flex flex-wrap gap-3">
              <Link
                href="/chat"
                className="group inline-flex items-center gap-2 rounded-xl bg-violet-600 px-6 py-3.5 font-semibold text-white shadow-lg shadow-violet-900/30 transition hover:-translate-y-0.5 hover:bg-violet-500"
              >
                <MessageSquare size={18} />
                Open Playground
                <ArrowUpRight
                  size={16}
                  className="transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5"
                />
              </Link>

              <Link
                href="/admin"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/70 px-6 py-3.5 font-semibold text-slate-200 transition hover:border-slate-500 hover:bg-slate-800"
              >
                <Settings2 size={18} />
                Control Center
              </Link>
            </div>

            <div className="mt-9 flex flex-wrap items-center gap-x-6 gap-y-3 text-xs text-slate-500">
              <span className="flex items-center gap-2">
                <Zap size={14} className="text-violet-400" />
                Low-latency serving
              </span>
              <span className="flex items-center gap-2">
                <Network size={14} className="text-cyan-400" />
                Intelligent routing
              </span>
              <span className="flex items-center gap-2">
                <Terminal size={14} className="text-emerald-400" />
                Developer-first API
              </span>
            </div>
          </div>

          {/* Architecture preview */}
          <div className="flex items-center">
            <div className="w-full rounded-2xl border border-slate-700/80 bg-slate-900/80 p-5 shadow-2xl shadow-violet-950/20 backdrop-blur-xl">
              <div className="mb-5 flex items-center justify-between">
                <div>
                  <p className="text-sm font-semibold text-white">
                    Inference Pipeline
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Request processing architecture
                  </p>
                </div>
                <span className="rounded-md border border-emerald-500/20 bg-emerald-500/10 px-2 py-1 text-[10px] font-medium text-emerald-400">
                  ARCHITECTURE
                </span>
              </div>

              <div className="space-y-3">
                <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-4">
                  <div className="flex items-center gap-3">
                    <div className="rounded-lg bg-violet-500/20 p-2">
                      <Terminal size={19} className="text-violet-300" />
                    </div>
                    <div>
                      <p className="text-sm font-semibold text-white">
                        API Gateway
                      </p>
                      <p className="text-xs text-slate-400">
                        Incoming AI requests
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex justify-center">
                  <div className="h-5 w-px bg-gradient-to-b from-violet-400 to-cyan-400" />
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-3">
                    <GitBranch size={18} className="mb-2 text-cyan-400" />
                    <p className="text-xs font-semibold text-white">
                      Model Router
                    </p>
                    <p className="mt-1 text-[10px] text-slate-400">
                      Smart selection
                    </p>
                  </div>
                  <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 p-3">
                    <Layers3 size={18} className="mb-2 text-blue-400" />
                    <p className="text-xs font-semibold text-white">
                      Scheduler
                    </p>
                    <p className="mt-1 text-[10px] text-slate-400">
                      Batch requests
                    </p>
                  </div>
                </div>

                <div className="flex justify-center">
                  <div className="h-5 w-px bg-gradient-to-b from-cyan-400 to-emerald-400" />
                </div>

                <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
                  <div className="flex items-center gap-3">
                    <div className="rounded-lg bg-emerald-500/20 p-2">
                      <Cpu size={19} className="text-emerald-300" />
                    </div>
                    <div>
                      <p className="text-sm font-semibold text-white">
                        Inference Engine
                      </p>
                      <p className="text-xs text-slate-400">
                        Model execution & generation
                      </p>
                    </div>
                  </div>
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-slate-800 pt-4 text-xs text-slate-500">
                  <span>Cache Manager</span>
                  <span>Metrics & Monitoring</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Metrics */}
      <section className="relative">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-[0.2em] text-violet-400">
              Platform Insights
            </p>
            <h2 className="text-2xl font-bold text-white">
              System Overview
            </h2>
            <p className="mt-2 text-sm text-slate-400">
              Key inference performance indicators
            </p>
          </div>

          <Link
            href="/admin"
            className="inline-flex items-center gap-1 text-sm font-medium text-violet-400 transition hover:text-violet-300"
          >
            View Dashboard <ArrowUpRight size={15} />
          </Link>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {metrics.map((metric) => {
            const Icon = metric.icon;

            return (
              <div
                key={metric.title}
                className="group rounded-2xl border border-slate-800 bg-slate-900/70 p-5 transition duration-300 hover:-translate-y-1 hover:border-slate-600 hover:bg-slate-900"
              >
                <div className="mb-6 flex items-center justify-between">
                  <p className="text-sm font-medium text-slate-400">
                    {metric.title}
                  </p>
                  <div className={`rounded-xl p-2.5 ${metric.glow}`}>
                    <Icon size={19} className={metric.accent} />
                  </div>
                </div>

                <div className="flex items-baseline gap-2">
                  <p className="text-3xl font-bold tracking-tight text-white">
                    {metric.value}
                  </p>
                  <span className="text-xs text-slate-500">
                    {metric.unit}
                  </span>
                </div>

                <p className="mt-3 text-xs text-slate-500">
                  {metric.description}
                </p>
              </div>
            );
          })}
        </div>
        <p className="mt-3 text-right text-xs text-slate-600">
          Illustrative demo values · Not live telemetry
        </p>
      </section>

      {/* Capabilities */}
      <section className="relative">
        <div className="mb-6">
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.2em] text-violet-400">
            Core Capabilities
          </p>
          <h2 className="text-2xl font-bold text-white">
            Built for efficient inference
          </h2>
          <p className="mt-2 text-sm text-slate-400">
            The building blocks behind scalable AI applications.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          {capabilities.map((item) => {
            const Icon = item.icon;

            return (
              <div
                key={item.title}
                className="flex gap-4 rounded-2xl border border-slate-800 bg-slate-900/50 p-5 transition hover:border-slate-600 hover:bg-slate-900"
              >
                <div className="h-fit rounded-xl border border-slate-800 bg-slate-800/70 p-3">
                  <Icon size={21} className={item.color} />
                </div>
                <div>
                  <h3 className="font-semibold text-white">
                    {item.title}
                  </h3>
                  <p className="mt-2 text-sm leading-6 text-slate-400">
                    {item.description}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Bottom CTA */}
      <section className="relative overflow-hidden rounded-2xl border border-violet-500/20 bg-gradient-to-r from-violet-950/60 via-slate-900 to-blue-950/50 p-8 sm:p-10">
        <div className="absolute -right-10 -top-20 h-56 w-56 rounded-full bg-violet-500/10 blur-3xl" />
        <div className="relative flex flex-col justify-between gap-6 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-2xl font-bold text-white">
              Ready to explore the platform?
            </h2>
            <p className="mt-2 text-sm text-slate-400">
              Test model inference or inspect system performance.
            </p>
          </div>
          <Link
            href="/chat"
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-white px-5 py-3 font-semibold text-slate-950 transition hover:bg-slate-200"
          >
            Launch Playground <ArrowUpRight size={17} />
          </Link>
        </div>
      </section>
    </main>
  );
}
