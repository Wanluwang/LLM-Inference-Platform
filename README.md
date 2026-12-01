![alt text](image-1.png)


llm-infra simulate \                    
  --url http://127.0.0.1:8000 \
  --model llama-3 \
  --concurrency 5 \
  --duration 60

![alt text](image-2.png)

![alt text](image-3.png)

# LLM Inference Platform

A unified LLM inference service designed to provide reliable, efficient, and observable model serving for AI applications.

The platform provides a centralized inference layer for applications such as AI customer service, AI agents, and AI coding assistants. Instead of having each application manage model execution independently, applications can send requests to a unified API that handles model routing, request scheduling, KV cache management, and inference monitoring.

The project focuses on the infrastructure and system-design challenges behind LLM serving, including asynchronous API design, model lifecycle management, request scheduling, caching, and observability.

> **Current implementation:** The platform uses a MockEngine to simulate model inference and validate the end-to-end serving architecture. It is designed with an engine abstraction so that a real inference backend, such as vLLM, can be integrated later.

---

## Key Features

### 1. Unified Inference API

Provides OpenAI-style REST API endpoints for interacting with language models.

- Chat completions
- Text completions
- Model listing and management
- Health checks
- Prometheus metrics endpoint
- Asynchronous request handling

### 2. Intelligent Model Routing

Routes incoming inference requests to available models based on configurable strategies.

Supported routing strategies include:

- **Round Robin:** Distributes requests across available models.
- **Latency Aware:** Considers model latency when selecting a model.
- **Cost Optimized:** Selects models based on configured cost considerations.
- **Adaptive:** Uses runtime information to make routing decisions.

### 3. Request Scheduling

Manages incoming inference requests through an asynchronous batch scheduler.

Features include:

- Concurrent request handling
- Request prioritization
- Time-based and size-based batching
- Adaptive scheduling behavior

### 4. KV Cache Management

Implements a KV cache management layer to simulate cache reuse and improve inference efficiency.

Features include:

- Token-based block management
- Prefix caching
- SHA-256-based prefix identification
- LRU eviction strategy
- Cache utilization statistics

### 5. Model Lifecycle Management

Manages model availability and loading states.

Supported model states include:

- `LOADING`
- `READY`
- `WARMING`
- `DRAINING`
- `ERROR`
- `UNLOADED`

The Cold Start Manager supports model warm-up and model lifecycle strategies to reduce the impact of cold starts.

### 6. Model Compression

Provides a compression pipeline abstraction for experimenting with different model quantization configurations.

Supported formats include:

- FP8
- INT8
- AWQ
- GPTQ

The current implementation focuses on simulating and managing compression workflows rather than performing production-grade quantization of model weights.

### 7. Monitoring and Observability

Integrates Prometheus metrics to monitor inference performance and system behavior.

Metrics include:

- Total inference requests
- Request success and failure counts
- Request latency
- Model-level request statistics
- KV cache statistics
- Routing statistics

The Admin Dashboard visualizes platform metrics using Recharts.

### 8. HTTP Traffic Simulation and Benchmarking

Provides two ways to generate test traffic:

- **Benchmark:** Sends a finite number of requests and measures performance.
- **Traffic Simulator:** Continuously sends HTTP requests to the inference API for a configurable duration.

The simulator uses HTTP requests rather than directly invoking internal Python components, allowing the complete API request path to be tested.

---

## Architecture

```text
                  AI Applications
          (AI Agents / Chatbots / Coding Tools)
                         |
                         v
                  Next.js Frontend
                  Home / Chat / Admin
                         |
                         v
                  FastAPI Gateway
                         |
              +----------+----------+
              |                     |
              v                     v
         Model Router          Request Validation
              |
              v
         Cold Start Manager
              |
              v
         Batch Scheduler
              |
              v
         Inference Engine
              |
          +---+---+
          |       |
          v       v
       MockEngine  Future Real Engine
          |
          v
       Inference Response

     Supporting Infrastructure
     -------------------------
     KV Cache Manager
     Model Registry
     Compression Pipeline
     Traffic Analyzer
     Prometheus Metrics
```

### Technology Stack

| Layer | Technologies |
|---|---|
| Backend API | Python, FastAPI, Pydantic |
| Async HTTP | asyncio, httpx |
| CLI | Click, Rich |
| Inference Abstraction | BaseEngine, MockEngine |
| Scheduling | Custom Batch Scheduler |
| Model Routing | Custom Model Router |
| Cache Management | Custom KV Cache Manager |
| Monitoring | Prometheus |
| Frontend | Next.js 15, React 18, TypeScript |
| Styling | Tailwind CSS |
| Visualization | Recharts |
| Testing | pytest |

---

## Getting Started

### Prerequisites

- Python 3.13+
- Node.js 20+
- npm
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd LLM-Inference-Platform
```

### 2. Set Up the Backend

Navigate to the backend directory:

```bash
cd backend
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -e .
```

If the project defines development dependencies separately, install those according to the project's `pyproject.toml`.

### 3. Start the Backend Server

```bash
llm-infra serve --host 127.0.0.1 --port 8000
```

The API server will be available at:

- API: `http://127.0.0.1:8000`
- Health: `http://127.0.0.1:8000/health`
- Metrics: `http://127.0.0.1:8000/metrics`

---

## Interacting with the Platform

There are three primary ways to interact with the platform: CLI, REST API, and the web frontend.

### 1. Command-Line Interface (CLI)

The `llm-infra` CLI provides commands for managing and testing the inference platform.

View available commands:

```bash
llm-infra --help
```

#### Start the Server

```bash
llm-infra serve --host 127.0.0.1 --port 8000
```

#### Check Server Health

```bash
llm-infra health
```

#### Benchmark Inference Performance

```bash
llm-infra benchmark --help
```

The benchmark command measures inference performance using a finite number of requests and reports latency and throughput statistics.

#### Run Continuous HTTP Traffic Simulation

```bash
llm-infra simulate \
  --url http://127.0.0.1:8000 \
  --model llama-3 \
  --concurrency 5 \
  --duration 60
```

Options:

| Option | Description | Default |
|---|---|---|
| `--url` | Inference server URL | `http://127.0.0.1:8000` |
| `--model` | Model ID | `llama-3` |
| `--concurrency` | Number of concurrent clients | `5` |
| `--duration` | Simulation duration in seconds | `60` |

The simulator continuously sends chat completion requests over HTTP and reports request statistics when the simulation finishes.

#### Model Compression

```bash
llm-infra compress --help
```

Use this command to inspect the available compression options.

#### Model Registry

List registered models:

```bash
llm-infra registry list
```

Register a model:

```bash
llm-infra registry register --help
```

Use the help output to see the supported registration arguments.

---

### 2. REST API

The platform exposes OpenAI-style inference endpoints through FastAPI.

#### Health Check

```bash
curl http://127.0.0.1:8000/health
```

#### List Available Models

```bash
curl http://127.0.0.1:8000/v1/models
```

#### Chat Completion

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "messages": [
      {
        "role": "user",
        "content": "Explain how an LLM inference platform works."
      }
    ],
    "max_tokens": 128,
    "temperature": 0.7,
    "stream": false
  }'
```

#### Text Completion

```bash
curl -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3",
    "prompt": "Explain continuous batching.",
    "max_tokens": 128,
    "temperature": 0.7,
    "stream": false
  }'
```

#### Prometheus Metrics

```bash
curl http://127.0.0.1:8000/metrics
```

The metrics endpoint exposes Prometheus-compatible data, including request counts and latency histograms.

---

### 3. Web Frontend

The Next.js frontend provides a graphical interface for interacting with and monitoring the inference platform.

Start the frontend in a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

`http://localhost:3000`

#### Home Page

The Home page introduces the platform and its main capabilities.

#### Chat Interface

The Chat page provides an interactive interface for sending messages to the inference API and viewing model responses.

#### Admin Dashboard

The Admin page provides operational visibility into the inference platform.

Dashboard capabilities include:

- Model status and availability
- GPU utilization display, where metrics are available
- KV cache statistics
- Model routing statistics
- Request latency visualization
- Request throughput / QPS visualization
- Periodic metrics refresh

The dashboard consumes backend API and Prometheus metrics rather than directly accessing internal backend objects.

---

## Example Workflow

A typical workflow for testing the platform:

1. Start the FastAPI backend using `llm-infra serve`.
2. Check server availability using `llm-infra health`.
3. Open the frontend at `http://localhost:3000`.
4. Send a chat request through the Chat page or REST API.
5. Start the Admin Dashboard to observe request and system metrics.
6. Run the traffic simulator to generate concurrent API traffic.
7. Observe how request volume, latency, model routing, and cache statistics change.
8. Run the benchmark command to evaluate performance under a finite workload.

---

## Project Structure

```text
LLM-Inference-Platform/
├── backend/
│   ├── src/
│   │   ├── api/
│   │   ├── core/
│   │   ├── engines/
│   │   ├── scheduler/
│   │   ├── routing/
│   │   ├── cache/
│   │   ├── monitoring/
│   │   ├── simulator/
│   │   └── cli/
│   ├── tests/
│   └── pyproject.toml
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx
│   │   ├── chat/
│   │   └── admin/
│   ├── components/
│   ├── lib/
│   └── package.json
│
└── README.md
```

*Note: Adjust directory names to match the final repository structure.*

---

## Engineering Concepts Demonstrated

This project explores several important concepts in modern ML infrastructure and LLM serving:

- Asynchronous API development with FastAPI
- Concurrent request processing with asyncio
- Model routing and load-aware scheduling
- Continuous batching concepts
- KV cache and prefix caching
- Model lifecycle and cold-start management
- Quantization and compression abstractions
- Prometheus-based monitoring
- CLI design with Click and Rich
- Full-stack integration between Next.js and FastAPI
- HTTP-based load testing and performance benchmarking

---

## Roadmap

Potential next steps:

- [ ] Integrate a real inference engine such as vLLM.
- [ ] Implement real GPU resource monitoring.
- [ ] Connect model registry entries to actual model artifacts.
- [ ] Integrate real model quantization workflows.
- [ ] Add distributed inference and multi-GPU support.
- [ ] Add authentication, rate limiting, and API key management.
- [ ] Add Docker-based deployment and CI/CD.
- [ ] Add production-grade load testing and performance comparisons.

---

## Project Status

This project is an evolving engineering portfolio project focused on understanding and building the infrastructure behind LLM inference systems.

The current version implements a modular inference-serving architecture with a simulated inference engine. Its primary goal is to validate the complete request lifecycle and infrastructure components before integrating real model execution.

**The emphasis is on inference platform architecture, orchestration, scheduling, caching, observability, and API design—not on training a language model from scratch.**