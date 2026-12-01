
"use client";

import { useEffect, useState } from "react";
import {
  streamChatCompletion,
  getModels,
  type ChatMessage,
  type ModelInfo,
} from "@/lib/api";

type DisplayMessage = ChatMessage & {
  id: string;
};

export default function ChatPage() {
  // Chat messages
  const [messages, setMessages] = useState<DisplayMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content: "Hello! I am your LLM assistant. How can I help you?",
    },
  ]);

  // Input state
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Model state
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState("llama-3");
  const [isLoadingModels, setIsLoadingModels] = useState(true);

  // Generation settings
  const [temperature, setTemperature] = useState(0.7);

  // Fetch available models when page loads
  useEffect(() => {
    async function loadModels() {
      try {
        const availableModels = await getModels();

        const readyModels = availableModels.filter(
          (model) => model.status.toLowerCase() === "ready"
        );

        setModels(readyModels);

        if (readyModels.length > 0) {
          setSelectedModel(readyModels[0].id);
        }
      } catch (err) {
        console.error("Failed to load models:", err);
        setError("Failed to load available models.");
      } finally {
        setIsLoadingModels(false);
      }
    }

    void loadModels();
  }, []);

  // Send message and receive SSE stream
  const handleSend = async () => {
    const content = input.trim();

    if (!content || isLoading) return;

    if (!selectedModel || selectedModel === "auto") {
      setError("Please select a model.");
      return;
    }

    const userMessage: DisplayMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content,
    };

    const assistantMessage: DisplayMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      content: "",
    };

    const updatedMessages = [...messages, userMessage];

    setMessages([...updatedMessages, assistantMessage]);
    setInput("");
    setIsLoading(true);
    setError(null);

    try {
      await streamChatCompletion({
        model: selectedModel,
        messages: updatedMessages.map(({ role, content }) => ({
          role,
          content,
        })),
        temperature,

        onToken: (token) => {
          setMessages((currentMessages) =>
            currentMessages.map((message) =>
              message.id === assistantMessage.id
                ? {
                    ...message,
                    content: message.content + token,
                  }
                : message
            )
          );
        },
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";

      setError(message);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold">Chat Demo</h1>
        <p className="mt-2 text-slate-400">
          Test the LLM inference service with streaming responses.
        </p>
      </div>

      {/* Model and Generation Settings */}
      <div className="grid gap-6 rounded-xl border border-slate-800 bg-slate-900 p-6 md:grid-cols-2">

        {/* Model Dropdown */}
        <div className="space-y-2">
          <label className="text-sm font-medium text-slate-300">
            Model
          </label>

          <select
            value={selectedModel}
            onChange={(event) => setSelectedModel(event.target.value)}
            disabled={isLoadingModels || isLoading || models.length === 0}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-white outline-none focus:border-blue-500 disabled:opacity-50"
          >
            {isLoadingModels ? (
              <option value="">Loading models...</option>
            ) : models.length === 0 ? (
              <option value="">No ready models available</option>
            ) : (
              models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.id}
                </option>
              ))
            )}
          </select>

          <p className="text-xs text-slate-500">
            {models.length} ready model(s) available
          </p>
        </div>

        {/* Temperature Slider */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <label className="text-sm font-medium text-slate-300">
              Temperature
            </label>

            <span className="font-mono text-sm text-blue-400">
              {temperature.toFixed(1)}
            </span>
          </div>

          <input
            type="range"
            min="0"
            max="2"
            step="0.1"
            value={temperature}
            onChange={(event) =>
              setTemperature(Number(event.target.value))
            }
            disabled={isLoading}
            className="w-full cursor-pointer accent-blue-500"
          />

          <div className="flex justify-between text-xs text-slate-500">
            <span>0.0 More focused</span>
            <span>2.0 More creative</span>
          </div>
        </div>
      </div>

      {/* Message List */}
      <div className="min-h-[400px] space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-6">
        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex ${
              message.role === "user"
                ? "justify-end"
                : "justify-start"
            }`}
          >
            <div
              className={`max-w-[75%] whitespace-pre-wrap rounded-lg px-4 py-3 ${
                message.role === "user"
                  ? "bg-blue-600 text-white"
                  : "bg-slate-800 text-slate-100"
              }`}
            >
              {message.content ||
                (isLoading && message.role === "assistant"
                  ? "Thinking..."
                  : "")}
            </div>
          </div>
        ))}

        {error && (
          <p className="text-sm text-red-400">
            Error: {error}
          </p>
        )}
      </div>

      {/* Input and Send */}
      <div className="flex gap-3">
        <input
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              void handleSend();
            }
          }}
          disabled={isLoading}
          placeholder="Type your message..."
          className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-white outline-none focus:border-blue-500 disabled:opacity-50"
        />

        <button
          onClick={() => void handleSend()}
          disabled={
            isLoading ||
            !input.trim() ||
            models.length === 0 ||
            isLoadingModels
          }
          className="rounded-lg bg-blue-600 px-6 py-3 font-medium hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? "Sending..." : "Send"}
        </button>
      </div>
    </div>
  );
}
