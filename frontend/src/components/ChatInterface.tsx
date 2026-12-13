"use client";

import { FormEvent, KeyboardEvent, ReactNode, useState } from "react";
import { AlertTriangle, BookOpen, ChevronDown, ChevronUp, RefreshCw, Send, Zap } from "lucide-react";
import type { Citation, Chunk } from "@/lib/api";
import { useChat } from "@/hooks/useChat";
import { LoadingDots } from "./LoadingDots";

interface ChatInterfaceProps {
  selectedDocIds: string[];
  totalDocuments: number;
  activeMessageId?: string | null;
  onCitations: (citations: Citation[], chunks: Chunk[], messageId?: string) => void;
  onOpenMobileCitations?: () => void;
}

const STARTER_PROMPTS = [
  "Summarize the main policies and technical specifications",
  "What SLAs, limits, or numerical thresholds are defined?",
  "What security, retention, or compliance rules apply?",
];

const CITATION_REGEX = /(\[Source:\s*[^,\]]+,\s*Page:\s*\d+,\s*Chunk:\s*\d+\])/g;

function renderInlineText(text: string): ReactNode[] {
  const parts = text.split(CITATION_REGEX);
  return parts.map((part, idx) => {
    const match = part.match(/^\[Source:\s*(.+?),\s*Page:\s*(\d+),\s*Chunk:\s*(\d+)\]$/);
    if (match) {
      return (
        <span
          key={idx}
          className="num mx-0.5 inline-flex items-center rounded bg-raised px-1.5 py-0.5 text-xs font-medium text-ink"
        >
          {match[1].trim()} · p.{match[2]}
        </span>
      );
    }
    const boldParts = part.split(/(\*\*[^*]+\*\*)/g);
    return (
      <span key={idx}>
        {boldParts.map((seg, bIdx) =>
          seg.startsWith("**") && seg.endsWith("**") ? (
            <strong key={bIdx} className="font-semibold text-ink">
              {seg.slice(2, -2)}
            </strong>
          ) : (
            seg
          ),
        )}
      </span>
    );
  });
}

function FormattedAnswer({ content }: { content: string }) {
  const lines = content.split("\n");
  return (
    <div className="space-y-1.5">
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) return <div key={idx} className="h-1" />;
        if (line.startsWith("### ")) {
          return (
            <h3 key={idx} className="pt-1 text-base font-semibold text-ink">
              {line.slice(4)}
            </h3>
          );
        }
        if (line.startsWith("- ")) {
          return (
            <div key={idx} className="flex gap-2.5 pl-1">
              <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden />
              <p className="flex-1 leading-6">{renderInlineText(line.slice(2))}</p>
            </div>
          );
        }
        return (
          <p key={idx} className="leading-6">
            {renderInlineText(line)}
          </p>
        );
      })}
    </div>
  );
}

export function ChatInterface({
  selectedDocIds,
  totalDocuments,
  activeMessageId,
  onCitations,
  onOpenMobileCitations,
}: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const { messages, loading, error, sendMessage } = useChat();
  const [expandedRewrites, setExpandedRewrites] = useState<Set<string>>(new Set());

  async function submitText(text: string) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setInput("");
    const message = await sendMessage(trimmed, selectedDocIds.length ? selectedDocIds : null);
    if (message) {
      onCitations(message.citations || [], message.chunks_used || [], message.id);
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitText(input);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      // IME-safe submission: ignore Enter used to confirm composition candidates (incl. Safari keyCode 229)
      if (event.nativeEvent.isComposing || event.keyCode === 229) {
        return;
      }
      void submitText(input);
    }
  }

  function toggleRewrites(messageId: string) {
    setExpandedRewrites((prev) => {
      const next = new Set(prev);
      if (next.has(messageId)) next.delete(messageId);
      else next.add(messageId);
      return next;
    });
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-surface">
      <div className="flex items-center justify-between border-b border-rule px-6 py-4">
        <div>
          <h1 className="text-[22px] font-semibold leading-7 tracking-[-0.02em] text-ink">Ask your documents</h1>
          <p className="mt-0.5 text-sm text-muted">
            {selectedDocIds.length
              ? `Scoped to ${selectedDocIds.length} of ${totalDocuments} indexed documents`
              : `Searching across ${totalDocuments} indexed document${totalDocuments === 1 ? "" : "s"}`}
          </p>
        </div>
        <span className="hidden rounded bg-raised px-2.5 py-1 text-xs font-medium text-muted sm:inline-flex">
          Dense + BM25 + RRF
        </span>
      </div>

      <div className="scroller flex-1 space-y-4 overflow-y-auto px-6 py-5">
        {messages.length === 0 && (
          <div className="mx-auto mt-4 max-w-xl rounded-lg border border-line bg-ground p-5">
            <h2 className="text-base font-medium text-ink">Grounded retrieval workspace</h2>
            <p className="mt-1 text-sm leading-6 text-muted">
              Select documents in the left panel or query the full corpus. Answers cite verified chunks and run
              up to 3 self-reflection rewrites before refusing unsupported questions.
            </p>
            <div className="mt-4 flex flex-col gap-2 sm:flex-row sm:flex-wrap">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => void submitText(prompt)}
                  className="rounded-md border border-control bg-surface px-3 py-2 text-left text-[13px] font-medium text-ink transition-colors hover:bg-raised"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message) => {
          const isActiveSource = activeMessageId === message.id;
          return (
            <div key={message.id} className={`flex ${message.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[85%] rounded-lg border px-4 py-3 text-sm leading-6 ${
                  message.role === "user"
                    ? "border-ink bg-ink text-surface"
                    : "border-line bg-surface text-ink"
                }`}
              >
                {message.role === "assistant" && (message.retry_count ?? 0) > 0 && message.has_sufficient_context !== false && (
                  <div className="mb-3 flex items-center gap-2 rounded-md border border-line bg-raised px-3 py-2 text-xs text-ink">
                    <RefreshCw className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden />
                    <span>
                      Self-corrected after {message.retry_count} {message.retry_count === 1 ? "retry" : "retries"}
                    </span>
                  </div>
                )}

                {message.has_sufficient_context === false && (
                  <div className="mb-3 flex items-center gap-2 rounded-md border border-[#fde68a] bg-[#fffbeb] px-3 py-2 text-xs text-[#92400e]">
                    <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden />
                    <span>
                      {(message.retry_count ?? 0) >= 3
                        ? "Insufficient evidence after 3 reflection retries. Refused to prevent hallucination."
                        : "Documents don't contain enough information to answer this."}
                    </span>
                  </div>
                )}

                {message.role === "assistant" ? (
                  <FormattedAnswer content={message.content} />
                ) : (
                  <p className="whitespace-pre-wrap">{message.content}</p>
                )}

                {message.role === "assistant" && (
                  <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-rule pt-2.5">
                    <button
                      type="button"
                      onClick={() => {
                        onCitations(message.citations || [], message.chunks_used || [], message.id);
                        onOpenMobileCitations?.();
                      }}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                        isActiveSource
                          ? "border-accent bg-raised text-ink"
                          : "border-control bg-surface text-muted hover:text-ink"
                      }`}
                    >
                      <BookOpen className="h-3.5 w-3.5" aria-hidden />
                      <span className="num">Sources ({message.citations?.length || 0})</span>
                    </button>
                    {typeof message.latency_ms === "number" && (
                      <span className="num inline-flex items-center gap-1 rounded bg-[#dcfae5] px-2 py-0.5 text-xs font-medium text-[#04250e]">
                        <Zap className="h-3 w-3" aria-hidden />
                        {message.latency_ms < 1000
                          ? `${message.latency_ms}ms`
                          : `${(message.latency_ms / 1000).toFixed(1)}s`}
                      </span>
                    )}
                    {message.cache_hit && (
                      <span className="inline-flex items-center rounded bg-active px-2 py-0.5 text-xs font-medium text-ink">
                        Cached
                      </span>
                    )}
                    {(message.retry_count ?? 0) > 0 && (
                      <span className="num inline-flex items-center gap-1 rounded bg-raised px-2 py-0.5 text-xs text-muted">
                        <RefreshCw className="h-3 w-3" aria-hidden />
                        {message.retry_count} {message.retry_count === 1 ? "retry" : "retries"}
                      </span>
                    )}
                  </div>
                )}

                {message.rewrite_history && message.rewrite_history.length > 0 && (
                  <div className="mt-2">
                    <button
                      type="button"
                      onClick={() => toggleRewrites(message.id)}
                      className="inline-flex items-center gap-1 text-xs font-medium text-muted hover:text-ink"
                    >
                      {expandedRewrites.has(message.id) ? (
                        <ChevronUp className="h-3.5 w-3.5" aria-hidden />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" aria-hidden />
                      )}
                      Query rewrites ({message.rewrite_history.length})
                    </button>
                    {expandedRewrites.has(message.id) && (
                      <div className="mt-1.5 space-y-1 rounded-md border border-line bg-ground p-2.5">
                        {message.rewrite_history.map((rewrite, idx) => (
                          <div key={idx} className="text-xs text-muted">
                            <span className="num font-medium text-ink">#{idx + 1}</span>{" "}
                            <span>&ldquo;{rewrite}&rdquo;</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {loading && (
          <div className="inline-flex items-center gap-2 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-muted">
            Searching documents <LoadingDots />
          </div>
        )}

        {error && <div className="rounded-lg border border-[#f5c2b8] bg-[#ffedea] px-3 py-2 text-sm text-[#831c1e]">{error}</div>}
      </div>

      <form onSubmit={onSubmit} className="border-t border-rule bg-surface px-6 py-4">
        <div className="flex gap-2">
          <label htmlFor="chat-input" className="sr-only">
            Ask a question about your documents
          </label>
          <textarea
            id="chat-input"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask a question..."
            rows={1}
            className="min-h-10 flex-1 resize-none rounded-md border border-control bg-surface px-3 py-2 text-sm text-ink placeholder:text-muted outline-none focus:border-accent"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md bg-ink text-surface transition-colors hover:bg-black disabled:cursor-not-allowed disabled:opacity-40"
            title="Send question"
            aria-label="Send question"
          >
            <Send className="h-4 w-4" aria-hidden />
          </button>
        </div>
      </form>
    </section>
  );
}
