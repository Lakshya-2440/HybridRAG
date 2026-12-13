import { AlertTriangle, CheckCircle2, FileText } from "lucide-react";
import type { Citation, Chunk } from "@/lib/api";

interface CitationCardProps {
  citation: Citation;
  chunk?: Chunk;
}

export function CitationCard({ citation, chunk }: CitationCardProps) {
  const score = chunk?.rerank_score ?? chunk?.score ?? null;

  return (
    <article
      className={`rounded-lg border bg-surface p-3 ${
        citation.verified ? "border-line" : "border-[#f5c2b8]"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-4 w-4 shrink-0 text-muted" aria-hidden />
          <p className="truncate text-xs font-medium text-ink">
            {citation.source} · Page {citation.page}, Chunk {citation.chunk_index}
          </p>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-between gap-2 text-xs">
        {citation.verified ? (
          <span className="inline-flex items-center gap-1 rounded bg-[#dcfae5] px-2 py-0.5 font-medium text-[#04250e]">
            <CheckCircle2 className="h-3 w-3" aria-hidden />
            Verified
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 rounded bg-[#ffedea] px-2 py-0.5 font-medium text-[#831c1e]">
            <AlertTriangle className="h-3 w-3" aria-hidden />
            Unverified
          </span>
        )}
        {score !== null && (
          <span className="num text-xs text-muted">Score {score.toFixed(2)}</span>
        )}
      </div>

      <p className="mt-2.5 line-clamp-5 text-xs leading-5 text-muted">
        &ldquo;{citation.excerpt || chunk?.text?.slice(0, 200) || "No excerpt available."}&rdquo;
      </p>
    </article>
  );
}
