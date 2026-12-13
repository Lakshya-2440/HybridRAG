"use client";

import { CheckCircle2, Clock, FileText, Trash2, XCircle } from "lucide-react";
import type { DocumentRecord } from "@/lib/api";

interface DocumentListProps {
  documents: DocumentRecord[];
  selectedIds: string[];
  onToggle: (docId: string) => void;
  onSelectAll?: () => void;
  onClearSelection?: () => void;
  onDelete: (docId: string) => void;
}

function StatusBadge({ status }: { status: string }) {
  if (status === "ready") {
    return <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-fern" aria-label="ready" />;
  }
  if (status === "failed") {
    return <XCircle className="h-3.5 w-3.5 shrink-0 text-clay" aria-label="failed" />;
  }
  return <Clock className="h-3.5 w-3.5 shrink-0 text-honey" aria-label="processing" />;
}

export function DocumentList({
  documents,
  selectedIds,
  onToggle,
  onSelectAll,
  onClearSelection,
  onDelete,
}: DocumentListProps) {
  return (
    <div className="space-y-2">
      {documents.length > 0 && (onSelectAll || onClearSelection) && (
        <div className="flex items-center justify-between text-[13px] text-muted">
          <span className="num">{documents.length} indexed</span>
          <div className="flex gap-2">
            {onSelectAll && selectedIds.length < documents.length && (
              <button type="button" onClick={onSelectAll} className="font-medium text-accent hover:underline">
                Select all
              </button>
            )}
            {onClearSelection && selectedIds.length > 0 && (
              <button type="button" onClick={onClearSelection} className="font-medium text-ink hover:underline">
                Clear ({selectedIds.length})
              </button>
            )}
          </div>
        </div>
      )}

      {documents.map((doc) => {
        const selected = selectedIds.includes(doc.id);
        return (
          <div
            key={doc.id}
            className={`group flex items-start justify-between gap-2 rounded-lg border px-2.5 py-2 text-sm transition-colors ${
              selected ? "border-accent bg-surface" : "border-line bg-surface hover:border-control"
            }`}
          >
            <label className="flex min-w-0 flex-1 cursor-pointer items-start gap-2">
              <input
                type="checkbox"
                className="mt-1 h-4 w-4 shrink-0 rounded border-control accent-accent"
                checked={selected}
                onChange={() => onToggle(doc.id)}
              />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5">
                  <FileText className="h-3.5 w-3.5 shrink-0 text-muted" aria-hidden />
                  <span className="truncate text-[13px] font-medium text-ink">{doc.filename}</span>
                  <StatusBadge status={doc.status} />
                </span>
                <span className="num mt-0.5 block text-xs text-muted">
                  {doc.file_type.toUpperCase()} - {doc.chunk_count} chunks
                </span>
                {doc.error_message && <span className="mt-1 block text-xs text-clay">{doc.error_message}</span>}
              </span>
            </label>
            <button
              type="button"
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:bg-raised hover:text-clay focus-visible:outline-2 focus-visible:outline-accent"
              onClick={() => onDelete(doc.id)}
              title={`Delete ${doc.filename}`}
              aria-label={`Delete ${doc.filename}`}
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden />
            </button>
          </div>
        );
      })}

      {documents.length === 0 && (
        <div className="rounded-lg border border-dashed border-line p-3 text-xs text-muted">
          No documents uploaded yet.
        </div>
      )}
    </div>
  );
}
