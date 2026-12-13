"use client";

import { ChangeEvent, DragEvent, FormEvent, useState } from "react";
import { LinkIcon, UploadCloud } from "lucide-react";
import { LoadingDots } from "./LoadingDots";

interface DocumentUploadProps {
  uploadProgress: Record<string, number>;
  datasetBanner: boolean;
  onFiles: (files: File[]) => Promise<void>;
  onUrl: (url: string) => Promise<void>;
}

export function DocumentUpload({ uploadProgress, datasetBanner, onFiles, onUrl }: DocumentUploadProps) {
  const [dragging, setDragging] = useState(false);
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);

  async function handleFiles(files: FileList | File[]) {
    const accepted = Array.from(files).filter((file) => /\.(pdf|txt|md|html?)$/i.test(file.name));
    if (!accepted.length) return;
    setBusy(true);
    await onFiles(accepted);
    setBusy(false);
  }

  function onInput(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) {
      void handleFiles(event.target.files);
    }
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    void handleFiles(event.dataTransfer.files);
  }

  async function submitUrl(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!url.trim()) return;
    setBusy(true);
    await onUrl(url.trim());
    setUrl("");
    setBusy(false);
  }

  const progressValues = Object.entries(uploadProgress).slice(-3);

  return (
    <div className="space-y-3">
      <label
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex h-24 cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-3 text-center transition-colors ${
          dragging ? "border-accent bg-raised" : "border-control bg-surface hover:bg-raised/60"
        }`}
      >
        <UploadCloud className="h-5 w-5 text-muted" aria-hidden />
        <span className="mt-1.5 text-[13px] font-medium text-ink">Upload PDF, TXT, MD, or HTML</span>
        <span className="mt-0.5 text-xs text-muted">{busy ? <LoadingDots /> : "Drop files or browse"}</span>
        <input type="file" className="hidden" accept=".pdf,.txt,.md,.html,.htm" multiple onChange={onInput} />
      </label>

      <form onSubmit={submitUrl} className="flex gap-1.5">
        <div className="relative flex-1">
          <label htmlFor="url-ingest" className="sr-only">
            Document URL
          </label>
          <LinkIcon className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-muted" aria-hidden />
          <input
            id="url-ingest"
            type="url"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            placeholder="https://fastapi.tiangolo.com/tutorial/"
            className="h-8 w-full rounded-md border border-control bg-surface pl-8 pr-2 text-xs text-ink placeholder:text-muted outline-none focus:border-accent"
          />
        </div>
        <button
          type="submit"
          disabled={busy || !url.trim()}
          className="h-8 shrink-0 rounded-md border border-control bg-surface px-2.5 text-xs font-medium text-ink hover:bg-raised disabled:cursor-not-allowed disabled:opacity-50"
        >
          Ingest URL
        </button>
      </form>

      {progressValues.map(([docId, value]) => (
        <div key={docId} className="h-1.5 overflow-hidden rounded-full bg-active" aria-label="Upload progress">
          <div className="h-full bg-accent transition-[width] duration-150" style={{ width: `${value}%` }} />
        </div>
      ))}

      {datasetBanner && (
        <div className="rounded-md border border-[#fde68a] bg-[#fffbeb] px-2.5 py-2 text-xs text-[#92400e]">
          Document indexed. Ready for grounded search.
        </div>
      )}
    </div>
  );
}
