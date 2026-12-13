"use client";

import { useState } from "react";
import { X } from "lucide-react";
import { CitationCard } from "@/components/CitationCard";
import { ChatInterface } from "@/components/ChatInterface";
import { DocumentList } from "@/components/DocumentList";
import { DocumentUpload } from "@/components/DocumentUpload";
import { Navbar } from "@/components/Navbar";
import { useDocuments } from "@/hooks/useDocuments";
import type { Citation, Chunk } from "@/lib/api";

export default function HomePage() {
  const {
    documents,
    loading,
    error,
    uploadProgress,
    datasetBanner,
    uploadFiles,
    submitUrl,
    removeDocument,
  } = useDocuments();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [activeMessageId, setActiveMessageId] = useState<string | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [mobileCitationsOpen, setMobileCitationsOpen] = useState(false);

  function toggleDoc(docId: string) {
    setSelectedIds((current) =>
      current.includes(docId) ? current.filter((id) => id !== docId) : [...current, docId],
    );
  }

  function showCitations(nextCitations: Citation[], nextChunks: Chunk[], messageId?: string) {
    setCitations(nextCitations);
    setChunks(nextChunks);
    setActiveMessageId(messageId ?? null);
  }

  const sidebarContent = (
    <>
      <div className="px-4 pb-2 pt-3">
        <h2 className="text-sm font-medium text-ink">Documents</h2>
      </div>
      <div className="scroller flex-1 space-y-4 overflow-y-auto px-4 pb-4">
        <DocumentUpload
          uploadProgress={uploadProgress}
          datasetBanner={datasetBanner}
          onFiles={uploadFiles}
          onUrl={submitUrl}
        />
        {loading && <p className="text-xs text-muted">Loading documents...</p>}
        {error && <p className="rounded-md border border-[#f5c2b8] bg-[#ffedea] p-2 text-xs text-[#831c1e]">{error}</p>}
        <DocumentList
          documents={documents}
          selectedIds={selectedIds}
          onToggle={toggleDoc}
          onSelectAll={() => setSelectedIds(documents.map((doc) => doc.id))}
          onClearSelection={() => setSelectedIds([])}
          onDelete={removeDocument}
        />
      </div>
    </>
  );

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-ground text-ink">
      <Navbar
        mobileMenuOpen={mobileMenuOpen}
        onToggleMobileMenu={() => setMobileMenuOpen((open) => !open)}
      />

      <div className="flex min-h-0 flex-1">
        {/* Left L-frame document rail (desktop) */}
        <aside className="hidden w-[256px] shrink-0 flex-col bg-ground md:flex">
          {sidebarContent}
        </aside>

        {/* Mobile documents drawer */}
        {mobileMenuOpen && (
          <div className="fixed inset-x-0 bottom-0 top-12 z-30 flex flex-col border-t border-line bg-ground md:hidden">
            {sidebarContent}
          </div>
        )}

        {/* Inset white sheet */}
        <main className="flex min-h-0 flex-1 overflow-hidden border-t border-line bg-surface md:mb-2 md:mr-2 md:rounded-2xl md:border">
          <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_316px]">
            <ChatInterface
              selectedDocIds={selectedIds}
              totalDocuments={documents.length}
              activeMessageId={activeMessageId}
              onCitations={showCitations}
              onOpenMobileCitations={() => setMobileCitationsOpen(true)}
            />

            {/* Right citations rail inside sheet */}
            <aside className="hidden min-h-0 flex-col border-l border-rule bg-surface lg:flex">
              <div className="flex items-center justify-between border-b border-rule px-4 py-4">
                <h2 className="text-sm font-medium text-ink">Citations</h2>
                {citations.length > 0 && (
                  <span className="num rounded bg-[#dcfae5] px-2 py-0.5 text-xs font-medium text-[#04250e]">
                    {citations.filter((c) => c.verified).length}/{citations.length} verified
                  </span>
                )}
              </div>
              <div className="scroller flex-1 space-y-3 overflow-y-auto p-4">
                {citations.map((citation, index) => (
                  <CitationCard
                    key={`${citation.source}-${citation.page}-${citation.chunk_index}-${index}`}
                    citation={citation}
                    chunk={chunks[index]}
                  />
                ))}
                {citations.length === 0 && (
                  <div className="rounded-lg border border-dashed border-line p-3 text-xs leading-5 text-muted">
                    Verified source excerpts appear here when an answer includes citations.
                  </div>
                )}
              </div>
            </aside>
          </div>
        </main>
      </div>

      {/* Mobile citations sheet */}
      {mobileCitationsOpen && (
        <div className="fixed inset-0 z-40 flex flex-col bg-surface lg:hidden">
          <div className="flex items-center justify-between border-b border-line px-4 py-3">
            <h2 className="text-sm font-medium text-ink">Citations ({citations.length})</h2>
            <button
              type="button"
              onClick={() => setMobileCitationsOpen(false)}
              aria-label="Close citations"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-control bg-surface text-ink"
            >
              <X className="h-4 w-4" aria-hidden />
            </button>
          </div>
          <div className="scroller flex-1 space-y-3 overflow-y-auto p-4">
            {citations.map((citation, index) => (
              <CitationCard
                key={`${citation.source}-${citation.page}-${citation.chunk_index}-${index}`}
                citation={citation}
                chunk={chunks[index]}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
