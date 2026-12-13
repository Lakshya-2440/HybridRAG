"use client";

import { Fragment, useEffect, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, RefreshCcw, RotateCw, XCircle } from "lucide-react";
import {
  getEvalDatasetStatus,
  getEvalResults,
  regenerateDataset,
  runEvaluation,
  type EvalDatasetStatus,
  type EvalRun,
} from "@/lib/api";
import { LoadingDots } from "./LoadingDots";
import { Navbar } from "./Navbar";

function parseRawDetails(raw: string): { mode?: string; error?: string; details?: Array<Record<string, unknown>> } {
  try {
    return JSON.parse(raw);
  } catch {
    return {};
  }
}

function EvalTrendChart({ runs }: { runs: EvalRun[] }) {
  const ordered = [...runs].slice(0, 12).reverse();
  if (ordered.length < 2) return null;

  const width = 760;
  const height = 180;
  const padLeft = 40;
  const padRight = 16;
  const padTop = 14;
  const padBottom = 26;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const toX = (i: number) => padLeft + (i / (ordered.length - 1)) * plotW;
  const toY = (val: number) => padTop + (1 - Math.max(0, Math.min(1, val))) * plotH;

  const faithPts = ordered.map((r, i) => `${toX(i).toFixed(1)},${toY(r.faithfulness_score).toFixed(1)}`).join(" ");
  const relPts = ordered.map((r, i) => `${toX(i).toFixed(1)},${toY(r.answer_relevancy_score).toFixed(1)}`).join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <section className="mt-6 rounded-lg border border-line bg-surface p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-medium text-ink">Score trend across recent runs</h2>
        <div className="flex flex-wrap items-center gap-3 text-[13px] text-muted">
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-1.5 w-1.5 rounded-full bg-accent" aria-hidden />
            Faithfulness
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-1.5 w-1.5 rounded-full bg-[#2f70bb]" aria-hidden />
            Answer relevancy
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="inline-block w-3 border-t border-dashed border-muted" aria-hidden />
            0.80 gate
          </span>
        </div>
      </div>

      <div className="mt-3 w-full">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-44 w-full" role="img" aria-label="Evaluation faithfulness and relevancy score trend">
          {ticks.map((t) => {
            const y = toY(t);
            return (
              <g key={t}>
                <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#f0f1f2" strokeWidth="1" />
                <text x={padLeft - 8} y={y + 4} textAnchor="end" fontSize="11" fill="#5d5f60" className="num">
                  {t.toFixed(2)}
                </text>
              </g>
            );
          })}
          <line
            x1={padLeft}
            y1={toY(0.8)}
            x2={width - padRight}
            y2={toY(0.8)}
            stroke="#cdced1"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <polyline fill="none" stroke="#2f70bb" strokeWidth="2" points={relPts} />
          <polyline fill="none" stroke="#1b6c80" strokeWidth="2" points={faithPts} />
          {ordered.map((r, i) => (
            <text
              key={r.id}
              x={toX(i)}
              y={height - 6}
              textAnchor={i === 0 ? "start" : i === ordered.length - 1 ? "end" : "middle"}
              fontSize="11"
              fill="#5d5f60"
              className="num"
            >
              #{i + 1}
            </text>
          ))}
        </svg>
      </div>
    </section>
  );
}

export function EvalDashboard() {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [dataset, setDataset] = useState<EvalDatasetStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);

  async function refresh() {
    const [nextRuns, nextDataset] = await Promise.all([getEvalResults(), getEvalDatasetStatus()]);
    setRuns(nextRuns);
    setDataset(nextDataset);
  }

  useEffect(() => {
    refresh().catch((err) => setError(err instanceof Error ? err.message : "Failed to load evaluation data"));
  }, []);

  async function startEval() {
    setBusy(true);
    setError(null);
    setStatusMessage("Running evaluation suite...");
    try {
      const { eval_id } = await runEvaluation();
      let attempts = 0;
      const interval = window.setInterval(async () => {
        attempts += 1;
        try {
          const next = await getEvalResults();
          setRuns(next);
          if (next.some((run) => run.id === eval_id) || attempts >= 20) {
            window.clearInterval(interval);
            setBusy(false);
            setStatusMessage(null);
          }
        } catch {
          window.clearInterval(interval);
          setBusy(false);
          setStatusMessage(null);
        }
      }, 1500);
    } catch (err) {
      setBusy(false);
      setStatusMessage(null);
      setError(err instanceof Error ? err.message : "Evaluation failed");
    }
  }

  async function regenerate() {
    setBusy(true);
    setError(null);
    setStatusMessage("Synthesizing golden QA dataset from indexed documents...");
    try {
      await regenerateDataset();
      let attempts = 0;
      const interval = window.setInterval(async () => {
        attempts += 1;
        try {
          const ds = await getEvalDatasetStatus();
          setDataset(ds);
          if (ds.num_questions > 0 || attempts >= 10) {
            window.clearInterval(interval);
            setBusy(false);
            setStatusMessage(null);
          }
        } catch {
          window.clearInterval(interval);
          setBusy(false);
          setStatusMessage(null);
        }
      }, 1000);
    } catch (err) {
      setBusy(false);
      setStatusMessage(null);
      setError(err instanceof Error ? err.message : "Dataset generation failed");
    }
  }

  const latest = runs[0];
  const passCount = runs.filter((r) => r.passed).length;
  const passRate = runs.length ? Math.round((passCount / runs.length) * 100) : null;

  return (
    <div className="flex min-h-screen flex-col bg-ground text-ink">
      <Navbar />

      <div className="flex flex-1 px-2 pb-2 sm:px-4 sm:pb-4">
        <main className="mx-auto w-full max-w-[1200px] rounded-2xl border border-line bg-surface p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-rule pb-5">
            <div>
              <h1 className="text-[22px] font-semibold leading-7 tracking-[-0.02em] text-ink">Evaluations</h1>
              <p className="mt-1 text-sm text-muted">
                Quality gates require faithfulness &ge; 0.80 and answer relevancy &ge; 0.75 across live and batch runs.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={regenerate}
                disabled={busy}
                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-control bg-surface px-3 text-[13px] font-medium text-ink transition-colors hover:bg-raised disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RotateCw className="h-3.5 w-3.5" aria-hidden />
                Regenerate dataset
              </button>
              <button
                type="button"
                onClick={startEval}
                disabled={busy || (dataset?.num_questions ?? 0) === 0}
                title={(dataset?.num_questions ?? 0) === 0 ? "Generate golden dataset first" : "Run batch evaluation"}
                className="inline-flex h-8 items-center gap-1.5 rounded-md bg-ink px-3 text-[13px] font-medium text-surface transition-colors hover:bg-black disabled:cursor-not-allowed disabled:opacity-40"
              >
                <RefreshCcw className="h-3.5 w-3.5" aria-hidden />
                Run evaluation
              </button>
            </div>
          </div>

          {/* Divided KPI strip: one container split by 1px rules, regular 28px tabular values under 14px medium labels */}
          <section
            aria-label="Evaluation summary"
            className="mt-6 grid grid-cols-2 divide-y divide-line rounded-lg border border-line bg-surface sm:grid-cols-4 sm:divide-x sm:divide-y-0"
          >
            <div className="p-4">
              <p className="text-sm font-medium text-muted">Latest faithfulness</p>
              <p className="num mt-1 text-[28px] font-normal leading-9 text-ink">
                {latest ? latest.faithfulness_score.toFixed(2) : <span className="text-sm text-muted">-</span>}
              </p>
            </div>
            <div className="p-4">
              <p className="text-sm font-medium text-muted">Latest relevancy</p>
              <p className="num mt-1 text-[28px] font-normal leading-9 text-ink">
                {latest ? latest.answer_relevancy_score.toFixed(2) : <span className="text-sm text-muted">-</span>}
              </p>
            </div>
            <div className="p-4">
              <p className="text-sm font-medium text-muted">Pass rate</p>
              <p className="num mt-1 text-[28px] font-normal leading-9 text-ink">
                {passRate !== null ? (
                  <>
                    {passRate}
                    <span className="ml-0.5 text-sm text-muted">%</span>
                  </>
                ) : (
                  <span className="text-sm text-muted">-</span>
                )}
              </p>
            </div>
            <div className="p-4">
              <p className="text-sm font-medium text-muted">Golden dataset</p>
              <p className="num mt-1 text-[28px] font-normal leading-9 text-ink">
                {dataset ? (
                  <>
                    {dataset.num_questions}
                    <span className="ml-1 text-sm text-muted">questions</span>
                  </>
                ) : (
                  <span className="text-sm text-muted">-</span>
                )}
              </p>
            </div>
          </section>

          {busy && (
            <div className="mt-4 inline-flex items-center gap-2 rounded-md border border-line bg-raised px-3 py-2 text-xs text-ink">
              <span>{statusMessage || "Working"}</span>
              <LoadingDots />
            </div>
          )}
          {error && <div className="mt-4 rounded-md border border-[#f5c2b8] bg-[#ffedea] p-3 text-xs text-[#831c1e]">{error}</div>}

          <EvalTrendChart runs={runs} />

          <section className="mt-6">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-base font-medium text-ink">Evaluation history</h2>
              <span className="num text-xs text-muted">{runs.length} recent runs</span>
            </div>

            <div
              tabIndex={0}
              role="region"
              aria-labelledby="eval-table-caption"
              className="table-wrapper scroller rounded-lg border border-line bg-surface"
            >
              <table className="eval-table w-full border-separate border-spacing-0 text-sm">
                <caption id="eval-table-caption" className="sr-only">
                  Last 20 evaluation runs
                </caption>
                <thead className="sticky top-0 z-10 bg-surface text-left text-xs font-normal text-muted">
                  <tr>
                    <th scope="col" className="border-b border-line px-4 py-2.5">Timestamp</th>
                    <th scope="col" className="border-b border-line px-4 py-2.5">Trigger</th>
                    <th scope="col" className="border-b border-line px-4 py-2.5 text-right">Faithfulness</th>
                    <th scope="col" className="border-b border-line px-4 py-2.5 text-right">Relevancy</th>
                    <th scope="col" className="border-b border-line px-4 py-2.5 text-right">Questions</th>
                    <th scope="col" className="border-b border-line px-4 py-2.5 text-right">Result</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => {
                    const parsed = parseRawDetails(run.raw_results);
                    const expanded = expandedRunId === run.id;
                    const hasDetails = Boolean(parsed.details?.length || parsed.error);
                    return (
                      <Fragment key={run.id}>
                        <tr className="hover:bg-ground">
                          <td data-label="Timestamp" className="num border-b border-rule px-4 py-3 text-[13px] text-ink">
                            {new Date(run.run_timestamp).toLocaleString()}
                          </td>
                          <td data-label="Trigger" className="border-b border-rule px-4 py-3">
                            <span className="inline-flex rounded bg-raised px-2 py-0.5 text-[13px] font-medium text-ink">
                              {run.triggered_by}
                            </span>
                          </td>
                          <td data-label="Faithfulness" className="num border-b border-rule px-4 py-3 text-right text-[13px] text-ink">
                            {run.faithfulness_score.toFixed(2)}
                          </td>
                          <td data-label="Relevancy" className="num border-b border-rule px-4 py-3 text-right text-[13px] text-ink">
                            {run.answer_relevancy_score.toFixed(2)}
                          </td>
                          <td data-label="Questions" className="num border-b border-rule px-4 py-3 text-right text-[13px] text-ink">
                            <div className="inline-flex items-center justify-end gap-2">
                              <span>{run.num_questions}</span>
                              {hasDetails && (
                                <button
                                  type="button"
                                  onClick={() => setExpandedRunId(expanded ? null : run.id)}
                                  className="inline-flex items-center gap-0.5 text-xs font-medium text-accent hover:underline"
                                >
                                  {expanded ? (
                                    <ChevronUp className="h-3.5 w-3.5" aria-hidden />
                                  ) : (
                                    <ChevronDown className="h-3.5 w-3.5" aria-hidden />
                                  )}
                                  Details
                                </button>
                              )}
                            </div>
                          </td>
                          <td data-label="Result" className="border-b border-rule px-4 py-3 text-right">
                            {run.passed ? (
                              <span className="inline-flex items-center gap-1 rounded bg-[#dcfae5] px-2 py-0.5 text-xs font-medium text-[#04250e]">
                                <CheckCircle2 className="h-3 w-3" aria-hidden />
                                PASS
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded bg-[#ffedea] px-2 py-0.5 text-xs font-medium text-[#831c1e]">
                                <XCircle className="h-3 w-3" aria-hidden />
                                FAIL
                              </span>
                            )}
                          </td>
                        </tr>
                        {expanded && (
                          <tr className="bg-ground">
                            <td colSpan={6} className="border-b border-line px-4 py-3 text-xs text-muted">
                              {parsed.error && <p className="text-clay">Error: {parsed.error}</p>}
                              {parsed.details && (
                                <div className="space-y-1.5">
                                  <p className="font-medium text-ink">
                                    Evaluator: {parsed.mode || "ragas"} ({parsed.details.length} sampled)
                                  </p>
                                  {parsed.details.slice(0, 5).map((item, idx) => (
                                    <div
                                      key={idx}
                                      className="flex flex-wrap items-center justify-between gap-2 rounded border border-line bg-surface px-3 py-1.5"
                                    >
                                      <span className="truncate font-medium text-ink">{String(item.question || "")}</span>
                                      <span className="num text-xs text-muted">
                                        F {Number(item.faithfulness ?? 0).toFixed(2)} · R {Number(item.answer_relevancy ?? 0).toFixed(2)}
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                  {runs.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-xs text-muted">
                        No evaluation runs yet. Upload documents, generate a golden dataset, or ask a question in Workspace.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}
