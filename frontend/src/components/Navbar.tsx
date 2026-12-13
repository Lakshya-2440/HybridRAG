"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Menu, X } from "lucide-react";
import { getHealth, type HealthStatus } from "@/lib/api";

interface NavbarProps {
  mobileMenuOpen?: boolean;
  onToggleMobileMenu?: () => void;
}

export function Navbar({ mobileMenuOpen, onToggleMobileMenu }: NavbarProps) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthStatus | null>(null);

  useEffect(() => {
    let active = true;
    const load = () => {
      getHealth()
        .then((data) => {
          if (active) setHealth(data);
        })
        .catch(() => {
          if (active) setHealth(null);
        });
    };
    load();
    const timer = window.setInterval(load, 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  const navItems = [
    { href: "/", label: "Workspace" },
    { href: "/eval", label: "Evaluations" },
  ];

  return (
    <header className="h-12 shrink-0 bg-ground px-4 sm:px-6">
      <div className="flex h-full items-center justify-between gap-4">
        <div className="flex items-center gap-6">
          {onToggleMobileMenu && (
            <button
              type="button"
              onClick={onToggleMobileMenu}
              aria-label={mobileMenuOpen ? "Close documents drawer" : "Open documents drawer"}
              aria-expanded={mobileMenuOpen}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-control bg-surface text-ink md:hidden"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" aria-hidden /> : <Menu className="h-4 w-4" aria-hidden />}
            </button>
          )}

          <Link
            href="/"
            className="flex items-center gap-2 text-ink focus-visible:outline-2 focus-visible:outline-accent"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              fill="none"
              aria-hidden="true"
              className="shrink-0 text-accent"
            >
              <rect x="2" y="3" width="7" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.6" />
              <rect x="11" y="11" width="7" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.6" />
              <path d="M9 6H14.5V11" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
              <path d="M5.5 9V14H11" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
            <span className="text-sm font-semibold tracking-tight">HybridRAG</span>
          </Link>

          <nav aria-label="Primary" className="flex h-12 items-center gap-5">
            {navItems.map(({ href, label }) => {
              const current = pathname === href;
              return (
                <Link
                  key={href}
                  href={href}
                  aria-current={current ? "page" : undefined}
                  className={`relative flex h-12 items-center text-sm transition-colors focus-visible:outline-2 focus-visible:outline-accent ${
                    current
                      ? "font-medium text-ink after:absolute after:inset-x-0 after:bottom-0 after:h-[2px] after:bg-accent"
                      : "text-muted hover:text-ink"
                  }`}
                >
                  {label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="hidden items-center gap-3 text-[13px] text-muted sm:flex">
          {health ? (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-fern" aria-hidden />
                <span className="font-medium text-ink">
                  {health.mode === "remote" ? "Remote LLM" : "Local pipeline"}
                </span>
              </span>
              <span className="num text-[13px] text-muted">
                {health.chroma_chunks ?? health.bm25_docs} chunks
              </span>
            </>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-honey">
              <span className="h-2 w-2 rounded-full bg-honey" aria-hidden />
              <span>Connecting</span>
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
