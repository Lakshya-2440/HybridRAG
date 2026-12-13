export function LoadingDots() {
  return (
    <span className="inline-flex items-center gap-1" aria-label="Loading">
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-40 transition-opacity duration-300" />
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-70 transition-opacity duration-300" />
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-100 transition-opacity duration-300" />
    </span>
  );
}
