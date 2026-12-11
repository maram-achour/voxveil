// Marque : un tracé de voix dont la moitié droite passe derrière un voile.
export function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
      <rect width="24" height="24" rx="5" fill="var(--veil)" />
      <path d="M3.5 12.5h2l1.6-4.5 2.4 9 2.5-11 2.5 11 2.4-9 1.6 4.5h2" fill="none" stroke="var(--on-accent)"
            strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <rect x="12" y="0" width="12" height="24" rx="0" fill="var(--veil)" opacity="0.55" />
    </svg>
  );
}
