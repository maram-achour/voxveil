// Mise en forme française des nombres (virgule décimale).

const nf = (digits: number) =>
  new Intl.NumberFormat("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const num = (x: number, digits = 2) => nf(digits).format(x);
export const pct = (x: number, digits = 0) => `${nf(digits).format(x * 100)} %`;
export const seconds = (x: number) => `${nf(1).format(x)} s`;
export const hz = (x: number) => (x >= 1000 ? `${nf(2).format(x / 1000)} kHz` : `${Math.round(x)} Hz`);
export const clock = (x: number) => {
  const m = Math.floor(x / 60);
  const s = x - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
};
export const date = (iso: string) =>
  new Intl.DateTimeFormat("fr-FR", { dateStyle: "medium", timeStyle: "short" }).format(new Date(iso));

// Différence mot à mot (plus longue sous-suite commune) pour montrer ce que la transformation a changé.
export function wordDiff(before: string, after: string) {
  const norm = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const a = before.split(/\s+/).filter(Boolean);
  const b = after.split(/\s+/).filter(Boolean);
  const dp: number[][] = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      dp[i][j] = norm(a[i]) === norm(b[j]) ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const keepA = new Array(a.length).fill(false);
  const keepB = new Array(b.length).fill(false);
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (norm(a[i]) === norm(b[j])) {
      keepA[i++] = true;
      keepB[j++] = true;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
    else j++;
  }
  return {
    before: a.map((w, k) => ({ w, same: keepA[k] })),
    after: b.map((w, k) => ({ w, same: keepB[k] })),
  };
}
