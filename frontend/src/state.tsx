import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api, errorMessage, type Analysis, type AudioMeta, type Comparison, type Health } from "./api";

// --------------------------------------------------------------- session de travail
// Partagée entre Studio et Anatomie. Les identifiants sont mémorisés localement pour
// survivre à un rechargement ; les fichiers expirent côté serveur au bout de 60 min.

export interface Session {
  original: AudioMeta | null;
  transformed: AudioMeta | null;
  alpha: number;
  random: boolean;
  order: number;
  comparison: Comparison | null;
  reference: string;
  language: string;
}

const initial: Session = {
  original: null, transformed: null, alpha: 0.8, random: false, order: 20,
  comparison: null, reference: "", language: "",
};
const KEY = "voxveil.session";

type Ctx = [Session, (patch: Partial<Session>) => void];
const SessionContext = createContext<Ctx | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [s, setS] = useState<Session>(initial);
  const update = (patch: Partial<Session>) => setS((prev) => ({ ...prev, ...patch }));

  useEffect(() => {
    let saved: { o?: string; t?: string; alpha?: number; order?: number; random?: boolean } = {};
    try {
      saved = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    } catch {
      /* stockage indisponible : on repart d'une session vide */
    }
    if (typeof saved.alpha === "number") update({ alpha: saved.alpha, order: saved.order ?? 20, random: !!saved.random });
    if (saved.o) {
      api.meta(saved.o).then(async (o) => {
        const t = saved.t ? await api.meta(saved.t).catch(() => null) : null;
        update({ original: o, transformed: t, reference: o.reference_text ?? "" });
      }).catch(() => undefined);
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify({
        o: s.original?.id, t: s.transformed?.id, alpha: s.alpha, order: s.order, random: s.random,
      }));
    } catch {
      /* navigation privée : pas de mémorisation */
    }
  }, [s.original, s.transformed, s.alpha, s.order, s.random]);

  return <SessionContext.Provider value={[s, update]}>{children}</SessionContext.Provider>;
}

export function useSession(): Ctx {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("SessionProvider manquant");
  return ctx;
}

// --------------------------------------------------------------- analyses (cache)
const cache = new Map<string, Promise<Analysis>>();

export function useAnalysis(id: string | undefined) {
  const [state, setState] = useState<{ data: Analysis | null; loading: boolean; error: string | null }>({
    data: null, loading: false, error: null,
  });
  useEffect(() => {
    if (!id) {
      setState({ data: null, loading: false, error: null });
      return;
    }
    let alive = true;
    setState((s) => ({ data: s.data?.meta.id === id ? s.data : null, loading: true, error: null }));
    if (!cache.has(id)) cache.set(id, api.analysis(id));
    cache.get(id)!.then(
      (data) => alive && setState({ data, loading: false, error: null }),
      (e) => {
        cache.delete(id);
        if (alive) setState({ data: null, loading: false, error: errorMessage(e) });
      },
    );
    return () => {
      alive = false;
    };
  }, [id]);
  return state;
}

// --------------------------------------------------------------- état des modèles
export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const timer = useRef<number>();
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const h = await api.health();
        if (!alive) return;
        setHealth(h);
        setOffline(false);
        const settled = [h.speaker_model.state, h.asr_model.state].every((st) => st !== "not_loaded");
        timer.current = window.setTimeout(poll, settled ? 30000 : 1500);
      } catch {
        if (!alive) return;
        setOffline(true);
        timer.current = window.setTimeout(poll, 3000);
      }
    };
    void poll();
    return () => {
      alive = false;
      window.clearTimeout(timer.current);
    };
  }, []);
  return { health, offline };
}
