import { AudioWaveform, BookOpen, ScanLine, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { BrandMark } from "./components/BrandMark";
import { Anatomy } from "./pages/Anatomy";
import { Method } from "./pages/Method";
import { Speakers } from "./pages/Speakers";
import { Studio } from "./pages/Studio";
import { SessionProvider, useHealth } from "./state";

const PAGES = [
  { path: "studio", label: "Studio", icon: AudioWaveform, Component: Studio },
  { path: "anatomie", label: "Anatomie", icon: ScanLine, Component: Anatomy },
  { path: "voix", label: "Voix enrôlées", icon: Users, Component: Speakers },
  { path: "methode", label: "Méthode", icon: BookOpen, Component: Method },
] as const;

type Path = (typeof PAGES)[number]["path"];

function currentPath(): Path {
  const p = window.location.hash.replace(/^#\/?/, "");
  return (PAGES.find((x) => x.path === p)?.path ?? "studio") as Path;
}

export function navigate(path: Path) {
  window.location.hash = `/${path}`;
}

function ModelStatus() {
  const { health, offline } = useHealth();
  let cls = "loading";
  let text = "Connexion au serveur…";
  if (offline) {
    cls = "error";
    text = "Serveur injoignable";
  } else if (health) {
    const states = [health.speaker_model.state, health.asr_model.state];
    if (states.includes("error")) {
      cls = "error";
      text = "Modèle indisponible";
    } else if (states.every((s) => s === "ready")) {
      cls = "ready";
      text = `Modèles prêts · Whisper ${health.whisper_model}`;
    } else {
      text = "Chargement des modèles…";
    }
  }
  const detail = health?.speaker_model.error ?? health?.asr_model.error ?? undefined;
  return (
    <div className="model-status" role="status" title={detail}>
      <span className={`dot ${cls}`} aria-hidden="true" />
      <span>{text}</span>
    </div>
  );
}

export function App() {
  const [path, setPath] = useState<Path>(currentPath);
  useEffect(() => {
    const on = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const page = PAGES.find((p) => p.path === path)!;
  useEffect(() => {
    document.title = `${page.label} — VoxVeil`;
  }, [page]);

  return (
    <SessionProvider>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/studio" style={{ color: "inherit", textDecoration: "none" }}>
            <BrandMark />
            VoxVeil <small>anonymisation vocale</small>
          </a>
          <nav className="nav" aria-label="Pages">
            {PAGES.map(({ path: p, label, icon: Icon }) => (
              <a key={p} href={`#/${p}`} aria-current={p === path ? "page" : undefined}>
                <Icon size={16} aria-hidden="true" />
                {label}
              </a>
            ))}
          </nav>
          <ModelStatus />
        </div>
      </header>
      <main>
        <page.Component />
      </main>
    </SessionProvider>
  );
}
