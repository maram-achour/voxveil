// Page de référence pour le jury : chaîne de traitement, paramètres, mesures et limites.

function Pipeline() {
  const steps = [
    ["Acquisition", "mono · 16 kHz", "anti-repliement"],
    ["VAD", "énergie + ZCR", "segments de parole"],
    ["Trames", "20 ms · pas 10 ms", "√Hann"],
    ["LPC", "ordre 20", "Levinson-Durbin"],
    ["θ → θ^α", "pôles complexes", "rayon conservé"],
    ["Synthèse", "résidu · 1/A′(z)", "recouvrement-addition"],
  ];
  const W = 760, bw = 112, gap = (W - 16 - steps.length * bw) / (steps.length - 1);
  return (
    <svg className="chart" viewBox={`0 0 ${W} 150`} role="img"
         aria-label="Chaîne : acquisition, détection d'activité vocale, découpage en trames, analyse LPC, transformation des pôles, synthèse par recouvrement-addition ; mesures par ECAPA et Whisper.">
      <defs>
        <marker id="m-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="var(--ink-3)" />
        </marker>
      </defs>
      {steps.map(([t, a, b], i) => {
        const x = 8 + i * (bw + gap);
        const accent = i === 4;
        return (
          <g key={t}>
            <rect x={x} y={12} width={bw} height={66} rx={6} fill={accent ? "var(--veil-soft)" : "var(--surface)"}
                  stroke={accent ? "var(--veil)" : "var(--rule-strong)"} strokeWidth={accent ? 1.6 : 1} />
            <text className="lbl" x={x + bw / 2} y={36} textAnchor="middle" style={{ fontWeight: 600, fill: "var(--ink)" }}>{t}</text>
            <text x={x + bw / 2} y={53} textAnchor="middle">{a}</text>
            <text x={x + bw / 2} y={68} textAnchor="middle">{b}</text>
            {i < steps.length - 1 && (
              <line x1={x + bw + 2} x2={x + bw + gap - 3} y1={45} y2={45} stroke="var(--ink-3)" markerEnd="url(#m-arrow)" />
            )}
          </g>
        );
      })}
      <path d={`M${8 + 5 * (bw + gap) + bw / 2} 78V112H${W - 8}`} fill="none" stroke="var(--ink-3)" strokeDasharray="3 3" />
      <path d={`M${8 + 0.5 * bw} 78V112H${8 + 5 * (bw + gap) + bw / 2}`} fill="none" stroke="var(--ink-3)" strokeDasharray="3 3" />
      <text className="lbl" x={W / 2} y={132} textAnchor="middle">original et transformé → ECAPA (identité) · Whisper (intelligibilité)</text>
    </svg>
  );
}

export function Method() {
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Méthode</h1>
          <p>Ce qui est calculé, comment, et ce que les résultats ne disent pas.</p>
        </div>
      </div>
      <div className="method-grid">
        <article className="prose">
          <section className="panel"><div className="panel-body"><Pipeline /></div></section>

          <h2>Modèle source-filtre</h2>
          <p>Une trame de parole est modélisée comme une excitation <em>e[n]</em> (le résidu : vibrations des cordes vocales ou bruit) filtrée par le conduit vocal, représenté par un filtre tout-pôle 1/A(z). Les coefficients de A(z) sont obtenus par la méthode d'autocorrélation et l'algorithme de Levinson-Durbin, implémentés par nous.</p>
          <div className="formula">A(z) = 1 + a₁z⁻¹ + … + a₂₀z⁻²⁰      e[n] = s[n] + Σ aₖ s[n−k]</div>

          <h2>Transformation de McAdams</h2>
          <p>Chaque pôle complexe z = r·e<sup>jθ</sup> du filtre est remplacé par r·e<sup>jθ<sup>α</sup></sup>, son conjugué suit. Le rayon r ne change pas : le filtre reste stable. Pour α &lt; 1, les angles inférieurs à 1 radian (≈ 2,5 kHz à 16 kHz) augmentent et les autres diminuent : les formants se rapprochent de 2,5 kHz. Le résidu n'est pas modifié, donc la hauteur, le rythme et le contenu linguistique sont conservés.</p>
          <p>Méthode de référence « traitement du signal » du VoicePrivacy Challenge (Patino et al., Interspeech 2021). Aucun apprentissage n'est nécessaire.</p>

          <h2>Mesures</h2>
          <ul>
            <li><strong>Protection</strong> : similarité cosinus entre empreintes ECAPA-TDNN (SpeechBrain, préentraîné sur VoxCeleb). Au-dessus du seuil (0,25), la voix est considérée comme reconnue.</li>
            <li><strong>Intelligibilité</strong> : transcription par Whisper (faster-whisper, int8, processeur) et taux d'erreur sur les mots (WER) par rapport au texte de référence.</li>
            <li><strong>Exactitude</strong> : avec α = 1, la chaîne analyse-synthèse reconstruit le signal à plus de 40 dB de rapport signal/erreur (test automatisé).</li>
          </ul>
          <p>Ces deux modèles sont des instruments de mesure : nous ne les avons pas entraînés.</p>

          <h2>Limites</h2>
          <ul>
            <li>Un α fixe est réversible par un attaquant qui connaît la méthode ; le tirage aléatoire de α limite ce risque sans le supprimer.</li>
            <li>Passer sous le seuil ne suffit pas : si la voix d'origine reste la plus proche parmi les voix enrôlées, un attaquant qui choisit le meilleur score la retrouve. Le Studio le signale.</li>
            <li>ECAPA a été entraîné sur des voix de célébrités majoritairement anglophones ; son seuil doit être recalibré sur nos propres enregistrements.</li>
            <li>Les exemples fournis sont des voix de synthèse Windows : ils servent à la démonstration, pas à l'évaluation.</li>
          </ul>

          <h2>Confidentialité</h2>
          <p>Tout le calcul est local. Les fichiers audio sont supprimés automatiquement au bout de 60 minutes. Pour les voix enrôlées, seule l'empreinte et la date du consentement sont conservées.</p>
        </article>

        <aside className="aside">
          <section className="panel">
            <div className="panel-head"><h3>Paramètres</h3></div>
            <table className="table">
              <tbody>
                <tr><td>Échantillonnage</td><td className="num">16 kHz</td></tr>
                <tr><td>Trame / pas</td><td className="num">20 / 10 ms</td></tr>
                <tr><td>Fenêtre</td><td className="num">√Hann</td></tr>
                <tr><td>Ordre LPC</td><td className="num">20</td></tr>
                <tr><td>α (aléatoire)</td><td className="num">0,5 – 0,9</td></tr>
                <tr><td>Seuil ECAPA</td><td className="num">0,25</td></tr>
              </tbody>
            </table>
          </section>
          <section className="panel">
            <div className="panel-head"><h3>Références</h3></div>
            <div className="panel-body small stack" style={{ gap: 8 }}>
              <a href="https://arxiv.org/abs/2011.01130" target="_blank" rel="noreferrer">Patino et al. — McAdams coefficient (2021)</a>
              <a href="https://arxiv.org/abs/2404.02677" target="_blank" rel="noreferrer">VoicePrivacy 2024 — plan d'évaluation</a>
              <a href="https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb" target="_blank" rel="noreferrer">SpeechBrain ECAPA-TDNN</a>
              <a href="https://github.com/SYSTRAN/faster-whisper" target="_blank" rel="noreferrer">faster-whisper</a>
            </div>
          </section>
        </aside>
      </div>
    </>
  );
}
