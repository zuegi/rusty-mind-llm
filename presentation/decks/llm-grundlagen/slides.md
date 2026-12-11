---
theme: default
layout: default
class: flex items-center text-left !bg-cover !bg-center
style: "background-image: url('/cover-bg.svg')"
title: rusty-mind-llm — Vom Text zum kleinen Sprachmodell
info: |
  Ein Lernprojekt in Rust mit Burn, basierend auf Kapitel 1 bis 18.
  LLM-Grundlagen ohne Vorwissen: Architektur, Training und Grenzen.
lang: de
colorSchema: light
transition: slide-left
fonts:
  sans: Arial
  mono: monospace
  provider: none
---

<div class="max-w-xl">
  <div class="inline-block px-3 py-1 rounded-full text-xs font-bold tracking-wider uppercase bg-orange-100 text-orange-800 border border-orange-300 mb-4">
    Lernprojekt in Rust · Burn · Kapitel 1–18
  </div>

  <h1 class="!text-5xl !font-bold !text-slate-900 !leading-tight !mb-3">
    rusty-mind-llm
  </h1>

  <p class="!text-xl !text-slate-600 !font-normal !leading-snug !mt-0 !mb-8">
    Vom Text zum kleinen Sprachmodell —<br />
    wie ein LLM lernt, bewertet wird und wo seine Grenzen liegen
  </p>

  <div class="text-sm text-slate-600 space-y-1">
    <div class="font-semibold text-slate-900">René Weishaupt</div>
    <div class="text-xs text-slate-500">LLM-Grundlagen ohne Vorwissen · <span class="font-mono text-orange-700">github.com/zuegi/rusty-mind-llm</span></div>
  </div>
</div>

<!--
Folie 1/28 · Startfolie (vor dem eigentlichen Zeitblock / beim Ankommen des Publikums).
Titel: rusty-mind-llm — Ein eigenes kleines Sprachmodell von Grund auf in Rust mit Burn.
-->

---
layout: default
---

<PhaseBadge phase="overview" label="Überblick" />
<SourceFooter chapter="Kap. 1–18" />

# Was dich heute erwartet
<div class="text-sm text-slate-500 -mt-3 mb-2">In drei Teilen vom einzelnen Wort zum eigenen kleinen Sprachmodell — ohne Vorwissen und ohne Zauber.</div>

<div class="space-y-3 mt-4">
  <div class="grid grid-cols-3 gap-4 text-xs leading-snug">
    <div class="p-3.5 rounded-lg bg-emerald-50 border border-emerald-200 space-y-1.5">
      <div class="text-[10px] font-bold uppercase tracking-wider text-emerald-700">Teil 1 · Inferenz</div>
      <div class="text-sm font-bold text-emerald-950">Architektur &amp; Textgenerierung</div>
      <div class="text-slate-700 space-y-1 pt-1">
        <div>• Tokens, Embeddings &amp; Attention</div>
        <div>• Transformer-Block &amp; komplettes GPT</div>
        <div>• Logits, Softmax, Temperatur &amp; Schleife</div>
      </div>
    </div>
    <div class="p-3.5 rounded-lg bg-red-50 border border-red-200 space-y-1.5">
      <div class="text-[10px] font-bold uppercase tracking-wider text-red-700">Teil 2 · Training &amp; Validierung</div>
      <div class="text-sm font-bold text-red-950">Lernen &amp; Validierung</div>
      <div class="text-slate-700 space-y-1 pt-1">
        <div>• Trainingsbeispiele &amp; Cross-Entropy-Loss</div>
        <div>• Backpropagation, Adam &amp; Lernrate</div>
        <div>• Validierung, Overfitting &amp; Checkpoints</div>
      </div>
    </div>
    <div class="p-3.5 rounded-lg bg-indigo-50 border border-indigo-200 space-y-1.5">
      <div class="text-[10px] font-bold uppercase tracking-wider text-indigo-700">Teil 3 · Fazit &amp; Ausblick</div>
      <div class="text-sm font-bold text-indigo-950">Praxis, Grenzen &amp; Ausblick</div>
      <div class="text-slate-700 space-y-1 pt-1">
        <div>• Echte Ausgabe unseres Mini-Modells</div>
        <div>• Drei Betriebsmodi als Spickzettel</div>
        <div>• Was bleibt, Grenzen &amp; Buch-Roadmap</div>
      </div>
    </div>
  </div>

  <div class="p-3.5 rounded-lg bg-slate-900 text-white border border-slate-700 text-xs leading-snug flex items-center justify-between gap-4">
    <div>
      <span class="text-[10px] uppercase tracking-wider text-slate-400 font-semibold block mb-0.5">Lernziel</span>
      <span class="text-sm font-semibold">Nach diesem Vortrag weißt du, was in einem LLM wirklich passiert — und was nicht.</span>
    </div>
    <div class="text-[11px] font-mono text-amber-300 shrink-0">rusty-mind-llm · Kap. 1–18</div>
  </div>
</div>

<!--
Folie 2/28 · 0:00–0:45.
Kurze Orientierung: 3 klare Blöcke, deren Farben sich oben rechts im PhaseBadge durch das gesamte Deck ziehen.
Kurz auf die Fußzeile links unten hinweisen: heute bewusst kein Code — jede Folie verweist auf das zugehörige Buchkapitel und die Rust-Datei im Repo (QR-Codes am Schluss).
-->

---
layout: default
---

<PhaseBadge phase="overview" label="Einstieg" />
<SourceFooter chapter="Kap. 1" />

# Vom Text zum kleinen Sprachmodell
<div class="text-sm text-slate-500 -mt-3 mb-1">Wie ein Sprachmodell Schritt für Schritt Text fortsetzt — ohne fertige Sätze nachzuschlagen.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="space-y-3">

<div class="p-4 rounded-lg bg-slate-900 text-white border border-slate-700">
  <div class="text-[11px] uppercase tracking-wide text-slate-400">Einstiegsfrage</div>
  <div class="text-xl font-bold mt-1">Wie geht „Der Hund …“ weiter?</div>
</div>

<div class="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs leading-snug space-y-1.5 text-slate-800">
  <div>• <strong>Kein Nachschlagen:</strong> Ein Sprachmodell sucht keine fertigen Sätze aus einer Datenbank.</div>
  <div>• <strong>Schätzen pro Schritt:</strong> Es berechnet für jedes mögliche nächste Wort eine Wahrscheinlichkeit.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="1" />
</div>
</div>

<!--
Folie 3/28 · 0:45–2:00.

Etwa 20 Sekunden persönliche Entstehungsgeschichte:
„Ich habe ursprünglich mit Kotlin angefangen. Für meinen Ansatz fehlten mir
passende Libraries; der eigene Implementierungsaufwand wurde zu groß.
Deshalb bin ich zu Rust mit Burn gewechselt und habe dort einen strukturierten
Lernpfad aufgebaut.“ Kein allgemeiner Vergleich der Sprachen.

Hinweis auf das offene Repo und das begleitende deutsche Buch (aktueller Stand:
Kapitel 1–18).

Danach das Publikum mögliche Fortsetzungen für „Der Hund …“ nennen lassen.
Lernziel: nächste Wort-/Tokenvorhersage, Lernen und Grenzen der Auswertung verstehen.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 2" code="crates/training/src/tokenizer.rs" />

# Text in Token und Nummern
<div class="text-sm text-slate-500 -mt-3 mb-1">Computer können nur rechnen — der Tokenizer übersetzt Text zuerst in Tokens und Nummern (IDs).</div>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-6 items-center">
<div class="text-sm leading-snug space-y-3">

<div class="my-4 flex items-center gap-2 text-xs font-mono">
  <span class="px-3 py-1.5 rounded bg-slate-100 border border-slate-300">„Der Hund“</span>
  <span class="text-slate-400">→</span>
  <span class="px-2.5 py-1.5 rounded bg-blue-50 border border-blue-300">Der</span>
  <span class="px-2.5 py-1.5 rounded bg-blue-50 border border-blue-300">Hund</span>
  <span class="text-slate-400">→</span>
  <span class="px-2.5 py-1.5 rounded bg-amber-50 border border-amber-300 font-bold">0</span>
  <span class="px-2.5 py-1.5 rounded bg-amber-50 border border-amber-300 font-bold">1</span>
</div>

- Der **Tokenizer** (außerhalb des Modells) zerlegt Text in **Tokens**: Wörter, Wortteile oder Satzzeichen.
- Jedes Token bekommt eine **Nummer (ID)** — wie eine Artikelnummer, noch ohne Bedeutung.

</div>
<div>
  <LlmArchitecture :step="2" />
</div>
</div>

<!--
Folie 4/28 · 2:00–3:15. Grundlage: Kapitel 1–2.

Die IDs 0 und 1 gehören zu unserer künstlichen Beispieltabelle auf Folie 12.
Der echte GPT-2-Tokenizer im Projekt kennt 50.257 verschiedene Tokens.
Wichtig: Tokenizer und Sprachmodell sind getrennte Bausteine.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 3" code="crates/model/src/embedding.rs" />

# Jedes Token wird zum Vektor
<div class="text-sm text-slate-500 -mt-3 mb-1">Aus jeder Token-ID plus ihrer Position entsteht ein Zahlenvektor, mit dem das Modell rechnen kann.</div>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-6 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="p-3 rounded-lg bg-pink-50 border border-pink-200 text-xs space-y-1.5 font-mono">
  <div class="text-[10px] font-sans font-semibold uppercase tracking-wide text-pink-800">Token-ID → Embedding-Vektor + Positions-Vektor</div>
  <div><strong>Der</strong> &nbsp;(ID 0) → [ 0.12, -0.45, 0.88, … ] + <strong>Pos. 1</strong></div>
  <div><strong>Hund</strong> (ID 1) → [ 0.74,  0.31, -0.19, … ] + <strong>Pos. 2</strong></div>
</div>

- **Embedding = Vektor:** Koordinaten statt bloßer Nummer — erst mit Vektoren kann das Modell rechnen und Ähnlichkeit ausdrücken (z. B. „Hund“ nah bei „Katze“).
- **Positions-Embedding:** eigener Vektor gleicher Länge — wird addiert, damit die Reihenfolge zählt („Hund beißt Katze“ ≠ „Katze beißt Hund“).

**Wo welcher Vektor liegt, lernt das Modell erst beim Training.**

</div>
<div>
  <LlmArchitecture :step="3" />
</div>
</div>

<!--
Folie 5/28 · 3:15–4:30. Grundlage: Kapitel 3.

Die gezeigten Zahlen sind reine Platzhalter zur Anschauung.
Embeddings sind kein vorab festgelegter „Bedeutungscode“ — sie starten als
Zufallszahlen und werden erst durch Training sinnvoll.
Im Projekt sind sowohl Token- als auch Positions-Embeddings lernbar.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 4–5" code="crates/model/src/attention.rs" />

# Masked Attention: Wer gehört zu wem?
<div class="text-sm text-slate-500 -mt-3 mb-1">Jedes Token gewichtet frühere Tokens im Satz, um Zusammenhänge zu erkennen — ohne vorzuspicken.</div>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="text-xs font-semibold uppercase tracking-wide text-indigo-700">
  Anschauungsbeispiel: Worauf bezieht sich „er“?
</div>

<div class="p-3 rounded-lg bg-indigo-50 border border-indigo-200 text-xs space-y-2">
  <div class="flex flex-wrap items-center gap-1 font-mono">
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-500">Die</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-500">Katze</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-500">sieht</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-500">den</span>
    <span class="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-400 font-bold text-amber-900">Hund</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-400">—</span>
    <span class="px-1.5 py-0.5 rounded bg-indigo-600 text-white font-bold">er</span>
    <span class="px-1.5 py-0.5 rounded bg-slate-200 border border-dashed border-slate-400 text-slate-500">???</span>
  </div>
  <div class="text-indigo-900">
    <strong>er</strong> schaut stark zurück auf <strong>Hund</strong> (kaum auf Katze) — <strong>???</strong> bleibt gesperrt.
  </div>
</div>

- **Attention:** jedes Wort schaut auf frühere Wörter und gewichtet, welche gerade wichtig sind.
- **Multi-Head:** mehrere Blickwinkel gleichzeitig (z. B. Satzbezug, Grammatik, Thema).
- **Masked:** spätere Wörter bleiben verdeckt — beim Lernen kein „Spicken“ in der Zukunft.

</div>
<div>
  <LlmArchitecture :step="4" />
</div>
</div>

<!--
Folie 6/28 · 4:30–6:00. Grundlage: Kapitel 4 und 5.

Tonspur-Leitfaden:
- Am Beispielsatz zeigen: Das Wort „er“ allein sagt fast nichts. Erst der
  Rückblick auf „Hund“ macht klar, wer gemeint ist.
- Multi-Head = das Modell macht diesen Rückblick nicht nur einmal, sondern mit
  mehreren parallelen „Blickwinkeln“ (keine fix vorprogrammierten Rollen!).
- Masked = alles rechts vom aktuellen Wort wird abgedeckt, damit das Modell
  wirklich das nächste Wort vorhersagen lernt statt zu spicken.

Hinweis: Das Satzbeispiel ist ein reines Anschauungsbeispiel (keine echte
Attention-Messung aus dem Modell). Keine Q/K/V-Formeln im Hauptteil.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 5" code="crates/model/src/attention.rs" />

# Multi-Head Attention: Warum parallel?
<div class="text-sm text-slate-500 -mt-3 mb-1">Mehrere Heads und alle Tokens laufen parallel — das bringt GPUs auf Tempo.</div>

<div class="grid grid-cols-[1.05fr_0.95fr] gap-5 items-center">
<div class="space-y-2 text-sm leading-snug">

- **Aufteilen statt verdoppeln:** `embedding_dim` wird ohne Rest durch `num_heads` geteilt (`embedding_dim % num_heads == 0`, `head_dim = embedding_dim / num_heads`) — am Ende wieder zusammengefügt → **gleiche Länge**.
- **Zwei Ebenen Parallelität (der Durchbruch):**
  1. **Alle Heads gleichzeitig** auf ihren Teilvektoren.
  2. **Alle Tokens gleichzeitig** beim Training als große Matrixrechnung auf der GPU (statt Token-für-Token).

<div class="p-2.5 rounded-lg bg-orange-50 border border-orange-200 text-xs space-y-1">
  <div class="font-semibold text-orange-900">Zahlen: <code>embedding_dim = Heads × head_dim</code></div>
  <div class="font-mono text-[11px] text-slate-700 space-y-0.5">
    <div><strong>rusty-mind-llm</strong> (Demo): 8 = 2 Heads × 4</div>
    <div><strong>GPT-2</strong> (klein): &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 768 = 12 Heads × 64</div>
    <div><strong>Große LLMs</strong>: &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 4.096+ = 32–96 Heads × 128</div>
  </div>
</div>

<div class="text-sm text-slate-700 pt-0.5">
  <strong>Merksatz:</strong> Innen (Heads &amp; Tokens) <strong>parallel</strong> → GPU-Tempo. Außen (<code>N×</code> Blöcke, nächste Folie) <strong>sequenziell</strong>.
</div>

</div>
<div>
  <MultiHeadParallel />
</div>
</div>

<!--
Folie 7/28 · 6:00–7:15. Grundlage: Kapitel 5 (crates/model/src/attention.rs).

Tonspur-Leitfaden:
- Warum waren Transformer 2017 („Attention Is All You Need“) der Durchbruch?
  Ältere Sprachmodelle mussten Text streng Wort für Wort lesen.
  Transformer verarbeiten im Training alle Wörter gleichzeitig als große
  Matrixrechnung — perfekt für GPUs.
- Und zusätzlich teilt Multi-Head Attention den Vektor eines Wortes in H gleich
  große Stücke (`embedding_dim % num_heads == 0`). Alle Heads laufen
  parallel, am Ende werden die Ergebnisse wieder zusammengeklebt.
- Konkrete Zahlen: Im Mini-Demo-Code 8 = 2 × 4, bei GPT-2 768 = 12 × 64, bei
  großen Modellen 32 bis 96 Heads.
- Überleitung zur nächsten Folie: Heads laufen parallel — die N Blöcke danach
  aber streng nacheinander.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 6" code="crates/model/src/layer_norm.rs · feed_forward.rs" />

# LayerNorm & Feed-Forward im Detail
<div class="text-sm text-slate-500 -mt-3 mb-1">LayerNorm hält die Zahlenwerte stabil, Feed-Forward verarbeitet die Hinweise für jedes Token einzeln.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-xs space-y-1">
  <div class="font-bold text-amber-950 text-sm">LayerNorm (vor Attention &amp; Feed-Forward)</div>
  <div>• Pro Token-Vektor: <strong>Mittelwert abziehen</strong> (um 0 zentrieren), durch <strong>Streuung teilen</strong>, mit gelernten <code>scale</code> &amp; <code>shift</code> nachjustieren.</div>
  <div>• <strong>Warum?</strong> Ohne Normierung wachsen oder schrumpfen Zahlen über viele Schichten extrem → Training wird instabil.</div>
</div>

<div class="p-2.5 rounded-lg bg-sky-50 border border-sky-200 text-xs space-y-1.5">
  <div class="font-bold text-sky-950 text-sm">Feed-Forward (jedes Token für sich)</div>
  <div><strong>Idee:</strong> Attention sammelt Hinweise (z. B. <em>„Bank“ + „Fluss“</em>). Feed-Forward verarbeitet diese Kombination <strong>pro Token</strong> zu neuen Merkmalen.</div>
  <div class="font-mono text-[11px] bg-white/80 px-2 py-1 rounded border border-sky-200 text-slate-800">
    [8] → Aufweiten (4×) → [32] → GELU → Verdichten → [8]
  </div>
  <div>• <strong>Aufweiten (<code>expand</code>):</strong> 4× mehr Arbeitsfläche (GPT-2: <code>768 → 3.072</code>) für viele Muster.</div>
  <div>• <strong>Filter (<code>GELU</code>):</strong> verstärkt passende Kombinationen, dämpft unwichtige ab.</div>
  <div>• <strong>Verdichten (<code>contract</code>):</strong> fasst das Ergebnis zurück auf die normale Vektorlänge.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="5" />
</div>
</div>

<!--
Folie 8/28 · 7:15–8:30. Grundlage: Kapitel 6 (layer_norm.rs, feed_forward.rs).

Tonspur-Leitfaden:
- LayerNorm läuft in rusty-mind-llm jeweils vor Attention und vor Feed-Forward
  (Pre-LayerNorm). Pro Token-Vektor: Mittelwert abziehen, durch Standardabweichung
  teilen, danach mit zwei gelernten Vektoren (scale, shift) wieder leicht anpassen.
- Feed-Forward läuft für jedes Token separat — kein Austausch zwischen Tokens.
  Attention sammelt Hinweise (z. B. „Bank“ + „Fluss“), Feed-Forward weitet den
  Vektor auf 4× Arbeitsfläche auf, filtert mit GELU (starke Signale durchlassen,
  unwichtige abdämpfen → „Wenn-dann“-Muster) und verdichtet zurück auf die
  normale Länge.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 6–7" code="crates/model/src/transformer_block.rs" />

# Abkürzung (+) & N× Blöcke stapeln
<div class="text-sm text-slate-500 -mt-3 mb-1">Abkürzungen (+) verhindern Vergessen und ermöglichen viele gestapelte Transformer-Blöcke.</div>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-3">

<div class="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs space-y-1.5">
  <div class="font-bold text-slate-900 text-sm">+ (Abkürzung / Residual Connection)</div>
  <div class="font-mono text-[11px] bg-white px-2 py-1 rounded border border-slate-200 text-slate-800">
    Output = Input + Schicht(Input)
  </div>
  <div>• <strong>Kein Vergessen:</strong> ursprüngliche Token-Info bleibt erhalten; die Schicht lernt nur die <em>Veränderung</em> (Delta).</div>
  <div>• <strong>Stabiles Lernen:</strong> beim Rückwärtsrechnen (Backpropagation) fließt das Fehlersignal direkt durch <code>+</code> bis in frühe Schichten.</div>
</div>

<div class="p-3 rounded-lg bg-indigo-50/70 border border-indigo-200 text-xs space-y-1">
  <div class="font-bold text-indigo-950 text-sm"><code>N×</code> Blöcke hintereinander (sequenziell)</div>
  <div>• Output von Block 1 = Input von Block 2 — jeder Block hat <strong>eigene Gewichte</strong> und verfeinert die Vektoren weiter.</div>
  <div>• <strong>Wer bestimmt <code>N</code>?</strong> Einstellung vor dem Training (<code>num_blocks</code>): <strong>1–3</strong> im Lernprojekt · <strong>12</strong> bei GPT-2 · <strong>32–96+</strong> bei großen LLMs.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="5" />
</div>
</div>

<!--
Folie 9/28 · 8:30–9:45. Grundlage: Kapitel 6 und 7 (transformer_block.rs, gpt.rs).

Tonspur-Leitfaden:
- Residual Connection (+): Nach Attention und nach Feed-Forward wird der Input
  wieder auf das Ergebnis addiert (input + attention, after_attention + ff).
  Bild für Entwickler: wie ein Diff/Delta statt alles neu zu schreiben — und
  gleichzeitig eine Autobahn für das Lernsignal im Training.
- N× Blöcke: Während Attention Heads und Tokens innerhalb eines Blocks parallel
  laufen, laufen die N Blöcke streng nacheinander (sequenziell).
- N ist ein Hyperparameter (num_blocks in GptModelConfig): mehr Schichten =
  tieferes Modell, aber mehr Speicher, Rechenzeit und Datenbedarf.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 7" code="crates/model/src/gpt.rs" />

# Ausgabeschicht: Vom Vektor zu Logits
<div class="text-sm text-slate-500 -mt-3 mb-1">Die Ausgabeschicht übersetzt den internen Token-Vektor in Rohpunkte (Logits) für jedes bekannte Vokabular-Token.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-3">

<div class="p-3 rounded-lg bg-indigo-50 border border-indigo-200 text-xs space-y-1.5">
  <div class="font-bold text-indigo-950 text-sm">Ausgabeschicht (<code>output_projection</code>, Linear)</div>
  <div>• Eine gelernte Matrix rechnet den Vektor (<code>embedding_dim</code>) auf <strong>alle <code>vocab_size</code> Tokens</strong> im Vokabular hoch.</div>
  <div>• Ergebnis: ein Zahlen-Array mit <strong>1 Rohpunkt (Logit) pro Vokabular-Eintrag</strong> (<code>Array-Index = Token-ID</code>).</div>
</div>

<div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200 text-xs space-y-1">
  <div class="font-mono text-[11px] text-slate-700">
    Vektor [8] &nbsp;→&nbsp; Linear (8 × 50.257) &nbsp;→&nbsp; Logits [50.257]
  </div>
  <div class="text-slate-600">
    Hoher Wert = passt gut als nächstes Token · tiefer Wert = passt schlecht.
  </div>
</div>

<div class="text-slate-700">
  <strong>Wichtig:</strong> Hier entsteht noch <strong>kein fertiges Wort</strong> und noch keine Auswahl — das Modell bewertet erst alle bekannten Tokens.
</div>

</div>
<div>
  <LlmArchitecture :step="6" hide-inference />
</div>
</div>

<!--
Folie 10/28 · 9:45–10:45. Grundlage: Kapitel 7 (crates/model/src/gpt.rs).

Tonspur-Leitfaden:
- Letzter fehlender Baustein im Modell: Nach N Transformer-Blöcken liegt oben
  immer noch ein interner Zahlenvektor (embedding_dim, z. B. 8 im Lernprojekt).
- Die Ausgabeschicht (output_projection, eine einfache Linear-Schicht) projiziert
  diesen Vektor auf die Größe des gesamten Vokabulars (vocab_size).
- Ergebnis: Ein Array von Rohpunkten (Logits) — genau eine Zahl pro bekanntem
  Token, verknüpft über den Array-Index = Token-ID.
- Damit ist der letzte Baustein im Modell komplett!
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 7" code="crates/model/src/gpt.rs" />

# Das komplette GPT-Modell
<div class="text-sm text-slate-500 -mt-3 mb-1">Alle drei Bausteine zusammen bilden ein komplettes GPT-Modell — konfiguriert über sechs Kennzahlen.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="space-y-2.5 text-xs">

<div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
  <div class="font-bold text-slate-900 text-sm mb-1">Wofür steht „GPT“?</div>
  <div>• <strong class="text-emerald-800">G</strong>enerative — erzeugt Text Schritt für Schritt, Token für Token.</div>
  <div>• <strong class="text-sky-800">P</strong>re-trained — Gewichte werden vorab auf viel Text trainiert.</div>
  <div>• <strong class="text-orange-800">T</strong>ransformer — genau diese Architektur rechts (<strong>Decoder-only</strong>: blickt nur zurück).</div>
</div>

<div class="p-2.5 rounded-lg bg-emerald-50/70 border border-emerald-200 space-y-1">
  <div class="font-bold text-emerald-950 text-sm">Alle 3 Bausteine im Code (<code>GptModel</code>)</div>
  <div>1. <code>gpt_embedding</code> — Token-ID + Position → Vektor</div>
  <div>2. <code>blocks</code> — <code>N×</code> Transformer-Block hintereinander</div>
  <div>3. <code>output_projection</code> — Vektor → Logits für jedes Vokabular-Token</div>
</div>

<div class="p-2.5 rounded-lg bg-amber-50 border border-amber-200 space-y-1">
  <div class="font-bold text-amber-950 text-sm">Bauplan (<code>GptModelConfig</code>) → Parameterzahl</div>
  <div class="grid grid-cols-2 gap-x-3 gap-y-0.5 text-[11px] leading-snug">
    <div><code>vocab_size</code> — Vokabulargröße</div>
    <div><code>max_context_length</code> — Sichtfenster</div>
    <div><code>embedding_dim</code> — Vektorlänge</div>
    <div><code>num_heads</code> — parallele Heads</div>
    <div><code>num_blocks</code> — Tiefe (<code>N×</code>)</div>
    <div><code>dropout</code> — gegen Auswendiglernen</div>
  </div>
  <div class="pt-1 mt-1 border-t border-amber-200/80 text-[11px] leading-snug text-amber-950">
    <strong>Parameter = alle lernbaren Zahlen</strong> in den Matrizen der 3 Bausteine (wachsen mit <code>embedding_dim²</code> × <code>num_blocks</code>):
    <div class="text-[11px] mt-0.5 flex justify-between gap-2">
      <span class="whitespace-nowrap"><strong>rusty-mind-llm</strong> (8, 1×): <strong>~0,8 Mio.</strong></span>
      <span class="whitespace-nowrap"><strong>GPT-2</strong> (768, 12×): <strong>124 Mio.</strong></span>
      <span class="whitespace-nowrap"><strong>Große LLMs</strong>: <strong>Mrd.–Bio.</strong></span>
    </div>
  </div>
</div>

</div>
<div>
  <LlmArchitecture :step="6" hide-inference highlight-model />
</div>
</div>

<!--
Folie 11/28 · 10:45–12:15. Grundlage: Kapitel 7 (crates/model/src/gpt.rs) & Kapitel 18.

Tonspur-Leitfaden:
- Jetzt Zoom-out: Der gestrichelte Rahmen rechts ist komplett — alle drei
  Bausteine sind drin, und genau das steckt hinter dem bekannten Namen GPT.
- Generative (erzeugt Text), Pre-trained (auf viel Text vortrainiert),
  Transformer (die Architektur, die wir gerade Schritt für Schritt aufgebaut
  haben — als Decoder-only-Variante mit kausaler Maske).
- Für Entwickler der Aha-Moment: In crates/model/src/gpt.rs hat GptModel genau
  drei Felder und sechs Stellschrauben in GptModelConfig.
- Zur häufigen Frage „Woher kommen Millionen/Milliarden/Billionen Parameter?“:
  Jede einzelne Zahl in den Tabellen und Matrizen der 3 Bausteine ist ein
  lernbarer Parameter (Gewicht). Schon unser winziges ch18-Modell
  (vocab 50.257, dim 8, 1 Block) hat exakt 805.016 (~0,8 Mio.) Parameter:
  402.056 Token-Embedding + 64 Positions-Embedding + 840 im Transformer-Block
  + 402.056 Ausgabeschicht. Bei GPT-2 (dim 768, 12 Blöcke, Weight Tying) sind
  es 124 Mio., bei modernen Frontier-LLMs dutzende Milliarden bis über eine
  Billion — gleiches Prinzip, nur deutlich größere Matrizen und mehr Blöcke.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 7, 16" code="crates/model/src/gpt.rs" />

# Ein nächstes Token entsteht
<div class="text-sm text-slate-500 -mt-3 mb-1">Aus Rohpunkten (Logits) werden per Softmax Wahrscheinlichkeiten — daraus wählt Decoding das nächste Token.</div>

<div class="grid grid-cols-[1.15fr_0.85fr] gap-5 items-center">
<div>

<div class="text-xs font-semibold uppercase tracking-wide text-amber-700 mb-1.5">
  Illustratives Beispiel: 5 mögliche Tokens (GPT-2-Tokenizer: 50.257)
</div>

<div class="flex flex-wrap items-center gap-1.5 text-xs mb-2.5 p-2 rounded bg-slate-50 border border-slate-200">
  <span class="text-slate-500">Eingabe:</span>
  <span class="font-semibold">„Der Hund“</span>
  <span class="text-slate-400">→</span>
  <span>Logits</span>
  <span class="text-slate-400">→</span>
  <span>Softmax</span>
  <span class="text-slate-400">→</span>
  <span class="text-slate-500">Nächstes Token:</span>
  <span class="font-bold text-emerald-700">„rennt“</span>
</div>

<div class="my-2.5 space-y-1.5 text-xs">
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2 text-[10px] font-semibold uppercase tracking-wide text-slate-400 pb-0.5 border-b border-slate-200">
    <span>ID</span>
    <span>Vokabular</span>
    <span>Logit</span>
    <span>Bewertung aller bekannten Tokens</span>
    <span class="text-right">Chance</span>
  </div>
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2">
    <span class="font-mono text-[11px] text-emerald-700">#3</span>
    <span class="font-bold text-emerald-700">rennt</span>
    <span class="text-slate-500">+2.1 Pkt</span>
    <div class="h-4 bg-slate-100 rounded overflow-hidden"><div class="h-full bg-emerald-500 rounded" style="width: 51.9%"></div></div>
    <span class="font-bold text-emerald-700 text-right">51.9%</span>
  </div>
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2">
    <span class="font-mono text-[11px] text-slate-400">#0</span>
    <span>Der</span>
    <span class="text-slate-500">+1.2 Pkt</span>
    <div class="h-4 bg-slate-100 rounded overflow-hidden"><div class="h-full bg-slate-400 rounded" style="width: 21.1%"></div></div>
    <span class="text-slate-600 text-right">21.1%</span>
  </div>
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2">
    <span class="font-mono text-[11px] text-slate-400">#2</span>
    <span>Katze</span>
    <span class="text-slate-500">+0.8 Pkt</span>
    <div class="h-4 bg-slate-100 rounded overflow-hidden"><div class="h-full bg-slate-400 rounded" style="width: 14.2%"></div></div>
    <span class="text-slate-600 text-right">14.2%</span>
  </div>
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2">
    <span class="font-mono text-[11px] text-slate-400">#4</span>
    <span>.</span>
    <span class="text-slate-500">+0.3 Pkt</span>
    <div class="h-4 bg-slate-100 rounded overflow-hidden"><div class="h-full bg-slate-400 rounded" style="width: 8.6%"></div></div>
    <span class="text-slate-600 text-right">8.6%</span>
  </div>
  <div class="grid grid-cols-[24px_72px_54px_1fr_44px] items-center gap-2">
    <span class="font-mono text-[11px] text-slate-400">#1</span>
    <span>Hund</span>
    <span class="text-slate-500">-0.4 Pkt</span>
    <div class="h-4 bg-slate-100 rounded overflow-hidden"><div class="h-full bg-slate-300 rounded" style="width: 4.3%"></div></div>
    <span class="text-slate-600 text-right">4.3%</span>
  </div>
</div>

<div class="mt-2.5 space-y-1 text-sm leading-snug text-slate-800">
  <div>• <strong>Logits:</strong> 1 Zahl pro Vokabular-Eintrag (<strong>Index = Token-ID</strong>, z. B. <code>#3</code> → „rennt“).</div>
  <div>• <strong>Softmax:</strong> rechnet Rohpunkte in <strong>Prozentanteile (Summe 100 %)</strong> um.</div>
  <div>• <strong>Token-Wahl:</strong> höchster Wert (<strong>Greedy</strong>) oder gewichtet ziehen (<strong>Sampling / Temperatur</strong>).</div>
</div>

</div>
<div>
  <LlmArchitecture :step="6" />
</div>
</div>

<!--
Folie 12/28 · 12:15–13:45. Grundlage: Kapitel 7 und 11.

Quellen: Kapitel 7 (Logits: 1.2, -0.4, 0.8, 2.1, 0.3), Kapitel 11 (künstliche
Worttabelle IDs 0–4: Der, Hund, Katze, rennt, .). Softmax bei Temperatur 1:
21.10%, 4.26%, 14.15%, 51.91%, 8.58%. Keine echten GPT-2-IDs, kein Maß für
Faktentreue.
Output-Projektion bildet die letzte Zahlenliste auf genau einen Punktwert pro
bekanntem Wort ab. Bei Greedy-Auswahl (argmax) gewinnt immer der höchste Logit —
dafür wäre Softmax rechnerisch gar nicht nötig.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 16" code="crates/training/src/sampling.rs" />

# Temperatur &amp; Sampling: Wie kreativ darf es sein?
<div class="text-sm text-slate-500 -mt-3 mb-1">Temperatur und Top-k steuern bei der Inferenz die Wortauswahl — ohne die Modellgewichte zu verändern.</div>

<div class="grid grid-cols-[1.15fr_0.85fr] gap-5 items-center">
<div class="space-y-2.5">

<TemperatureSamplingDiagram />

<div class="grid grid-cols-2 gap-2.5 text-xs leading-snug">
  <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
    <div class="font-bold text-slate-900">Greedy vs. Sampling</div>
    <div class="text-slate-700"><strong>Greedy (argmax):</strong> immer Platz 1 — reproduzierbar, neigt aber zu Schleifen. <strong>Sampling:</strong> zieht gewichtet.</div>
  </div>
  <div class="p-2.5 rounded-lg bg-amber-50 border border-amber-200 space-y-1">
    <div class="font-bold text-amber-900">Top-k / Top-p</div>
    <div class="text-slate-700">Schneiden die <strong>unwahrscheinlichen Ausreißer</strong> ab, damit hohe Temperatur keinen Unsinn zieht.</div>
  </div>
</div>

<div class="p-2 rounded bg-slate-50 border border-slate-200 text-xs text-slate-800">
  <strong>Merksatz:</strong> Niedrige Temperatur macht Antworten berechenbarer, aber <strong>nicht faktisch richtiger</strong> — Halluzinationen bleiben möglich.
</div>

</div>
<div>
  <LlmArchitecture :step="6" />
</div>
</div>

<!--
Folie 13/28 · 13:45–15:15. Grundlage: Kapitel 16 (crates/training/src/sampling.rs).
Temperatur teilt die Logits vor Softmax durch T:
- T < 1: Unterschiede werden größer → Favorit dominiert stärker.
- T = 1: normale Softmax-Verteilung (genau die Werte der Vorfolie).
- T > 1: Verteilung wird flacher → mehr Vielfalt, aber auch mehr Risiko für Unsinn.
Top-k (z. B. k=3) oder Top-p schneiden den langen Schwanz ab.
Wichtig für Entwickler & App-Manager: Das ist genau der temperature-Parameter in jeder LLM-API — reine Inferenz, keine Änderung am Modell.
-->

---

<PhaseBadge phase="inference" />
<SourceFooter chapter="Kap. 11 & 16" code="crates/training/src/generation.rs" />

# Wort anhängen — und wieder von vorn
<div class="text-sm text-slate-500 -mt-3 mb-1">Das gewählte Token wird angehängt und der gesamte Durchlauf startet neu — mit eingefrorenen Gewichten.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="text-xs font-semibold uppercase tracking-wide text-emerald-700">
  Fortsetzung des Beispiels — ein Token pro Durchlauf
</div>

<div class="p-3 rounded-lg bg-emerald-50 border border-emerald-200 space-y-2.5 text-xs">
  <div class="flex flex-wrap items-center gap-1 font-mono">
    <span class="font-sans font-bold text-slate-700 mr-1">Runde 1:</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-300">Der</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-300">Hund</span>
    <span class="text-slate-400">→</span>
    <span class="px-1.5 py-0.5 rounded bg-emerald-600 text-white font-bold">rennt</span>
    <span class="font-sans text-emerald-800 ml-1">(51.9 %)</span>
  </div>
  <div class="flex flex-wrap items-center gap-1 font-mono">
    <span class="font-sans font-bold text-slate-700 mr-1">Runde 2:</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-300">Der</span>
    <span class="px-1.5 py-0.5 rounded bg-white border border-slate-300">Hund</span>
    <span class="px-1.5 py-0.5 rounded bg-emerald-100 border border-emerald-300 text-emerald-900">rennt</span>
    <span class="text-slate-400">→</span>
    <span class="px-1.5 py-0.5 rounded bg-emerald-600 text-white font-bold">.</span>
    <span class="font-sans text-slate-600 ml-1">(neu berechnet)</span>
  </div>
  <div class="font-sans text-slate-600 pt-1 border-t border-emerald-200">
    <strong>Stopp:</strong> bei Satzende oder Maximallänge — sonst Runde 3, 4, …
  </div>
</div>

- Es nimmt **nicht Platz 2** aus Runde 1 („Der“, 21.1 %) — jede Runde berechnet für den neuen Satz **neue Punkte**.
- **Inferenz:** Anwenden mit **eingefrorenen Einstellungen** — das Modell lernt hier nichts dazu.

</div>
<div>
  <LlmArchitecture :step="7" />
</div>
</div>

<!--
Folie 14/28 · 15:15–16:15. Grundlage: Kapitel 11 und 16.

Die grüne Rückführung links in der Grafik zeigt genau diese Schleife.
Hinweis bei Rückfragen: Praktische Systeme speichern Zwischenergebnisse
(KV-Cache), damit nicht alles von Grund auf neu gerechnet werden muss (in
rusty-mind-llm bewusst noch nicht umgesetzt / noch nicht im Detail angeschaut).
Ende Teil 1 (Inferenz & Architektur) — Übergang zu Teil 2 (Training).
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 8 & 12" code="crates/training/src/step.rs" />

# Wie das Modell lernt
<div class="text-sm text-slate-500 -mt-3 mb-1">Beim Training vergleicht das Modell seine Vorhersage mit dem echten nächsten Token und korrigiert Gewichte.</div>

<div class="grid grid-cols-[1.1fr_0.9fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-3">

Übungssatz aus dem Trainingstext: **„Der Hund rennt“**

<div class="space-y-2 text-xs">
  <div class="p-2.5 rounded bg-slate-50 border border-slate-200"><strong>1. Schätzen:</strong> Eingabe „Der Hund“ → Modell vergibt Punkte.</div>
  <div class="p-2.5 rounded bg-red-50 border border-red-200"><strong>2. Fehler messen (Loss):</strong> Wie weit lag es vom Ziel <strong>„rennt“</strong> weg?</div>
  <div class="p-2.5 rounded bg-red-50 border border-red-200"><strong>3. Anpassen:</strong> Stellschrauben (Gewichte) minimal drehen → Fehler sinkt.</div>
</div>

**Training verändert das Modell. Anwenden (Inferenz) lässt es unverändert.**

</div>
<div>
  <LlmArchitecture :step="8" />
</div>
</div>

<!--
Folie 15/28 · 16:15–17:30. Grundlage: Kapitel 2, 4, 8 und 9.

Technisch: Cross-Entropy-Loss bewertet die Wahrscheinlichkeit des Zieltokens;
Gradienten zeigen die Richtung, der Optimizer führt das Gewichtsupdate aus.
„Richtig“ heißt nur: dieses Token steht im Trainingstext — andere Fortsetzungen
wären sprachlich oft genauso sinnvoll.
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 2" code="crates/training/src/dataset.rs" />

# Wie aus Text Trainingsbeispiele entstehen
<div class="text-sm text-slate-500 -mt-3 mb-1">Aus normalem Text entstehen automatisch Trainingspaare — jedes nächste Token ist selbst das Ziel.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2 text-xs">
  <div class="font-semibold text-slate-900">Self-Supervised Learning — der Text ist selbst die Lösung (kein manuelles Labeling):</div>
  <div class="text-[11px] text-slate-600">Token-Fenster: <strong class="text-slate-900">„Der Hund rennt über die“</strong> → erzeugt automatisch <strong>4 Übungsaufgaben</strong> gleichzeitig:</div>
  <div class="space-y-1 font-mono text-[11px]">
    <div class="flex items-center gap-2">
      <span class="px-2 py-0.5 rounded bg-white border border-slate-300 w-44">Der</span>
      <span class="text-slate-400">→</span>
      <span class="px-2 py-0.5 rounded bg-red-50 border border-red-200 text-red-900 font-semibold">Hund</span>
    </div>
    <div class="flex items-center gap-2">
      <span class="px-2 py-0.5 rounded bg-white border border-slate-300 w-44">Der Hund</span>
      <span class="text-slate-400">→</span>
      <span class="px-2 py-0.5 rounded bg-red-50 border border-red-200 text-red-900 font-semibold">rennt</span>
    </div>
    <div class="flex items-center gap-2">
      <span class="px-2 py-0.5 rounded bg-white border border-slate-300 w-44">Der Hund rennt</span>
      <span class="text-slate-400">→</span>
      <span class="px-2 py-0.5 rounded bg-red-50 border border-red-200 text-red-900 font-semibold">über</span>
    </div>
    <div class="flex items-center gap-2">
      <span class="px-2 py-0.5 rounded bg-white border border-slate-300 w-44">Der Hund rennt über</span>
      <span class="text-slate-400">→</span>
      <span class="px-2 py-0.5 rounded bg-red-50 border border-red-200 text-red-900 font-semibold">die</span>
    </div>
  </div>
</div>

<div class="text-xs leading-snug space-y-1.5">
  <div>• <strong>Sauber trennen (90 / 10):</strong> Nach dem Tokenizer den <strong>Token-Strom</strong> zuerst in Trainings- und Validierungs-Tokens trennen — sonst landet derselbe Satz in beiden Teilen.</div>
  <div>• <strong>Fenster (Kontextlänge):</strong> Das Modell verarbeitet nie das ganze Buch auf einmal, sondern immer kurze Ausschnitte fester Länge (z. B. 8 Tokens).</div>
  <div>• <strong>Batches:</strong> Mehrere Fenster gleichzeitig → schneller und stabilere Gewichts-Updates als bei Einzelsätzen.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="8" />
</div>
</div>

<!--
Folie 16/28 · 17:30–19:00. Grundlage: Kapitel 2 (DataLoader, crates/training/src/dataset.rs).

Tonspur-Leitfaden:
- Häufige Frage von Entwicklern: „Wer labelt denn Millionen Sätze für ein LLM?“
  Antwort: Niemand! Beim Self-Supervised Learning ist der Rohtext selbst die Lösung.
- Eingabe = Wort 1–4 („Der Hund rennt schnell“), Ziel = um 1 Wort weiter
  versetzt („Hund rennt schnell .“) → unter jedem Eingabewort steht sein Nachfolger:
  Position 0 sieht „Der“ → soll „Hund“ vorhersagen.
  Position 1 sieht „Der Hund“ → soll „rennt“ vorhersagen (dank Masked Attention).
- Wichtig für saubere Evaluation: Erst den Token-Strom aufteilen (z. B. 90/10),
  erst danach Fenster bilden, damit kein Satz halb im Training und halb in der
  Validierung landet.
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 8" code="crates/training/src/loss.rs" />

# Fehler messen: Cross-Entropy-Loss
<div class="text-sm text-slate-500 -mt-3 mb-1">Der Loss prüft nur die Wahrscheinlichkeit für das echte Zieltoken — selbstbewusst falsch wird hart bestraft.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2">

<CrossEntropyChart />

<div class="space-y-1 text-xs leading-snug">
  <div><strong>Was ist <code>p</code>?</strong> Softmax macht aus Logits Wahrscheinlichkeiten; <code>p</code> ist der Wert für genau das echte Zieltoken (z. B. <strong>„rennt“</strong>).</div>
  <div><strong>Warum <code>−ln(p)</code>?</strong> Für <code>p</code> zwischen 0 und 1 ist <code>ln(p)</code> negativ — das <strong>Minus</strong> macht daraus eine positive Fehlerzahl (<code>100 % → 0</code>).</div>
  <div><strong>Warum nicht <code>1 − p</code>?</strong> Der Logarithmus bestraft „selbstbewusst falsch“ extrem stark — und liefert beim Zufallsstart <code>≈ 10,8</code>.</div>
  <div class="text-slate-600 pt-0.5"><strong>Gesamt-Loss:</strong> Mittelwert über alle Positionen im Fenster und alle Fenster im Batch.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="8" />
</div>
</div>

<!--
Folie 17/28 · 19:00–20:30. Grundlage: Kapitel 8 (crates/training/src/loss.rs).

Tonspur-Leitfaden:
- Warum nicht einfach „richtig = 0, falsch = 1“? Weil das Modell dann nicht merkt,
  ob es knapp daneben lag (45 %) oder völlig falsch (1 %) — es gäbe keinen glatten
  Gradienten zum Lernen.
- Durch −ln(p) steigt die Strafe extrem steil, wenn das Modell beim echten Wort
  fast 0 % vergibt (selbstbewusst falsch).
- Schön für die Praxis: Bei 50.257 Vokabeln startet ein zufälliges Modell bei
  −ln(1 / 50.257) ≈ 10,82 — genau der Startwert (~11), den wir später in den
  echten Messkurven sehen!
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 8 & Exkurs Ableitungen" code="crates/training/src/step.rs" />

# Backpropagation: Wer hatte Anteil am Fehler?
<div class="text-sm text-slate-500 -mt-3 mb-1">Backpropagation rechnet eine einzelne Fehlerzahl (Loss) rückwärts auf jedes einzelne Gewicht herunter.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2.5">

<div class="space-y-2 text-xs">
  <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
    <strong class="text-slate-900">↑ Vorwärts (Forward):</strong> Tokens laufen von unten nach oben durch alle Schichten → Vorhersage → <strong>Fehlerzahl (Loss)</strong>.
  </div>
  <div class="p-2.5 rounded-lg bg-red-50 border border-red-200">
    <strong class="text-red-900">↓ Rückwärts (Backpropagation):</strong> Der Fehler wird <strong>Schicht für Schicht zurückgereicht</strong> (Kettenregel) — von der Ausgabeschicht bis zu den Embeddings.
  </div>
</div>

- **Ergebnis:** Jedes einzelne Gewicht bekommt seinen **Gradienten** (Anteil am Fehler + Richtung).
- **In der Praxis (Autodiff):** Niemand rechnet das von Hand — das Framework (`burn` / PyTorch) merkt sich die Rechenschritte und führt Backpropagation automatisch aus (`loss.backward()`).

</div>
<div>
  <LlmArchitecture :step="9" />
</div>
</div>

<!--
Folie 18/28 · 20:30–22:00. Grundlage: Kapitel 8 und Exkurs Ableitungen.

Tonspur-Leitfaden:
- Kernfrage beim Training: Am Ende kennen wir nur den Gesamtfehler (Loss).
  Woher weiß ein Gewicht ganz unten im Embedding oder in Block 1, ob es größer
  oder kleiner werden muss?
- Antwort: Backpropagation („Rückwärts-Weitergabe“). Wie eine Kette aus
  Zahnrädern: Wenn das letzte Zahnrad zu weit gedreht hat, rechnet man
  rückwärts durch die Kette (Kettenregel), welches Zahnrad wie viel Anteil
  daran hatte.
- In der Grafik rechts: Grau/Schwarz fließt vorwärts (unten → oben), Rot fließt
  rückwärts (oben → unten) bis in alle Schichten.
- Entwickler-Punkt: Dafür gibt es Autodiff-Frameworks (im Projekt: burn mit
  Autodiff-Backend) — ein einziger Aufruf loss.backward() berechnet alle
  Millionen Gradienten automatisch.
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 8 & Exkurs Ableitungen" code="crates/training/src/loss.rs" />

# Wie werden Gewichte angepasst?
<div class="text-sm text-slate-500 -mt-3 mb-1">Jedes Gewicht wandert in kleinen Schritten bergab Richtung kleinerem Fehler.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div>

<div class="text-xs font-semibold uppercase tracking-wide text-red-700 mb-1.5">
  Fehlerfunktion Loss(Gewichte) — „Bergab im Nebel“
</div>

<GradientDescentDiagram />

<div class="mt-2 space-y-1 text-sm leading-snug">
  <div><strong>1. Zufallsstart:</strong> Alle Gewichte starten mit zufälligen Zahlen (Loss ≈ 11).</div>
  <div><strong>2. Richtung (Gradient):</strong> <strong>Backpropagation</strong> liefert für jedes Gewicht die lokale Steigung.</div>
  <div><strong>3. Schritt (Optimizer = Update-Regel):</strong> <code class="text-red-800">neu = alt − Lernrate × Gradient</code> — tausendfach wiederholt.</div>
  <div class="text-xs text-slate-600 pt-0.5">Lernrate zu groß → springt übers tiefe Tal · zu klein → lernt ewig.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="9" />
</div>
</div>

<!--
Folie 19/28 · 22:00–23:30. Grundlage: Kapitel 8 und 9.

Tonspur-Leitfaden für die garantierte Rückfrage „Wie werden Gewichte berechnet /
auf welcher Funktion?“:
- Welche Funktion? Die Fehlerfunktion (Cross-Entropy-Loss) als Funktion aller
  Gewichte bei festem Übungssatz („Der Hund → rennt“).
- Man kennt die gesamte Fehlerlandschaft (Millionen Dimensionen) nicht global,
  aber weil jeder Rechenschritt im Modell differenzierbar ist, liefert
  Backpropagation (Kettenregel via Burn/Autodiff) automatisch die lokale
  Steigung (Gradient) am aktuellen Punkt.
- Bild „Bergab im Nebel“: Man sieht nicht das ganze Tal, spürt aber unter den
  Füßen, wo es bergab geht.
- Die Update-Regel heißt Optimizer: macht pro Schritt nur eine winzige
  Änderung (Lernrate): zu groß = springt übers tiefe Tal ins flachere Tal
  daneben (dauerhaft höherer Fehler), zu klein = lernt ewig.
-->

---

<PhaseBadge phase="training" />
<SourceFooter chapter="Kap. 14" code="crates/training/src/schedule.rs" />

# Warum eine feste Schrittweite nicht reicht
<div class="text-sm text-slate-500 -mt-3 mb-1">„Bergab im Nebel“ hat drei typische Praxisprobleme — moderne Optimizer lösen sie gezielt.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2">

<OptimizerProblemsDiagram />

<div class="space-y-1 text-xs leading-snug">
  <div><strong>1. Adam:</strong> Merkt sich Richtung &amp; Größenordnung → <strong>eigenes Tempo pro Gewicht</strong> statt Zickzack.</div>
  <div><strong>2. Lernraten-Plan:</strong> Erst vorsichtig hochfahren (<strong>Warmup</strong>), später absenken für Feinarbeit.</div>
  <div><strong>3. Gradient Clipping:</strong> Kappt einzelne Ausreißer-Gradienten auf eine feste Obergrenze.</div>
</div>

<div class="p-2 rounded bg-purple-50 border border-purple-200 text-xs text-purple-950">
  <strong>Merksatz:</strong> Adam + Lernraten-Plan + Clipping sind das Standard-Set moderner LLMs — stabilisieren das Training, ersetzen aber keine Daten.
</div>

</div>
<div>
  <LlmArchitecture :step="9" />
</div>
</div>

<!--
Folie 20/28 · 23:30–25:00. Grundlage: Kapitel 14 (crates/training/src/schedule.rs, crates/training/examples/ch14.rs).

Tonspur-Leitfaden:
- Feste Schrittweite behandelt jedes Gewicht gleich — manche Schichten haben
  aber viel größere Gradienten als andere → Zickzack.
- Adam (Adaptive Moment Estimation, Standard-Optimizer für Sprachmodelle) führt
  pro Gewicht zwei laufende Mittelwerte (Schwung + Größenordnung) mit →
  eigenes Tempo pro Gewicht.
- Warmup verhindert wilde Anfangssprünge bei zufälligen Gewichten; Absenkung
  (Decay) erlaubt am Ende feine Korrekturen.
- Wichtig für Ehrlichkeit (wie in Kap. 14 gezeigt): Clipping und Schedules sind
  Stabilitäts-Werkzeuge, kein automatischer Qualitätsgewinn auf Mini-Läufen.
- Brücke zu später (last/ Checkpoint): Weil Adam diesen Zustand pro Gewicht
  mitspeichert, gehört der Optimizer-Zustand in den Resume-Checkpoint.
-->

---

<PhaseBadge phase="validation" />
<SourceFooter chapter="Kap. 9 & 13" code="crates/training/src/runner.rs" />

# Lernen oder Auswendiglernen?
<div class="text-sm text-slate-500 -mt-3 mb-1">Die 10 % Validierungs-Tokens zeigen, ob das Modell echte Muster lernt oder nur auswendig paukt.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div>

<div class="p-2 px-2.5 rounded bg-cyan-50 border border-cyan-200 text-xs leading-snug mb-1">
  <strong>1 Epoche</strong> = 1× alle Trainings-Tokens durch. Bei der <strong>Validierung</strong> bleiben die Gewichte eingefroren — es wird nur der Loss gemessen.
</div>

<LossCurveChart />

<div class="text-xs leading-snug space-y-1 mt-1.5">
  <div>• <strong>Bis Epoche 16:</strong> <strong class="text-blue-700">Training</strong> &amp; <strong class="text-red-700">Validierung</strong> sinken (Start ~11,2 → 6,66) → echte Muster.</div>
  <div>• <strong>Ab Epoche 16:</strong> <strong class="text-blue-700">Training</strong> besser, <strong class="text-red-700">Validierung</strong> schlechter → <strong>Overfitting</strong>.</div>
  <div>• <strong>Folge:</strong> Stand aus <strong>Epoche 16</strong> behalten (bester Validierungs-Loss), nicht Epoche 20.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="10" />
</div>
</div>

<!--
Folie 21/28 · 25:00–26:45. Grundlage: Kapitel 9 und 13.

Alle 21 Punkte stammen direkt aus dem dokumentierten Lauf in Kapitel 13
(Lernrate 0.05):
- Epoche 0: 11.1860 / 11.1926
- Epoche 16: 6.0976 / 6.6642 (bester Validierungs-Loss)
- Epoche 20: 5.7849 / 6.7019

Fachbegriff: Overfitting. Kleiner Datensatz ist ein Warnsignal, kein allgemeiner
Beweis; für eine unabhängige Schlussbewertung bräuchte es zusätzlich unberührte
Testdaten.
-->

---

<PhaseBadge phase="validation" />
<SourceFooter chapter="Kap. 17" code="crates/training/examples/ch17.rs" />

# Gegen Overfitting: Regularisierung
<div class="text-sm text-slate-500 -mt-3 mb-1">Zwei gezielte Bremsen gegen Auswendiglernen — und ihr gemessener Effekt am Mini-Modell.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2">

<RegularizationDiagram />

<div class="p-2 rounded bg-cyan-50 border border-cyan-200 text-xs text-cyan-950">
  <strong>Merksatz:</strong> Regularisierung halbiert hier den Validierungsfehler — ersetzt aber keine ausreichenden Trainingsdaten.
</div>

</div>
<div>
  <LlmArchitecture :step="10" />
</div>
</div>

<!--
Folie 22/28 · 26:45–28:15. Grundlage: Kapitel 17 (crates/training/examples/ch17.rs).

Tonspur-Leitfaden:
- AdamW = Variante von Adam mit sauber eingebauter Gewichts-Bremse (Weight
  Decay zieht große Gewichte pro Schritt leicht Richtung Null).
- Warum steigt der Validierungs-Loss ohne Regularisierung sogar auf 28,6 (viel
  schlechter als Zufall ~11)? Weil das Modell nach Auswendiglernen bei falschen
  Tokens extrem selbstbewusst ist — und −ln(p) bestraft das gnadenlos.
- Dropout-Wichtigpunkt für Entwickler: Train-Modus vs. Eval-Modus! Im Training
  werden zufällig Werte auf 0 gesetzt; bei Validierung und Inferenz ist Dropout
  abgeschaltet, damit das Modell deterministisch und voll leistungsfähig arbeitet.
- Ehrliche Einordnung: Auch 14,6 ist noch schlechter als der Startwert (~11,1) —
  Regularisierung gewinnt Zeit, ersetzt aber nicht mehr Daten oder Early Stopping.
-->

---

<PhaseBadge phase="overview" label="Checkpoints · Speichern" />
<SourceFooter chapter="Kap. 17–18" code="crates/training/src/checkpoint.rs" />

# Checkpoints: Warum und was wir speichern
<div class="text-sm text-slate-500 -mt-3 mb-1">Training kostet Zeit und liegt sonst nur im Arbeitsspeicher — Checkpoints sichern das Ergebnis dauerhaft.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="text-sm leading-snug space-y-2">

<div class="p-2 rounded bg-slate-50 border border-slate-200 text-xs text-slate-800">
  <strong>Warum überhaupt speichern?</strong> Ohne Speicherstand sind alle gelernten Gewichte nach Programmende weg — weder <strong>Anwendung</strong> noch <strong>Weiterlernen</strong> nach einer Pause wären möglich.
</div>

<CheckpointDiagram />

<div class="p-2 rounded bg-purple-50 border border-purple-200 text-xs text-purple-950">
  <strong>Merksatz:</strong> Ohne Trennung überschreibt Overfitting den besten Stand — und ohne Adam-Zustand startet Weitertrainieren holprig neu.
</div>

</div>
<div>
  <LlmArchitecture :step="11" />
</div>
</div>

<!--
Folie 23/28 · 28:15–29:45. Grundlage: Kapitel 17 und 18.

Direkte Brücke von Folie 21 (Overfitting ab Epoche 16): Deshalb reicht ein
einziger Speicherstand nicht.
Technische Details bei Rückfragen:
- last/ speichert Modellgewichte + Optimizer-Zustand für exaktes Resume.
- best/ speichert den Stand mit bestem Validierungs-Loss.
- Kapitel 18 verbindet die gesamte Pipeline auf nur 8 Trainings- und
  2 Validierungsfenstern: vollständige Mechanik, kein Generalisierungsnachweis.
Ende Teil 2 (Training) — Übergang zu Teil 3 (Praxis, Grenzen & Ausblick).
-->

---

<PhaseBadge phase="inference" label="Praxis · Echte Inferenz" />
<SourceFooter chapter="Kap. 12 & 16" code="crates/training/src/sampling.rs" />

# Was unser kleines Modell wirklich schreibt
<div class="text-sm text-slate-500 -mt-3 mb-1">Die Pipeline funktioniert End-to-End — doch ohne Größe, Daten und Chat-Training bleiben die Texte simpel.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="space-y-2">

<div class="text-xs text-slate-600">
  Trainingstext im Projekt: englische Kurzgeschichte <strong>„The Verdict“</strong> (Edith Wharton) — ihre Anfangsworte als Prompt:
</div>

<div class="p-2.5 rounded-lg bg-slate-900 text-slate-100 border border-slate-700 text-xs space-y-1.5">
  <div class="flex items-center justify-between text-[11px] text-slate-400">
    <span>Echte Ausgabe · geladener <span class="font-mono text-emerald-300">best/</span>-Stand</span>
    <span>16 neue Tokens (Greedy)</span>
  </div>
  <div class="font-mono text-xs leading-relaxed">
    <span class="px-1.5 py-0.5 rounded bg-emerald-900/70 text-emerald-200 font-semibold">I HAD always</span><span class="text-slate-200">.</span><br />
    <span class="text-slate-200">""I to-- </span><span class="px-1 rounded bg-amber-500/25 text-amber-200">to I to I to I to I</span>
  </div>
  <div class="flex items-center gap-3 text-[10px] text-slate-400 pt-0.5">
    <span><span class="inline-block w-2 h-2 rounded-sm bg-emerald-500 mr-1"></span>Starttext (Prompt)</span>
    <span><span class="inline-block w-2 h-2 rounded-sm bg-amber-400 mr-1"></span>Wiederholungsschleife</span>
  </div>
</div>

<div class="grid grid-cols-2 gap-2 text-xs leading-snug">
  <div class="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 space-y-1">
    <div class="font-bold text-emerald-900">Was funktioniert</div>
    <div>• End-to-End: Laden → Generieren</div>
    <div>• Echte Wörter &amp; Satzzeichen statt Zufallssalat</div>
  </div>
  <div class="p-2.5 rounded-lg bg-amber-50 border border-amber-200 space-y-1">
    <div class="font-bold text-amber-900">Was für „ChatGPT“ fehlt</div>
    <div>• Größe &amp; Daten (Laptop statt Cluster)</div>
    <div>• <strong>Chat-Training:</strong> setzt nur fort, antwortet nicht</div>
  </div>
</div>

<div class="p-2 rounded bg-slate-50 border border-slate-200 text-xs text-slate-800">
  <strong>Merksatz:</strong> Temperatur &amp; Sampling steuern nur die Wortauswahl — <strong>Wissen und Sprachqualität</strong> entstehen allein durch Größe, Daten und Training.
</div>

</div>
<div>
  <LlmArchitecture :step="12" />
</div>
</div>

<!--
Folie 24/28 · 29:45–31:30. Grundlage: Kapitel 11, 12 und 16.

Quelle: Kapitel 16 („Gleicher Checkpoint, gleicher Prompt“), 16 neue Tokens mit
Greedy/argmax. Prompt „I HAD always“ stammt aus dem Trainingstext „The Verdict“
(Edith Wharton). Prompt und Fortsetzung klar trennen.
Wichtig für das Publikum: Das Ergebnis ist absichtlich ehrlich und ungeschönt.
Der Ablauf funktioniert technisch End-to-End, aber für gute Sprache fehlen
Größe und Daten.
Brücke zu Folie 13: Temperatur & Sampling ändern nur die Auswahl, nicht die
gelernte Sprachqualität.
-->

---

<PhaseBadge phase="overview" />
<SourceFooter chapter="Kap. 10–18" code="crates/model + crates/training" />

# Drei Betriebsmodi auf einen Blick
<div class="text-sm text-slate-500 -mt-3 mb-1">Dasselbe Modell läuft in drei Modi — mit klaren Regeln für Gewichte, Dropout und Speicher.</div>

<div class="grid grid-cols-[1.15fr_0.85fr] gap-5 items-center">
<div class="space-y-2.5">

<div class="rounded-lg border border-slate-200 overflow-hidden bg-white text-[11.5px]">
  <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] bg-slate-50 border-b border-slate-200 font-bold">
    <div class="px-2 py-1.5 text-slate-600">Aspekt</div>
    <div class="px-2 py-1.5 text-red-700 bg-red-50/70">Training</div>
    <div class="px-2 py-1.5 text-cyan-800 bg-cyan-50/70">Validierung</div>
    <div class="px-2 py-1.5 text-emerald-800 bg-emerald-50/70">Inferenz</div>
  </div>
  <div class="divide-y divide-slate-200">
    <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] items-center">
      <div class="px-2 py-1.5 font-semibold text-slate-800">Gewichte</div>
      <div class="px-2 py-1.5 text-red-800 font-semibold">ändern (Adam)</div>
      <div class="px-2 py-1.5 text-slate-600">fest</div>
      <div class="px-2 py-1.5 text-slate-600">fest</div>
    </div>
    <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] items-center">
      <div class="px-2 py-1.5 font-semibold text-slate-800">Backprop</div>
      <div class="px-2 py-1.5 text-red-800 font-semibold">ja (viel RAM)</div>
      <div class="px-2 py-1.5 text-slate-600">nein</div>
      <div class="px-2 py-1.5 text-slate-600">nein</div>
    </div>
    <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] items-center">
      <div class="px-2 py-1.5 font-semibold text-slate-800">Dropout</div>
      <div class="px-2 py-1.5 text-red-800 font-semibold">an (z. B. 20 %)</div>
      <div class="px-2 py-1.5 text-cyan-800 font-semibold">aus</div>
      <div class="px-2 py-1.5 text-emerald-800 font-semibold">aus</div>
    </div>
    <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] items-center">
      <div class="px-2 py-1.5 font-semibold text-slate-800">Ausgabe</div>
      <div class="px-2 py-1.5 text-slate-700">Loss messen</div>
      <div class="px-2 py-1.5 text-slate-700">Loss messen</div>
      <div class="px-2 py-1.5 text-emerald-800 font-semibold">Greedy / Sampling</div>
    </div>
    <div class="grid grid-cols-[1.05fr_1fr_0.95fr_1fr] items-center">
      <div class="px-2 py-1.5 font-semibold text-slate-800">Checkpoint</div>
      <div class="px-2 py-1.5 text-slate-700">schreibt <code>last/</code></div>
      <div class="px-2 py-1.5 text-slate-700">wählt <code>best/</code></div>
      <div class="px-2 py-1.5 text-slate-700">lädt <code>best/</code></div>
    </div>
  </div>
</div>

<div class="p-2 rounded bg-amber-50 border border-amber-200 text-xs text-amber-950">
  <strong>Typischer Praxis-Bug:</strong> Dropout bei Validierung oder Inferenz vergessen auszuschalten → dasselbe Modell liefert zufällig schlechtere Antworten.
</div>

</div>
<div>
  <LlmArchitecture :step="13" />
</div>
</div>

<!--
Folie 25/28 · 31:30–33:00. Grundlage: Kapitel 10, 14, 15, 17 und 18.

Entwickler-Spickzettel für die drei Betriebsmodi (Training, Validierung, Inferenz):
- Gleiches Modell, komplett anderes Laufzeitverhalten (Gewichte, Backprop, Dropout, Checkpoint).
- Praxis-Bug hervorheben: Dropout in Validierung/Inferenz nicht abgeschaltet →
  zufällige Ausreißer und schlechtere Ergebnisse.
- Perfekte Klammer vor dem Fazit: Kurz auf das komplette Gesamtbild rechts zeigen.
-->

---

<PhaseBadge phase="summary" />
<SourceFooter chapter="Kap. 1–18" />

# Was bleibt — und was nicht
<div class="text-sm text-slate-500 -mt-3 mb-1">Die zentrale Einordnung nach dem Blick unter die Haube — für Entwicklung und Einsatz im Alltag.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="space-y-2.5">

<div class="p-3.5 rounded-lg bg-slate-900 text-white border border-slate-700 text-sm font-semibold leading-snug">
  Ein Sprachmodell lernt Textfortsetzung. Ob seine Antworten verlässlich sind, muss man zusätzlich prüfen.
</div>

<div class="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-xs leading-snug space-y-1">
  <div class="font-bold text-emerald-900">Was bleibt</div>
  <div>• <strong>Kein Zauber:</strong> Tokens → Transformer → Wahrscheinlichkeiten → Training sind nachvollziehbare Bausteine.</div>
  <div>• <strong>Selbes Prinzip im Großen:</strong> Moderne LLMs nutzen dieselbe Basis — massiv skaliert und mit Chat-Training.</div>
</div>

<div class="p-3 rounded-lg bg-amber-50 border border-amber-200 text-xs leading-snug space-y-1">
  <div class="font-bold text-amber-900">Was ein LLM allein nicht garantiert</div>
  <div>• <strong>Niedriger Loss ≠ wahre Fakten:</strong> Plausible Fortsetzung kann inhaltlich falsch sein.</div>
  <div>• <strong>Prototyp ≠ Produktion:</strong> Verlässlicher Einsatz braucht gute Daten, unabhängige Tests und Prüfung.</div>
</div>

</div>
<div>
  <LlmArchitecture :step="13" />
</div>
</div>

<!--
Folie 26/28 · 33:00–34:15.

- Stellhebel für echte LLM-Qualität: Architektur, Datenqualität, Datenmenge und
  Rechenleistung. Das Prinzip ist identisch, aber für ein wirklich gutes LLM
  braucht es extrem viel mehr Trainingsdaten (Milliarden–Billionen Tokens statt
  einer Geschichte) und massiv mehr Rechenpower (GPU-Cluster statt Laptop).
- Aus dem Next-Token-Prinzip allein folgt weder ein Beweis für menschliches
  Denken noch der Beweis, dass komplexe Fähigkeiten unmöglich sind — unsere
  kleinen Experimente beantworten diese allgemeinen Fragen nicht.
- Für eine unabhängige Schlussbewertung wäre ein unberührter Testdatensatz nötig.
-->

---

<PhaseBadge phase="summary" />
<SourceFooter chapter="Ausblick Kap. 19–28" />

# Wie es im Buch weitergeht
<div class="text-sm text-slate-500 -mt-3 mb-1">Nach dem Basismodell (Kapitel 1–18) folgen im Buch Datenqualität, GPT-2-Import, Chat und Praxis-Einsatz.</div>

<div class="grid grid-cols-[1.12fr_0.88fr] gap-5 items-center">
<div class="space-y-2 text-xs leading-snug">
  <div class="p-2.5 rounded-lg bg-indigo-50 border border-indigo-200">
    <div class="flex items-center justify-between mb-0.5"><strong class="text-indigo-900">1. Bessere Daten &amp; Tempo</strong><span class="text-[10px] font-semibold text-indigo-700">Kap. 19–20</span></div>
    <div class="text-slate-700">Sauberere Texte, unabhängige Tests und schnellere Läufe.</div>
  </div>
  <div class="p-2.5 rounded-lg bg-purple-50 border border-purple-200">
    <div class="flex items-center justify-between mb-0.5"><strong class="text-purple-900">2. Fertiges Wissen laden</strong><span class="text-[10px] font-semibold text-purple-700">Kap. 21–22</span></div>
    <div class="text-slate-700">Echtes vortrainiertes GPT-2 direkt in unsere Architektur importieren.</div>
  </div>
  <div class="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200">
    <div class="flex items-center justify-between mb-0.5"><strong class="text-emerald-900">3. Eigener Chat</strong><span class="text-[10px] font-semibold text-emerald-700">Kap. 23–24</span></div>
    <div class="text-slate-700">Lokal im Terminal, als HTTP-API und im Browser nutzen.</div>
  </div>
  <div class="p-2.5 rounded-lg bg-amber-50 border border-amber-200">
    <div class="flex items-center justify-between mb-0.5"><strong class="text-amber-900">4. Praxis-Einsatz</strong><span class="text-[10px] font-semibold text-amber-700">Kap. 25–28</span></div>
    <div class="text-slate-700">Eigenes Wissen (RAG), Feinschliff (Fine-Tuning), Sicherheit &amp; Betrieb.</div>
  </div>
</div>
<div>
  <RoadmapArchitecture />
</div>
</div>

<!--
Folie 27/28 · 34:15–35:30.

Ausblick entspricht dem geplanten Lernpfad in NächsteKapitel.md (Kapitel 19–28,
noch nicht umgesetzt):
- Kap. 19–20: Datenqualität, unabhängiger Testdatensatz, Laufzeit/Speicher
- Kap. 21–22: GPT-2-Architekturabgleich (u. a. finale LayerNorm) & Gewichtsimport
- Kap. 23–24: Terminal-Chat, HTTP-Dienst, Web-UI
- Kap. 25–28: RAG, Fine-Tuning/Instruction-Tuning, Evaluation, Sicherheit & Betrieb
-->

---
layout: default
class: flex items-center text-left !bg-cover !bg-center
style: "background-image: url('/cover-bg.svg')"
---

<div class="max-w-xl">
  <div class="inline-block px-3 py-1 rounded-full text-xs font-bold tracking-wider uppercase bg-orange-100 text-orange-800 border border-orange-300 mb-4">
    Vielen Dank · Fragen &amp; Diskussion
  </div>

  <h1 class="!text-5xl !font-bold !text-slate-900 !leading-tight !mb-3">
    rusty-mind-llm
  </h1>

  <p class="!text-xl !text-slate-600 !font-normal !leading-snug !mt-0 !mb-6">
    Vom Text zum kleinen Sprachmodell —<br />
    wie ein LLM lernt, bewertet wird und wo seine Grenzen liegen
  </p>

  <div class="flex items-center gap-5">
    <div class="p-2 bg-white rounded-lg border border-slate-200 shadow-sm text-center shrink-0">
      <img src="/book-qr.svg" alt="QR-Code zum begleitenden Buch" class="w-24 h-24 block mx-auto" />
      <div class="text-[10px] text-slate-500 mt-1">Buch öffnen</div>
    </div>
    <div class="text-left text-sm text-slate-700 space-y-1.5">
      <div class="font-semibold text-slate-900">René Weishaupt</div>
      <div class="text-xs"><strong>Projekt &amp; Code:</strong> <code class="text-orange-700">github.com/zuegi/rusty-mind-llm</code></div>
      <div class="text-xs"><strong>Begleitendes Buch:</strong> <code class="text-orange-700">zuegi.github.io/rusty-mind-llm</code></div>
    </div>
  </div>
</div>

<!--
Folie 28/28 · 35:30–40:00 (Q&A).

Verständnisfrage und Rückfragen. Stellschrauben/Gewichte ändern (Training)
versus wachsende Wortfolge bei festem Modell (Inferenz) als zentrale
Unterscheidung aufgreifen.
Bei Detailfragen: Folie 29 (Backup: Gradientenabstieg konkret) oder
Folie 30 (Backup: Attention Head ≠ Experte / MoE).
-->

---

<PhaseBadge phase="overview" label="Backup · Q&A Mathe-Detail" />
<SourceFooter chapter="Exkurs Ableitungen" code="crates/model + crates/training" />

# Backup: Gradientenabstieg konkret

<div class="grid grid-cols-[1.08fr_0.92fr] gap-5 items-start mt-2 text-xs">
<div class="space-y-2.5">

<div class="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
  <div class="font-bold text-slate-800">Mini-Funktion (1 Gewicht <code>w</code>, Optimum bei 3)</div>
  <div>Fehler: <code>Loss(w) = (w − 3)²</code> · Ableitung: <code>Loss'(w) = 2 · (w − 3)</code></div>
  <div class="text-slate-600">Zufallsstart <strong>w = 1.0</strong> · Lernrate <strong>η = 0.2</strong></div>
</div>

<div class="p-3 rounded-lg bg-red-50 border border-red-200 space-y-1.5 font-mono">
  <div class="font-sans font-bold text-red-900">Schritt 1 (w = 1.0 → Loss = 4.00)</div>
  <div>Gradient = 2 · (1.0 − 3) = <strong>−4.0</strong></div>
  <div>w_neu = 1.0 − 0.2 · (−4.0) = <strong>1.80</strong> → Loss = <strong>1.44</strong></div>
</div>

<div class="p-3 rounded-lg bg-emerald-50 border border-emerald-200 space-y-1.5 font-mono">
  <div class="font-sans font-bold text-emerald-900">Schritt 2 (w = 1.80 → Loss = 1.44)</div>
  <div>Gradient = 2 · (1.80 − 3) = <strong>−2.4</strong></div>
  <div>w_neu = 1.80 − 0.2 · (−2.4) = <strong>2.28</strong> → Loss = <strong>0.52</strong></div>
</div>

<div class="text-slate-600">
  <strong>Gegenprobe (zu große Lernrate η = 1.2):</strong> <code>w = 1.0 → 5.80</code> → Loss steigt von <code>4.00</code> auf <strong>7.84</strong> (übers Tal gesprungen).
</div>

</div>
<div class="space-y-2.5">

<div class="p-3 rounded-lg bg-indigo-50 border border-indigo-200 space-y-1.5">
  <div class="font-bold text-indigo-900">Übertragung auf das Sprachmodell</div>
  <div>Statt 1 Gewicht <code>w</code> hat ein LLM tausende bis Milliarden Gewichte gleichzeitig.</div>
  <div>Statt <code>(w − 3)²</code> nutzt es <strong>Cross-Entropy-Loss</strong> auf der Wahrscheinlichkeit <code>p</code> des Zieltokens: <code>Loss = −ln(p)</code></div>
</div>

<div class="p-3 rounded-lg bg-white border border-slate-200 space-y-1">
  <div class="font-bold text-slate-800">Beispiele für <code>Loss = −ln(p)</code></div>
  <div>• <code>p = 90 %</code> → Loss <strong>0.11</strong> (sehr sicher & richtig)</div>
  <div>• <code>p = 52 %</code> („rennt“-Beispiel) → Loss <strong>0.66</strong></div>
  <div>• <code>p = 5 %</code> → Loss <strong>3.00</strong> (starke Korrektur nötig)</div>
</div>

<div class="p-3 rounded-lg bg-amber-50 border border-amber-200">
  <strong class="text-amber-900">Backpropagation (Kettenregel):</strong> Ein LLM verkettet viele Einzelfunktionen (<code>Linear</code>, <code>GELU</code>, <code>Softmax</code>, <code>LayerNorm</code>, <code>Loss</code>). Weil jede für sich differenzierbar ist, verknüpft <strong>Burn / Autodiff</strong> ihre Ableitungen rückwärts automatisch für jedes Gewicht.
</div>

<div class="text-slate-600 pt-0.5">
  <strong>Vertiefung im Buch (Exkurs Ableitungen):</strong><br />
  <a href="https://zuegi.github.io/rusty-mind-llm/exkurse/ableitungen.html" target="_blank" class="text-indigo-700 underline">https://zuegi.github.io/rusty-mind-llm/exkurse/ableitungen.html</a>
</div>

</div>
</div>

<!--
Folie 29 (Backup) · nicht Teil der regulären Vortragszeit.
Nur öffnen, falls im Publikum nach der konkreten mathematischen Funktion oder
einem Zahlenbeispiel zum Gradientenabstieg (Folie 19) gefragt wird.
-->

---

<PhaseBadge phase="overview" label="Backup · Q&A Architektur" />
<SourceFooter chapter="Einordnung · Dense vs. MoE" code="crates/model/src/transformer_block.rs" />

# Backup: Attention Head ≠ Experte (MoE)

<div class="grid grid-cols-2 gap-5 items-stretch mt-2 text-xs">
<div class="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-2.5">
  <div class="font-bold text-sm text-slate-900">Dense Transformer <span class="font-normal text-slate-500">(rusty-mind-llm, GPT-2)</span></div>

  <div class="p-2.5 rounded bg-orange-50 border border-orange-200 space-y-1">
    <div class="font-bold text-orange-900">1. Multi-Head Attention</div>
    <div><strong>Alle Heads</strong> rechnen bei jedem Token gleichzeitig mit (verschiedene Kontext-Blickwinkel).</div>
  </div>

  <div class="p-2.5 rounded bg-sky-50 border border-sky-200 space-y-1">
    <div class="font-bold text-sky-900">2. Ein Feed-Forward-Block</div>
    <div>Jedes Token durchläuft <strong>dasselbe</strong> Feed-Forward-Netz → <strong>100 %</strong> der Gewichte pro Token aktiv.</div>
  </div>

  <div class="text-slate-600 pt-0.5">
    <strong>Vorteil:</strong> einfach, stabil, überschaubar.<br />
    <strong>Grenze:</strong> doppeltes Wissen ≈ doppelte Rechenzeit.
  </div>
</div>

<div class="p-3.5 rounded-lg bg-violet-50/60 border border-violet-200 space-y-2.5">
  <div class="font-bold text-sm text-violet-950">Mixture of Experts / MoE <span class="font-normal text-violet-700">(z. B. Mixtral, DeepSeek)</span></div>

  <div class="p-2.5 rounded bg-orange-50 border border-orange-200 space-y-1">
    <div class="font-bold text-orange-900">1. Multi-Head Attention (unverändert)</div>
    <div>Heads sind <strong>keine</strong> Experten — Attention läuft weiterhin für alle Tokens.</div>
  </div>

  <div class="p-2.5 rounded bg-violet-100 border border-violet-300 space-y-1">
    <div class="font-bold text-violet-950">2. Router + viele Feed-Forward-„Experten“</div>
    <div>Statt 1 Block gibt es viele (z. B. 8–64) — ein <strong>Router</strong> aktiviert pro Token nur <strong>1–2 Experten</strong> (sparse).</div>
  </div>

  <div class="text-violet-900 pt-0.5">
    <strong>Vorteil:</strong> sehr viele Parameter (Wissen) bei schneller Inferenz.<br />
    <strong>Preis:</strong> hoher RAM-Bedarf &amp; komplexeres Training.
  </div>
</div>
</div>

<div class="mt-3 p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-xs text-emerald-950">
  <strong>Merksatz:</strong> <strong>Attention Heads</strong> laufen <strong>immer alle</strong> (Kontext). <strong>MoE-Experten</strong> ersetzen den Feed-Forward-Teil — ein Router wählt wenige pro Token (Rechenzeit sparen). <code>rusty-mind-llm</code> ist ein klassisches <strong>Dense</strong>-Modell.
</div>

<!--
Folie 30 (Backup) · nicht Teil der regulären Vortragszeit.
Nur öffnen, falls im Publikum nach „Mixture of Experts“ (MoE), Mixtral oder
DeepSeek gefragt wird oder Attention Heads (Folie 7) mit Experten verwechselt werden.
-->
