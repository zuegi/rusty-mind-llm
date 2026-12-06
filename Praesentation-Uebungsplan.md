# Übungsplan — Präsentation „rusty-mind-llm“

Praktischer 4-Stufen-Plan zum Einüben der 28-Folien-Präsentation (+ 2 Backup-Folien) mit `Praesentation.md` und dem Slidev-Presenter-Modus.

> **Grundregel:** Lieber **3–4 kurze Durchläufe über mehrere Tage** als ein Marathon am Vorabend. Nicht Wort für Wort auswendig lernen — Struktur, Übergänge und Zahlen verinnerlichen.

---

## Vorbereitung (einmalig)

Slidev im Presenter-Modus starten:

```bash
cd presentation
nvm use
npm run dev -- decks/llm-grundlagen/slides.md
```

- Folienansicht: `http://localhost:3030`
- Presenter-Modus (Folien + Speaker Notes + Timer): `http://localhost:3030/presenter`

---

## Stufe 1 — Laut lesen mit Stoppuhr (`Praesentation.md`)

**Ziel:** Echte Sprechzeit messen und den Text in deine eigene, natürliche Sprache bringen.

- [ ] Den gesamten Text aus `Praesentation.md` **laut und im Stehen** durchsprechen (nicht im Kopf — laut sprechen dauert ca. 25 % länger).
- [ ] Stoppuhr mitlaufen lassen und Zeit an den 3 Zeitankern notieren (Tabelle unten).
- [ ] Jeden Satz, bei dem du stolperst oder der sich fremd anfühlt, sofort in `Praesentation.md` umformulieren.
- [ ] Prüfen, wo du bewusst **Pausen** setzen willst (nach wichtigen Fragen, Diagrammen und vor dem Fazit).

---

## Stufe 2 — Nur noch Slidev Presenter-Modus

**Ziel:** Frei anhand von Folien + Speaker Notes sprechen (ohne Prosa-Skript).

- [ ] `Praesentation.md` schließen — nur noch `http://localhost:3030/presenter` verwenden.
- [ ] Kompletten Durchlauf frei sprechen, geleitet durch Folien und Stichpunkte in den Speaker Notes.
- [ ] An den **3 Zeitankern** orientieren (statt jede einzelne Folie zu stoppen):

| Zeitanker | Folie | Richtzeit | Wenn du zu langsam bist |
|---|---|---|---|
| **Ende Teil 1 (Inferenz)** | Folie 14 | **~16:15 min** | Folie 8/9 & 13 etwas knapper fassen |
| **Ende Teil 2 (Training & Validierung)** | Folie 23 | **~29:45 min** | Folie 20 (3 Probleme) & 22 kürzer zusammenfassen |
| **Ende Vortrag (vor Q&A)** | Folie 27 | **~35:30 min** | Folie 27 (Roadmap) in 45 Sek. zusammenfassen → 5 min Q&A sichern |

---

## Stufe 3 — Fokus auf die 4 kritischen Momente

**Ziel:** Die Stellen, an denen Vorträge stehen oder fallen, gezielt 2–3× separat üben.

### 1. Einstieg (Folien 1–3)
- [ ] Erste 2 Minuten komplett frei und ohne Zettel sprechen — nimmt das Lampenfieber sofort.
- [ ] Auf Folie 2 klar anmoderieren: Fußzeilen verweisen auf Buchkapitel & Rust-Code, heute zeigen wir aber bewusst keinen Code.

### 2. Die wichtigsten Übergänge
- [ ] **Folie 14 → 15:** *Inferenz zu Training* („Bis hierhin waren alle Gewichte fest — wie werden sie überhaupt gut?“)
- [ ] **Folie 18 → 19 → 20:** *Backpropagation → Optimizer (Update-Regel) → moderne Optimizer (Adam, Warmup, Clipping)*
- [ ] **Folie 21 → 22:** *Overfitting erkennen → mit Regularisierung (AdamW + Dropout) bremsen*
- [ ] **Folie 24 → 25:** *Ehrliche Mini-Modell-Ausgaben → 3 Betriebsmodi als Spickzettel*

### 3. Zahlen sauber trennen (Glaubwürdigkeit)
- [ ] **Illustrativ** klar kennzeichnen: Beispiel *„Der Hund …“* (Token-IDs, Logits, Softmax, Temperatur/Top-k).
- [ ] **Echt gemessen** aus `rusty-mind-llm`:
  - Trainings-/Validierungs-Loss: Start `~11,2` → bestes Validierungs-Optimum Epoche 16 (`6,66`), Epoche 20 (`Train 5,78` / `Val 6,70`).
  - Regularisierung (Kap. 17): `28,6` (ohne) → `20,8` (Weight Decay) → `15,8` (Dropout) → `14,6` (kombiniert).

### 4. Schluss (Folien 26–28)
- [ ] Merksatz auf Folie 26 ruhig und betont setzen: *„Ein Sprachmodell lernt Textfortsetzung. Ob seine Antworten verlässlich sind, muss man zusätzlich prüfen.“*
- [ ] Explizite Einordnung: Prinzip ist identisch, aber für ein wirklich gutes LLM braucht es extrem viel mehr Trainingsdaten (Milliarden–Billionen Tokens) und massiv mehr Rechenpower (GPU-Cluster).
- [ ] Abschlussfrage auf Folie 28 (Training vs. Inferenz) sicher stellen und kurz Stille aushalten.

---

## Stufe 4 — Generalprobe (Aufnahme + Q&A-Drill)

**Ziel:** Echte Auftrittsbedingungen simulieren — ohne Abbruch.

- [ ] **1× komplett durchsprechen ohne zu stoppen** — bei Versprechern einfach weitermachen wie vor Publikum.
- [ ] Smartphone-Audioaufnahme mitlaufen lassen und danach einmal anhören:
  - Sprechtempo (zu schnell bei komplexen Grafiken?)
  - Füllwörter („ähm“, „quasi“, „eigentlich“)
  - Betonung und Pausen
- [ ] **Backup-Folien blind anspringen üben:**
  - Folie 29: *Gradientenabstieg konkret* (Zahlenbeispiel)
  - Folie 30: *Attention Head ≠ Experte (MoE)*
- [ ] **5 typische Rückfragen** in je max. 30 Sekunden laut beantworten:
  1. *„Wie werden die Gewichte konkret berechnet — auf welcher Funktion?“* → Folie 19 + Backup 29
  2. *„Was ist der Unterschied zwischen Adam und AdamW?“* → AdamW trennt Weight Decay sauber vom Gradienten
  3. *„Warum schreibt euer Modell am Ende noch keinen sauberen Text?“* → Mini-Datensatz + Mini-Modell; Datenmenge & Rechenpower
  4. *„Warum ist jeder Attention Head kein eigener Fach-Experte?“* → Backup 30 (Multi-Head vs. MoE)
  5. *„Heißt niedriger Loss, dass das Modell nicht mehr halluziniert?“* → Nein, Loss misst Textfortsetzung, keine Faktentreue (Folie 26)

---

## Zeit-Protokoll deiner Durchläufe

| Durchlauf | Datum | Stufe | Ende Teil 1 (Folie 14) | Ende Teil 2 (Folie 23) | Ende Vortrag (Folie 27) | Notizen / Anpassungen |
|---|---|---|---|---|---|---|
| 1 | | Stufe 1 (Prosa) | | | | |
| 2 | | Stufe 2 (Presenter) | | | | |
| 3 | | Stufe 3 (Übergänge) | | | | |
| 4 | | Stufe 4 (Generalprobe) | | | | |

---

## Technik-Checkliste am Vortragstag

- [ ] Laptop am Netzteil, Benachrichtigungen / „Nicht stören“ aktiv
- [ ] Slidev läuft lokal (`nvm use && npm run dev -- decks/llm-grundlagen/slides.md`)
- [ ] Presenter-Modus auf eigenem Bildschirm, Folien auf Beamer/Monitor
- [ ] PDF-Export oder Fallback-Fenster bereit, falls nötig
- [ ] Klicker / Pfeiltasten getestet (inkl. Sprung zu Folie 29/30)
- [ ] Glas Wasser griffbereit
