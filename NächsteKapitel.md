Nach Kapitel 9 sind **Checkpoints und Textgenerierung** logisch. Sinnvolle Reihenfolge:

## Kapitel 10: Checkpoints speichern und laden

**Status: abgeschlossen und in `main` (PR #8).**

**Lernziel:** Modellzustand dauerhaft sichern.

Ablauf:

```text
Training
  → Modellgewichte + Optimizer-Zustand speichern
  → Programm beenden
  → Checkpoint laden
  → Training oder Auswertung fortsetzen
```

Wichtige Inhalte:

- Warum Modellgewichte allein nicht immer reichen
- Unterschied zwischen Modell-Checkpoint und Optimizer-Zustand
- Burn-Records zum Speichern/Laden
- Checkpoint nach jeder Epoche oder bei bestem Validierungs-Loss
- Wiederaufnahme nach Programmabbruch
- Prüfen, dass geladene Gewichte dieselben Ergebnisse liefern

**Warum zuerst?** Textgenerierung sollte auf einem gespeicherten, reproduzierbaren Modell aufbauen.

## Kapitel 11: Textgenerierung

**Status (07.11.2026): abgeschlossen und in `main`.** Kapiteltext und Demo
`crates/training/examples/ch11.rs` sind mit PR #12 integriert. Die Demo
generiert mit `argmax`, begrenzt den Kontext und kann gespeicherte Gewichte
laden. Das Training verwendet weiterhin künstliche Token-IDs; die kleine
Worttabelle ist kein GPT-2-Tokenizer.

**Lernziel:** Aus bisherigem Text neue Token vorhersagen.

Ablauf:

```text
Start-Tokenfolge
  → GPT berechnet Logits
  → letzte Position auswählen
  → nächstes Token wählen
  → Tokenfolge verlängern
  → wiederholen
```

Schritte:

1. Logits der letzten Position auswählen
2. `argmax`: wahrscheinlichstes Token wählen
3. Token an Eingabe anhängen
4. Kontextlänge begrenzen
5. Mehrfach wiederholen
6. Token-IDs wieder in Text umwandeln

Danach optional:

- Temperatur
- Top-k-Sampling
- Zufallsseed
- Unterschied zwischen deterministischer und zufälliger Generierung
- Stopp-Token

Zuerst nur `argmax`; Sampling erst als Erweiterung. So bleibt der Grundablauf verständlich.

## Kapitel 12: Echter Text und Tokenizer

**Status (07.11.2026): abgeschlossen und in `main` (PR #13).**
`book/src/kapitel/12-echter-text-und-tokenizer.md` und
`crates/training/examples/ch12.rs` verbinden den vorhandenen GPT-2-Tokenizer
mit getrennten echten Trainings- und Validierungsdaten. Die Demo verwendet
höchstens acht Trainingsfenster, zwei Validierungsfenster und drei Updates.
`crates/training/examples/ch12_full.rs` ergänzt ausdrücklich gestartete
volle Epochen (eins bis drei), Auswertung aller Fenster der getrennten
Bereiche, Speichern/Laden passender Modellgewichte und Textgenerierung.
Ein längerer Trainingslauf auf der gesamten Geschichte wurde nicht
automatisch ausgeführt. Tests verwenden dafür einen kurzen Testtext.

Kapitel 9 nutzt künstliche IDs. Kapitel 12 ergänzt:

- `data/the-verdict.txt` tokenisieren
- echtes Vokabular verwenden
- Training und Validierung mit echten Token-Daten
- Speicher- und Laufzeitgrenzen erklären
- Unterschied zwischen Lernbeispiel und brauchbarem Sprachmodell zeigen

Dieses Kapitel sollte **nach** Checkpoints und Generierung kommen: Erst Mechanik beweisen, dann echten Text einsetzen.

**Einstieg durchgeführt:** Die vorhandene Demo aus Kapitel 2 mit
`data/the-verdict.txt` wurde ausgeführt; der Weg vom Text zu Token-IDs,
verschobenen Zielen und der Logit-Form wurde gemeinsam besprochen.
`Gpt2Tokenizer` verwendet bereits GPT-2 (`r50k_base`) mit 50'257
Vokabular-Einträgen. Diese Grösse ist nicht die Anzahl Tokens im Text.
Der Token-Strom wird vor der Fensterbildung in Training und Validierung
geteilt; kein Fenster darf über diese Grenze reichen.

Der freigegebene kleine Trainingsversuch verwendet Kontextlänge acht,
Batch-Grösse zwei und höchstens drei Updates. Ein Zeitbudget von 30 Sekunden
wird zwischen Updates geprüft; laufende Updates und Auswertung dürfen
länger dauern. Das ist keine harte Prozess-Laufzeitgrenze. Das grössere
Vokabular vergrössert Embedding, Ausgabeprojektion und Logits gegenüber den
fünf IDs aus Kapitel 9. Die Demo zeigt verstrichene Trainingszeit und die
Grösse des Logit-Tensors, nicht den gesamten RAM-Bedarf. Allgemeingültige
Speicher- oder Laufzeitwerte lassen sich daraus nicht ableiten.
Ein kleines Modell mit einem einzelnen kurzen Text dient dem Lernen,
nicht als allgemein brauchbares Sprachmodell.

Der vollständige Epochenlauf hat keinen Zeitabbruch. Seine Checkpoints
enthalten nur Modellgewichte, keinen Optimizer-Zustand oder Epochenzähler.
Erneutes Training startet neu; Training-Resume ist nicht umgesetzt.
Generierung lädt die feste passende Konfiguration und decodiert GPT-2-IDs.

## Kapitel 13: Auswertung und Overfitting

**Status (10.11.2026): abgeschlossen und in `main` (PR #14).**
`book/src/kapitel/13-auswertung-und-overfitting.md` und
`crates/training/examples/ch13.rs` trainieren bis zu 20 Epochen auf echtem
Text, messen je Epoche Trainings- und Validierungs-Loss samt Perplexity
(`exp(loss)`), speichern nur bei strikt kleinerem Validierungs-Loss und
melden ein Overfitting-Warnsignal. Epoche 0 zählt als Ausgangskandidat
für den besten Checkpoint. Das Buch enthält echte Ausgaben, beide
Loss-Kurven sowie ausgewertete Vergleiche von 5/20 Epochen bei Lernrate
0,05 und 20 Epochen bei 0,02. Lernraten lassen sich über
`--learning-rate` vergleichen. In diesen Läufen war Epoche 16 bei 0,05
der beste Stand (Validierungs-Loss 6,6642, Perplexity 783,9).
Tests verwenden einen kurzen Text; die drei dokumentierten Echttext-Läufe
wurden für den Kapitelabschluss ausgeführt. Grenzen, unabhängige
Testdaten und der Übergang zu Kapitel 14 sind erklärt. Laden und
Generierung mit dem besten Checkpoint sind anhand einer echten Ausgabe
beschrieben. Der Lernpfad führt vom Trainingslauf über Auswertung und
Bestmodell-Auswahl bis zur Verwendung der gespeicherten Gewichte.
Kapitel 12 blieb unverändert. Der Abschluss wurde mit PR #14 integriert.

Behandelte Themen:

- Trainings-Loss und Validierungs-Loss visualisieren
- Perplexity aus dem Loss erklären
- Overfitting erkennen
- Epochenzahl und Lernrate vergleichen
- Bestes Modell anhand Validierungs-Loss speichern

## Kapitel 14: Bessere Optimierung

**Status (14.11.2026): abgeschlossen und in `main` (PR #15), Review durchgeführt.**
`book/src/kapitel/14-bessere-optimierung.md` erklärt SGD, Momentum, Adam,
Lernratenpläne pro Update, Warmup, Clipping-Varianten und den nötigen
Zustand für eine vollständige Trainingswiederaufnahme.
`crates/training/examples/ch14.rs` verwendet die vorhandenen Trainingsfunktionen
für fünf Vergleiche: SGD, Momentum, Adam, Adam mit Warmup/linearer Absenkung
und zusätzlich Norm-Clipping je Parametergradiententensor. Gleiche
Ausgangsgewichte, gleiche Batches und zwölf Updates je Variante machen
den begrenzten Vergleich nachvollziehbar. Alle fünf Echttext-Läufe wurden
ausgeführt; `book/src/ausgaben/ch14-vergleich.txt` enthält ihre echten
Messwerte, das Kapitel die Rust-Beispiele und deren Einordnung.
Die Demo nutzt nur acht Trainings- und zwei Validierungsfenster und
speichert keine Checkpoints. Die separate Resume-Demo folgt in Kapitel 15.

Themen:

- Adam statt SGD
- Momentum
- Lernratenänderung
- Gradient Clipping
- Warmup
- Warum Optimizer-Zustand gespeichert werden muss

Nicht vor Checkpoints behandeln. Kapitel 9 soll erst den grundlegenden Ablauf festigen.

## Kapitel 15: Training unterbrechen und fortsetzen

**Status (14.11.2026): abgeschlossen und in `main` (PR #15), Review durchgeführt.**
`crates/training/examples/ch15.rs` speichert Modell- und Adam-Zustand
als Burnpack-Records sowie Konfiguration, Token-IDs, Lernratenplan,
Seed und Update-Zähler als JSON. Neue Checkpoint-Ordner werden nicht
überschrieben; Prüfsummen prüfen die zusammengehörigen Record-Dateien.
Ein neuer Prozess setzt auch innerhalb einer Epoche beim nächsten Batch
fort. Die kleine Demo verwendet acht Echttext-Fenster und zwölf Updates,
ohne Validierung oder Bestmodell-Auswahl. `ch13` und `ch14` bleiben
eigenständige Demos ohne Resume-Modus.

Tests vergleichen alle Modellgewichte nach Unterbrechungen vor, auf und
nach der Epochengrenze exakt mit einem ununterbrochenen CPU-Lauf.
Ein neuer Adam ohne gespeicherten Zustand liefert dagegen ein anderes
nächstes Update. Zwei separate Prozessläufe auf echten Tokens zeigen
dieselben angezeigten Lernraten und Loss-Werte wie der durchgehende Lauf.
Lernratenplan und Berechnung bleiben mit Kapitel 14 gemeinsam.

## Ausblick: Vom eigenen Training zum lokalen Chatbot

**Kapitel 16 bis 18 sind umgesetzt und in `main`; Kapitel 19 bis 28 sind
geplant, noch nicht umgesetzt.**
Der Lernpfad behält die Vertiefung des eigenen Trainings bei und ergänzt
danach den Import vortrainierter Gewichte sowie einen lokal ansprechbaren
Chatbot. Ziel ist ein vollständiger, nachvollziehbarer Weg, nicht das
Versprechen guter Antworten.

## Kapitel 16: Temperatur und Sampling

**Status (15.11.2026): abgeschlossen und in `main` integriert
(Commit `523446f`).**
`book/src/kapitel/16-temperatur-und-sampling.md` und
`crates/training/examples/ch16.rs` zeigen feste Logit-Verteilungen sowie
den Vergleich von fünf Auswahlvarianten mit demselben geladenen
Checkpoint und Prompt. Der Checkpoint-Aufruf verwendet die
GPT-2-Konfiguration aus Kapitel 12/13; er startet kein Training.
Die feste Logit-Demo wurde ausgeführt; eine vom Nutzer ausgeführte
Echttext-Ausgabe mit dem Kapitel-13-Checkpoint wurde gemeinsam besprochen
und als Beispiel ins Kapitel aufgenommen. Die Ausgabe trennt Starttext
und erzeugte Fortsetzung. Der Kapiteltext erklärt Normalisierung vor
numerischen Details, zeigt den Temperaturvergleich direkt und führt
vom Kernablauf zur Validierung. Eine Vergleichsaufgabe mit Seeds 42 und 43
vertieft Auswahlverhalten und Wiederholbarkeit.
Tests prüfen Sampling-Verteilungen, Seeds, Kontextbegrenzung, Stopp-Token
und gleiche Ergebnisse nach Speichern/Laden. Tests, Clippy und Buchbuild
sind erfolgreich. Die offene Mathematik-Vertiefung bleibt separat
vorgemerkt.

Temperatur, Top-k, Top-p, Zufallsseed und Stoppbedingungen erweitern die
bisherige Generierung mit `argmax`. Gleicher Checkpoint und gleicher Prompt
machen die Verfahren vergleichbar. Sampling verändert die Auswahl und
Vielfalt der Antworten, nicht die gelernte Modellqualität.

## Kapitel 17: Regularisierung gegen Overfitting

AdamW, Weight Decay und Dropout werden anhand von Trainings- und
Validierungs-Loss untersucht. Dropout braucht einen expliziten
Trainings-/Auswertungsmodus; seine Auswirkungen auf reproduzierbares
Resume werden erklärt.

**Status (21.11.2026): abgeschlossen und in `main` (PR #18, PR #20).** Der
Modell-Block unterstützt konfigurierbares Dropout; Tests prüfen den
Trainings-/Validierungsmodus. `crates/training/examples/ch17.rs` vergleicht
vier Varianten (keine, Weight Decay, Dropout, beides) über drei Seeds, 60
Epochen und gleiche Anfangsgewichte je Seed. Das Kapitel behandelt Resume mit
Dropout nur als Hinweis; die zugehörige Resume-Demo ist in Kapitel 18
umgesetzt.

## Kapitel 18: Ein vollständiger Trainingslauf

Die Bausteine aus Kapitel 13 bis 15 und 17 zusammenführen: Adam,
Lernratenplan, Weight Decay oder Dropout, Validierung,
Bestmodell-Auswahl und Resume. Letzten Trainingsstand und besten
Validierungsstand getrennt speichern; beim Resume auch den bisherigen
Bestwert erhalten. Kapitel 16 bleibt als Inferenzthema ausserhalb dieses
Trainingslaufs.

**Status (21.11.2026): abgeschlossen und in `main` (PR #21).**
`crates/training/examples/ch18.rs` und
`book/src/kapitel/18-vollstaendiger-trainingslauf.md` kombinieren AdamW
mit Weight Decay, Lernratenplan, Dropout, Validierung am Epochenende,
Bestmodell und Resume. Ein Checkpoint-Ordner enthält `last/` (Trainingsstand)
und `best/` (bester Validierungsstand); der Bestwert wird beim Resume
wiederhergestellt. Dropout-Masken folgen aus Seed und Update-Nummer. Tests
vergleichen Gewichte und Bestmodell nach Unterbrechungen exakt mit einem
ununterbrochenen CPU-Lauf. Die Demo ist klein (zwei Validierungsfenster)
und zeigt keinen Qualitätsnachweis.

## Kapitel 19: Trainingsdaten und Datenqualität

Mehrere Dokumente, Dokumentgrenzen, Duplikate und Datenlecks behandeln.
Training, Validierung und unabhängigen Testdatensatz trennen.
Eine überprüfbare Datenversion und Trainingsposition ersetzen bei
grösseren Datensätzen die vollständige Tokenliste im Checkpoint.

## Kapitel 20: Laufzeit und Speicher verstehen

Engpässe messen, Batch- und Kontextgrösse vergleichen und Gradient
Accumulation einführen. CPU, GPU, Batching und reduzierte Präzision
vergleichen; Grenzen deterministischer Ergebnisse erläutern.
Quantisierung als Möglichkeit zur Speicher- und Laufzeitreduktion
einordnen.

## Kapitel 21: Unser Modell mit GPT-2 abgleichen

Architekturunterschiede sichtbar machen und gezielt schliessen:
finale LayerNorm, Aktivierungsfunktion, Biases, Weight Tying und
Modellkonfiguration. Das aktuelle Modell ist GPT-2-artig, aber noch
kein direkt kompatibler GPT-2-Nachbau. Noch keine fremden Gewichte laden.

## Kapitel 22: Vortrainierte GPT-2-Gewichte laden

Die kleinste GPT-2-Variante importieren: Tensoren zuordnen, Formen und
nötige Transpositionen prüfen. Tokenizer und Logits gegen eine
Referenzimplementierung vergleichen. Plausibler Text allein beweist
keinen korrekten Gewichtsimport.

## Kapitel 23: Mit dem Modell im Terminal chatten

Eine Eingabeschleife mit Rollen als Textvorlage, Gesprächsverlauf,
Kontextbudget und begrenzten Antworten bauen. Zunächst ohne
Weboberfläche bleibt das Modellverhalten sichtbar. Eigene Mini-Gewichte
und vortrainiertes GPT-2 über denselben Chatpfad vergleichen:
korrekte Mechanik gegenüber durch Vortraining erworbener Fähigkeit.

## Kapitel 24: Lokaler Modelldienst und Chatoberfläche

Inferenz hinter eine lokale HTTP-API stellen und eine einfache
Chatoberfläche anbinden. Generierung begrenzen sowie Abbruch und
Fehler behandeln; Streaming, Batching, Timeouts und Ressourcenlimits
anschliessend ergänzen. Modellformat und reproduzierbare
Inferenzkonfiguration dokumentieren.

## Kapitel 25: Retrieval-Augmented Generation

Dokumente laden, in Abschnitte teilen und relevante Abschnitte über
ein Embedding-Modell und eine lokale Vektorsuche finden. Chunking,
Overlap, Metadaten und optionales Reranking behandeln. Die Treffer werden
zusammen mit der Frage in den Prompt eingesetzt. Kontextgrenzen,
Quellenangaben, Trefferqualität, Dokumentaktualisierung und die Grenzen
von RAG werden anhand eines kleinen lokalen Beispiels erklärt.

RAG ergänzt Wissen zur Laufzeit, ohne Modellgewichte zu verändern. Es ist
deshalb vom Fine-Tuning zu unterscheiden: Neue oder geänderte Dokumente
erfordern kein erneutes Training. Dokumentinhalte sind untrusted input:
Prompt Injection aus Treffern muss begrenzt und sichtbar behandelt werden.

## Kapitel 26: Fine-Tuning und Instruction-Tuning

Vortrainierte Gewichte mit eigenen Beispielen weitertrainieren:
Datenformat, getrennte Trainings-/Validierungs-/Testdaten, Lernrate,
kleine Batches, Overfitting und Evaluation. Checkpoint-Auswahl und
frühes Beenden ergänzen. Anschliessend ein kleines
Instruction-Fine-Tuning mit festen Dialogen durchführen und
Vorher/Nachher vergleichen. Optional wird LoRA als ressourcenschonende
Alternative eingeordnet.

Fine-Tuning verändert die Modellgewichte und eignet sich für Verhalten,
Stil und Aufgabenformate. Catastrophic Forgetting und Datenqualität
begrenzen den Nutzen. Aktuelles Faktenwissen gehört dagegen eher in RAG.

## Kapitel 27: Vom Textfortsetzer zum Assistenten

RAG und Fine-Tuning über denselben Chatpfad vergleichen. Basismodell und
Instruction-/Chat-Modell unterscheiden, Halluzinationen und fehlende
zuverlässige Rollentrennung erklären. Feste Dialoge und Fragen mit
Quellen dienen als nachvollziehbare Evaluation. Datenschutz,
Lizenzierung und Prompt-Injection-Schutz werden als Grenzen des
Assistenten eingeordnet.

GPT-2 ist ein Textfortsetzungsmodell, kein trainierter Chatassistent.
Eine Chatoberfläche ändert das nicht. Abschweifende Antworten, erfundene
Rollen und unsinnige Texte sind mögliche Ergebnisse; gerade diese Grenzen
sollen nachvollziehbar werden.

## Kapitel 28: Evaluation, Sicherheit und Betrieb

Feste Testfälle, Benchmarks und Regressionstests für Logits und Antworten
einführen. Eigene Gewichte, vortrainiertes GPT-2, RAG und Fine-Tuning
anhand derselben Aufgaben vergleichen. Qualitative Bewertung darf
quantitative Messungen ergänzen, aber nicht ersetzen.

Modell-, Daten- und Konfigurationsversionen dokumentieren. Logging,
reproduzierbare Inferenz, Token- und Kostenlimits, Timeouts,
Ressourcenverbrauch und Fehlerfälle behandeln. Datenschutz,
Lizenzprüfung und der sichere Umgang mit Benutzer- und Dokumentdaten
gehören zum Betrieb, nicht erst zur späteren Weboberfläche.

## Empfohlener Lernpfad

```text
Kapitel 9  Trainingsschleife + Validierung
    ↓
Kapitel 10 Checkpoints speichern/laden
    ↓
Kapitel 11 Textgenerierung mit argmax
    ↓
Kapitel 12 Echter Text + echter Tokenizer
    ↓
Kapitel 13 Perplexity + Overfitting
    ↓
Kapitel 14 Adam und bessere Optimierung
    ↓
Kapitel 15 Training unterbrechen und fortsetzen
    ↓
Kapitel 16 Temperatur und Sampling
    ↓
Kapitel 17 Regularisierung gegen Overfitting
    ↓
Kapitel 18 Vollständiger Trainingslauf
    ↓
Kapitel 19 Trainingsdaten und Datenqualität
    ↓
Kapitel 20 Laufzeit und Speicher
    ↓
Kapitel 21 Architektur mit GPT-2 abgleichen
    ↓
Kapitel 22 Vortrainierte Gewichte importieren und prüfen
    ↓
Kapitel 23 Terminal-Chat
    ↓
Kapitel 24 Lokaler HTTP-Dienst und Chatoberfläche
    ↓
Kapitel 25 Retrieval-Augmented Generation
    ↓
Kapitel 26 Fine-Tuning und Instruction-Tuning
    ↓
Kapitel 27 Assistentenverhalten, Vergleiche und Grenzen
    ↓
Kapitel 28 Evaluation, Sicherheit und Betrieb
```

Kapitel 17 bis 20 sind keine zwingenden Voraussetzungen für den
Gewichtsimport, vertiefen aber das Verständnis des eigenen Trainings.

**Wichtig:** Modellberechnung und Parameter bleiben im `model`-Crate;
Trainingssteuerung gehört in `training`, Generierung und Chat-Anbindung
in den passenden Inference-Bereich. Dropout und der GPT-2-Abgleich
erfordern gezielte Änderungen an der Modellimplementierung.

## Offene Vertiefung: Mathematische Grundlagen

**Erinnerung:** Beim gemeinsamen Durchgehen des Buchs prüfen, ob die
Mathematik hinter unserer Implementierung nachvollziehbar erklärt ist.
Funktionierender Code oder die Beschreibung einer Burn-API allein
ersetzen diese Erklärung nicht. Fehlende Grundlagen als offene Exkurse
festhalten und am passenden Kapitel ergänzen, nicht gesammelt erst am
Buchende.

Je Baustein prüfen:

- Welche mathematische Operation führt unser Code aus?
- Sind Begriffe, Symbole, Tensorformen und Voraussetzungen erklärt?
- Können wir die Berechnung mit kleinen Zahlen von Hand nachvollziehen?
- Wird deutlich, warum die Operation gebraucht wird und wie sie das
  Modell oder Training beeinflusst?
- Gibt es bereits einen passenden Exkurs, der verlinkt oder erweitert
  werden kann, statt denselben Inhalt erneut zu erklären?

Ein Exkurs soll vom konkreten Zahlenbeispiel über die mathematische
Beschreibung zu unserem Rust-/Burn-Code führen. Dabei auch Annahmen
und numerische Grenzen erklären. Wenn beim Lesen eine dieser
Verbindungen fehlt, die Lücke ausdrücklich notieren; mathematisches
Vorwissen nicht stillschweigend voraussetzen.

Zu prüfende Grundlagen sind Vektoren und Matrixoperationen,
Ableitungen und Kettenregel, Wahrscheinlichkeitsverteilungen,
Mittelwert und Varianz, Cross-Entropy und Perplexity, Optimierung
sowie numerische Stabilität. Vorhandene Exkurse, etwa zu Ableitungen
und Attention-Skalierung, zuerst berücksichtigen.

**Konkreter Prüfpunkt: Optimizer in Kapitel 14 und 15.**
Beim bisherigen Lesen entstand der Eindruck, dass die mathematische
Herleitung hinter SGD, Momentum und Adam zu kurz kommt. Prüfen, ob
ein Exkurs fehlt: Gradientenrichtung und Lernrate, ein von Hand
berechnetes SGD-Update, gespeicherter Verlauf bei Momentum sowie
erste und zweite Momente, Bias-Korrektur und stabilisierendes Epsilon
bei Adam. Mehrere kleine Updates sollen zeigen, wie sich die Verfahren
unterscheiden und warum Adams Zustand beim Resume erhalten bleiben muss.
Diese vermutete Lücke anhand des vorhandenen Kapiteltexts prüfen,
bevor neue Inhalte ergänzt werden.