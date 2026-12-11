# Vortragsskript: rusty-mind-llm — Vom Text zum kleinen Sprachmodell

## Rahmen & Übungshinweise

- **Folien:** `presentation/decks/llm-grundlagen/slides.md` (28 Hauptfolien + 2 Backup-Folien)
- **Zielgruppe:** Kotlin-/Angular-Entwickler und Application Managers ohne LLM-Vorkenntnisse
- **Grundlage:** Lernprojekt `rusty-mind-llm` in Rust mit Burn, Buch Kapitel 1–18
- **Richtzeit:** ca. 35 Minuten Vortrag + 5 Minuten Q&A (bei ruhigem Sprechtempo von ~120–130 Wörtern/Minute)
- **Aufbau:**
  - **Teil 1 · Inferenz & Architektur** (Folien 2–14 · `0:00–16:15`)
  - **Teil 2 · Training & Validierung** (Folien 15–23 · `16:15–29:45`)
  - **Teil 3 · Praxis, Grenzen & Ausblick** (Folien 24–28 · `29:45–40:00`)
  - **Backup für Q&A** (Folien 29–30)

> **Übungstipp:** Beim Üben laut mit Stoppuhr lesen. Die kursiven Hinweise in Klammern sind Regieanweisungen (Pausen, Blick auf die Grafik) und werden nicht mitgesprochen.

---

## Folie 1/28 — Startfolie: rusty-mind-llm (vor dem Start)

*(Folie läuft bereits, während das Publikum ankommt. Kurz ankommen, Blickkontakt aufnehmen.)*

Herzlich willkommen! Schön, dass ihr da seid.

Alles begann mit dem Buch "Large Language Models selbst programmieren" von Sebastian Raschka. Für die Sommerferien habe ich mir diese Lektüre gekauft und teilweise gelesen. Teilweise - weil ich mich mit dem Python Code nicht anfreunden konnte und dachte, dass ich das doch in Kotlin nachbauen könnte.
Tja, das war eine der besten und doch dümmsten Ideen überhaupt. Im Kotlin und Java Universum gibt es nämlich einfach keine aktuellen Libraries, vergleichbar mit PyTorch oder Burn,  die  das Erstellen eines LLM unterstützen. Und deshalb musste ich vieles selber nachbauen, was zwar konzeptionell für das Verständnis geholfen hat und das war die gute Idee, aber sehr langsam in der Ausführung und Entwicklung war  und zudem sehr fehleranfällig.
Und weil sich aber dadurch meine Freude an Python trotzdem nicht verbesserte entschied ich mich das ganze in Rust zum machen.

In den nächsten rund 35 Minuten schauen wir gemeinsam unter die Haube eines Sprachmodells — ganz ohne Vorwissen, ohne komplizierte Mathematik und ohne Zauberei. Die Grundlage ist mein kleines Lernprojekt **rusty-mind-llm**, in dem ich ein eigenes Sprachmodell von Grund auf in Rust mit dem Framework Burn gebaut und in einem begleitenden deutschen Buch dokumentiert habe.

Wir schauen uns heute an, wie aus einfachem Text ein kleines Sprachmodell entsteht, wie es lernt, wie wir messen können, ob es wirklich lernt — und ganz genauso ehrlich: wo seine Grenzen liegen.

---

## Folie 2/28 — Was dich heute erwartet (0:00–0:45)

Damit ihr immer wisst, wo wir gerade stehen, ist der Vortrag in drei klare Teile gegliedert — und die Farben dieser drei Blöcke findet ihr oben rechts im kleinen Badge auf jeder Folie wieder.

Im **ersten Teil**, grün markiert, geht es um die **Inferenz**, also das laufende Modell: Wie kommt Text überhaupt in ein Modell hinein, was passiert im berühmten Transformer-Block, und wie entsteht am Ende Wort für Wort eine Fortsetzung?

Im **zweiten Teil**, rot markiert, schauen wir uns **Training und Validierung** an: Woher weiß das Modell, was es lernen soll, wie misst es seine Fehler, wie werden die Gewichte angepasst — und wie merken wir, ob es wirklich Muster lernt oder nur auswendig paukt?

Und im **dritten Teil**, blau markiert, holen wir alles in die **Praxis**: Wir sehen die echte, ungeschönte Ausgabe unseres Mini-Modells, nehmen einen Entwickler-Spickzettel für die drei Betriebsmodi mit und ordnen ein, was ein Sprachmodell leisten kann — und was eben nicht.

Und noch ein kurzer Orientierungshinweis nach links unten in die Fußzeile: Diese Präsentation basiert direkt auf meinem Open-Source-Lernprojekt **rusty-mind-llm** — bestehend aus einem deutschen Online-Buch und dem dazugehörigen lauffähigen Rust-Code. **Code schauen wir uns heute allerdings bewusst keinen an** — es geht rein ums Verstehen der Konzepte. Deshalb steht auf jeder Folie links unten nur der Verweis auf das passende Buchkapitel und die konkrete Datei im Repository: Wer später etwas im Detail nachlesen oder selbst ausführen möchte, findet jede Folie eins zu eins im Buch und im Code wieder. Die QR-Codes dazu gibt es am Schluss.

Das Ziel für heute steht unten im dunklen Balken: Nach diesem Vortrag wisst ihr, was in einem LLM wirklich passiert — und was nicht.

---

## Folie 3/28 — Vom Text zum kleinen Sprachmodell (0:45–2:00)

Jetzt aber direkt rein ins Thema. Stellt euch vor, wir geben einem Sprachmodell nur zwei Wörter: **„Der Hund …“**.

*(Kurze Pause — 2 bis 3 Antworten aus dem Publikum abwarten, z. B. „bellt“, „rennt“, „schläft“.)*

Genau: „bellt“, „rennt“, „schläft“ — es gibt viele sinnvolle Fortsetzungen. Und genau das ist die Grundidee eines Sprachmodells. Es schlägt keine fertigen Sätze aus einer riesigen Datenbank nach. Stattdessen schätzt es in jedem einzelnen Schritt neu, welches nächste Wort — genauer gesagt: welches nächste Token — am wahrscheinlichsten folgt.

Rechts seht ihr unsere Architektur-Grafik. Die ganze Präsentation wird sich an dieser Grafik ausrichten. Noch ist das Sprachmodell eine gestrichelte Blackbox: Unten geht „Der Hund …“ rein, oben kommt „… rennt“ heraus. In den nächsten Minuten öffnen wir diese Blackbox Stück für Stück.

---

## Folie 4/28 — Text in Token und Nummern (2:00–3:15)

Der allererste Schritt passiert übrigens noch **außerhalb** des eigentlichen Sprachmodells — ihr seht es rechts ganz unten am grauen Block: dem **Tokenizer**.

Computer können mit Buchstaben direkt nichts anfangen, sie können nur rechnen. Deshalb zerlegt der Tokenizer unseren Eingabetext zuerst in kleine Textstücke, sogenannte **Tokens**. Ein Token kann ein ganzes Wort sein, ein Wortteil oder auch ein einzelnes Satzzeichen.

Anschließend bekommt jedes Token eine eindeutige Nummer — seine **Token-ID**. In unserem durchgängigen Beispiel wird aus „Der Hund“ also die Zahlenfolge `0` und `1`. Diese beiden IDs gehören zu einer winzigen künstlichen Beispieltabelle mit fünf Wörtern, die wir gleich noch wiedersehen. Der echte GPT-2-Tokenizer, den wir im Projekt verwenden, kennt dagegen **50.257** verschiedene Tokens.

Wichtig zum Mitnehmen: Eine Token-ID ist erst einmal nur eine Artikelnummer. Dass „Hund“ die 1 hat und „Der“ die 0, sagt noch überhaupt nichts über Bedeutung oder Ähnlichkeit aus — und Tokenizer und Sprachmodell sind zwei sauber getrennte Bausteine.

---

## Folie 5/28 — Jedes Token wird zum Vektor (3:15–4:30)

Jetzt betreten wir zum ersten Mal das eigentliche Modell — in der Grafik rechts der rosa Block **Token-Embedding** plus **Positions-Embedding**.

Mit einer einzelnen Artikelnummer wie `0` oder `1` kann ein neuronales Netz schlecht rechnen. Deshalb schlägt das Modell zu jeder Token-ID eine ganze Liste von Kommazahlen nach — einen sogenannten **Embedding-Vektor**. Für „Der“ entsteht also ein Zahlenvektor, für „Hund“ ein anderer. Die Zahlen auf der Folie sind reine Platzhalter zur Anschauung.

Dazu kommt aber noch ein zweites Problem: „Hund beißt Katze“ bedeutet etwas ganz anderes als „Katze beißt Hund“ — obwohl es exakt dieselben Wörter sind. Deshalb addiert das Modell zu jedem Token-Vektor noch einen **Positions-Vektor** für Position 1, Position 2 und so weiter.

Ein ganz wichtiger Punkt, der oft missverstanden wird: Diese Vektoren sind kein vorab handgepflegter „Bedeutungscode“. Zu Beginn des Trainings stehen dort reine Zufallszahlen. Erst durch das Training verschiebt das Modell diese Zahlen so, dass ähnliche oder zusammengehörige Wörter ähnliche Muster bekommen. Und im Projekt sind beide Tabellen — Token- wie Positions-Embeddings — komplett lernbar.

---

## Folie 6/28 — Masked Attention: Wer gehört zu wem? (4:30–6:00)

Bisher hat jedes Token seinen eigenen Vektor — aber es weiß noch überhaupt nichts von den anderen Wörtern im Satz. Genau das ändert jetzt der berühmteste Baustein moderner Sprachmodelle:  **Attention**.

Schaut euch zur Anschauung das Beispiel links an: „Die Katze sieht den Hund — **er** …“. Das Wort „er“ allein sagt fast nichts. Erst wenn das Modell auf die Wörter davor zurückblickt, wird klar: Grammatikalisch passt „er“ zu „Hund“, nicht zu „Katze“.

Genau das macht Attention: Jedes Token berechnet Gewichtungen zu früheren Tokens im Satz und mischt deren Informationen gezielt in seinen eigenen Vektor hinein. So reichert sich der Vektor von „er“ mit dem Kontext „Hund“ an.

Und warum steht da **Masked**? Weil das Modell beim Vorhersagen des nächsten Wortes niemals nach rechts in die Zukunft spicken darf. Alles rechts vom aktuellen Token wird durch eine Maske abgedeckt. Das Modell sieht immer nur die Vergangenheit bis zur aktuellen Position.

---

## Folie 7/28 — Multi-Head Attention: Warum parallel? (6:00–7:15)

Jetzt seht ihr im Diagramm nicht nur Attention, sondern **Multi-Head Attention**. Warum mehrere „Köpfe“ — und warum waren Transformer 2017 mit dem berühmten Paper *„Attention Is All You Need“* überhaupt so ein Durchbruch?

Ältere Sprachmodelle mussten einen Satz streng Wort für Wort nacheinander lesen. Das war auf Grafikkarten furchtbar langsam. Ein Transformer dagegen verarbeitet im Training **alle Tokens eines Fensters gleichzeitig** als eine große Matrixrechnung, also rechnen mit Vektoren — genau das, wofür GPUs gebaut sind.

Und zusätzlich teilt Multi-Head Attention den Vektor jedes Tokens in mehrere gleich große Stücke auf — zum Beispiel in 2, 12 oder 96 **Heads**. Die Vektorlänge muss ohne Rest durch die Anzahl Heads teilbar sein (`embedding_dim % num_heads == 0`) — wie in der orangen Box links: In unserem Mini-Modell teilen wir Länge 8 in 2 Heads à 4 Zahlen, bei GPT-2 sind es 768 geteilt in 12 Heads à 64.

Alle Heads rechnen gleichzeitig, können unterschiedliche Muster im Kontext beachten — allerdings ohne fest einprogrammierte Rollen — und am Ende werden ihre Ergebnisse einfach wieder nebeneinander zusammengeklebt.

---

## Folie 8/28 — LayerNorm & Feed-Forward im Detail (7:15–8:30)

Schauen wir noch kurz auf die zwei weiteren Bausteine innerhalb eines Transformer-Blocks rechts in der Grafik: die gelbe **LayerNorm** und das blaue **Feed-Forward-Netz**.

Zuerst **LayerNorm**: Wenn Zahlen durch viele Rechenschichten laufen, können sie irgendwann explodieren oder winzig klein werden. LayerNorm hält sie stabil. Für jeden einzelnen Token-Vektor zieht sie den Mittelwert ab, teilt durch die Streuung und skaliert das Ergebnis anschließend mit zwei gelernten Parametern wieder leicht nach. In `rusty-mind-llm` steht LayerNorm jeweils **vor** Attention und **vor** Feed-Forward — das nennt man Pre-LayerNorm und macht das Training deutlich ruhiger.

Danach folgt das **Feed-Forward-Netz**. Während Attention Hinweise *zwischen* den Tokens sammelt — zum Beispiel, dass „Bank“ im selben Satz wie „Fluss“ steht — verarbeitet Feed-Forward diese Hinweise für jedes Token **einzeln** weiter.

Dafür weitet es den Vektor kurz auf die vierfache Arbeitsfläche auf, schickt ihn durch einen feinen Filter namens **GELU** und verdichtet das Ergebnis wieder auf die normale Länge. Dieser Filter verstärkt passende Signale und dämpft unwichtige ab — genau dadurch kann das Modell echte „Wenn-dann“-Muster bilden, etwa: *„Bank“ zusammen mit „Fluss“ meint eher ein Flussufer als ein Geldinstitut.*

---

## Folie 9/28 — Abkürzung (+) & N× Blöcke stapeln (8:30–9:45)

Jetzt fehlen in unserem Transformer-Block noch zwei Details, die man auf der Grafik rechts sofort erkennt: die kleinen **Plus-Kreise** mit dem geschwungenen Pfeil drumherum und das **N×** am Rahmen.

Diese beiden Plus-Kreise mit dem geschwungenen Pfeil außen herum sind die sogenannten **Residual Connections** — ich nenne sie gern die Abkürzungen. (Das Plus ganz unten im Embedding ohne Pfeil ist dagegen nur die normale Addition von Token- und Positions-Vektor.) Statt das Ergebnis von Attention oder Feed-Forward einfach zu übernehmen, addiert das Modell hier den ursprünglichen Input wieder drauf: `Output = Input + Schicht(Input)`. 
Die Schicht muss nicht das ganze Dokument neu schreiben, sondern liefert nur ein **Diff** — eine gezielte Korrektur. Das verhindert, dass Informationen verloren gehen, und baut gleichzeitig eine Autobahn für das Lernsignal im Training.

Und weil das so stabil funktioniert, kann man diesen gesamten Transformer-Block **N-mal** übereinander stapeln. Wichtig für den Kontrast zu vorhin: Innerhalb eines Blocks laufen Heads und Tokens parallel — die **N Blöcke** selbst aber laufen streng **nacheinander**. Jeder Block verfeinert das Ergebnis des vorherigen. Wie groß `N` ist, ist ein Hyperparameter: mehr Blöcke bedeuten ein tieferes Modell, aber eben auch mehr Speicher, Rechenzeit und Datenbedarf.

---

## Folie 10/28 — Ausgabeschicht: Vom Vektor zu Logits (9:45–10:45)

Nach dem letzten Transformer-Block liegt ganz oben im Modell immer noch ein interner Zahlenvektor für unser aktuelles Token — in unserem kleinen Lernprojekt zum Beispiel ein Vektor mit acht Zahlen. Damit können wir noch kein Wort ausgeben.

Genau dafür gibt es den letzten Baustein im Modellkern, rechts oben in Violett: die **Ausgabeschicht**. Sie ist das Gegenstück zum Embedding unten — aber kein bloßes Nachschlagen: Unten haben wir zu einem Wort seinen Steckbrief nachgeschlagen; oben vergleicht eine gelernte Matrix unseren aktuellen Kontext-Vektor mit den Profilen **aller** Wörter im Vokabular gleichzeitig — in unserem Beispiel mit 5 Wörtern, bei GPT-2 mit 50.257. Je besser ein Wort passt, desto höher seine Punktzahl.

Das Ergebnis ist eine Liste von Rohpunkten, sogenannten **Logits**: genau eine Zahl pro bekanntem Token, und der Array-Index entspricht wieder der Token-ID.

Wichtig dabei: An dieser Stelle entsteht noch kein fertiges Wort und auch noch keine Auswahl. Das Modell hat erst einmal jedes bekannte Token im Vokabular mit einem Rohpunkt bewertet. Und damit ist der letzte fehlende Baustein im Modellkern komplett.

---

## Folie 11/28 — Das komplette GPT-Modell (10:45–12:15)

Zoomen wir einmal kurz raus — denn der gestrichelte Rahmen rechts ist jetzt vollständig gefüllt. Und genau das, was ihr dort seht, verbirgt sich hinter dem bekannten Kürzel **GPT**:

- **G** wie *Generative* — es erzeugt Text Schritt für Schritt, ein Token nach dem anderen.
- **P** wie *Pre-trained* — die Gewichte werden vorab auf großen Textmengen trainiert.
- **T** wie *Transformer* — exakt diese Architektur rechts, als Decoder-only-Variante mit kausaler Maske.

Und das ist oft der größte Aha-Moment: Das komplette Sprachmodell besteht im Kern aus genau **drei Bausteinen** — dem Embedding, einer Reihe von N Transformer-Blöcken und der Ausgabeschicht — gesteuert über gerade einmal **sechs Konfigurationswerte**.

Und damit löst sich auch die häufige Frage: „Woher kommen eigentlich Milliarden oder sogar Billionen Parameter?“ Ein Parameter ist schlicht jede einzelne lernbare Zahl in den Tabellen und Matrizen dieser drei Bausteine. Schon unser winziges Modell aus Kapitel 18 mit Vektorlänge 8 und nur einem einzigen Block hat wegen der 50.257 Vokabeln rund **0,8 Millionen** Parameter. GPT-2 mit Vektorlänge 768 und 12 Blöcken kommt auf **124 Millionen**, und moderne große Modelle auf Milliarden bis Billionen. Das Bauprinzip bleibt dabei im Kern dasselbe.

---

## Folie 12/28 — Ein nächstes Token entsteht (12:15–13:45)

Jetzt verlassen wir den Modellkern nach oben und kommen zum grünen Block **Decoding / Token-Wahl**. Wie wird aus diesen abstrakten Rohpunkten nun endlich ein echtes Wort?

Schauen wir auf unser illustratives Beispiel links mit fünf möglichen Tokens — bewusst als Anschauungsbeispiel mit künstlichen IDs `#0` bis `#4`, nicht als echte Messung. Unsere Eingabe ist „Der Hund“. Die Ausgabeschicht liefert fünf Logits: `+2,1` Punkte für „rennt“, `+1,2` für „Der“, `+0,8` für „Katze“, `+0,3` für den Punkt und `-0,4` für „Hund“. Logits dürfen also auch negativ sein.

Um daraus verständliche Prozentwerte zu machen, schicken wir diese Rohpunkte durch die Funktion **Softmax**. Softmax wandelt beliebige Punktzahlen in positive Wahrscheinlichkeiten um, die zusammen genau **100 %** ergeben. In unserem Beispiel landet „rennt“ bei **51,9 %**, „Der“ bei 21,1 %, „Katze“ bei 14,2 % und so weiter.

Jetzt muss nur noch eine Auswahl getroffen werden — und dafür gibt es zwei Wege: Entweder wir nehmen stur immer das Wort mit dem höchsten Wert, hier also „rennt“ — das heißt **Greedy** und liefert immer dasselbe Ergebnis. Oder wir würfeln gewichtet nach diesen Prozenten: „rennt“ gewinnt am häufigsten, aber auch „Der“ oder „Katze“ haben eine Chance — das nennt man **Sampling**.

---

## Folie 13/28 — Temperatur & Sampling: Wie kreativ darf es sein? (13:45–15:15)

Und genau an dieser Stelle begegnet euch ein Parameter, den fast jeder aus einer LLM-API kennt: die **Temperatur**.

Schaut auf die drei Karten links. Sie basieren auf exakt denselben Logits für „Der Hund …“ wie eben. Vor Softmax teilen wir die Logits schlicht durch eine Zahl `T` — die Temperatur.

In der Mitte, bei **T = 1,0**, sehen wir die normale Softmax-Verteilung mit 51,9 % für „rennt“. Drehen wir die Temperatur herunter auf **T = 0,5** links, werden die Unterschiede zwischen den Logits verstärkt: „rennt“ springt von 51,9 % auf **78,5 %**, der Favorit dominiert stark. Drehen wir sie dagegen hoch auf **T = 1,5** rechts, wird die Verteilung deutlich flacher: „rennt“ fällt auf 40,7 %, und auch hintere Kandidaten bekommen plötzlich echte Chancen.

Wichtig: Die Rangfolge ändert sich dabei nie — Temperatur verändert nur die Schärfe. Weil eine hohe Temperatur aber auch unsinnige Ausreißer wahrscheinlicher macht, kombiniert man Sampling in der Praxis mit **Top-k** oder **Top-p**: **Top-k** begrenzt auf eine feste Anzahl Top-Kandidaten — im rechten Diagramm schneidet die rote Linie `Top-k = 3` einfach alles ab Platz 4 weg. **Top-p** macht dasselbe flexibel über Prozent: `Top-p = 0,9` nimmt so viele Top-Wörter in den Lostopf, bis sie zusammen 90 % erreichen — der Rest fliegt raus.

Und nehmt unbedingt diesen Merksatz für den Alltag mit: Eine niedrige Temperatur macht Antworten berechenbarer, aber **nicht faktisch richtiger**. Halluzinationen verschwinden durch `temperature = 0` nicht — denn Temperatur ändert kein einziges Modellgewicht, sie steuert nur die Wortauswahl.

---

## Folie 14/28 — Wort anhängen — und wieder von vorn (15:15–16:15)

Wie entsteht aus einem einzelnen gewählten Token nun ein ganzer Satz? Ganz unspektakulär — über eine Schleife.

In Runde 1 ging „Der Hund“ hinein, das Modell wählte „rennt“. Jetzt hängen wir „rennt“ einfach hinten an die Eingabe an. In Runde 2 ist der neue Kontext also „Der Hund rennt“, und das Ganze läuft noch einmal von unten nach oben durch — bis das Modell zum Beispiel einen Punkt, ein spezielles Stopp-Token oder die maximale Länge erreicht.

Rechts seht ihr diese Schleife als grünen Pfeil, der von oben zurück zum Eingang führt. Und ganz wichtig: Bei jedem Durchlauf bleiben sämtliche Modellgewichte komplett **eingefroren**. Das Modell lernt hier nichts dazu. Genau dieses reine Anwenden mit festen Gewichten nennt man **Inferenz**.

*(Bei Rückfragen im Kopf behalten: Große Systeme nutzen wohl einen KV-Cache, um nicht alles komplett neu zu rechnen — habe ich mir im Projekt aber selbst noch nicht im Detail angeschaut; das Prinzip bleibt dasselbe.)*

Damit haben wir **Teil 1** geschafft: Wir verstehen, wie ein fertiges Modell Text erzeugt. Jetzt kommt die entscheidende Frage für **Teil 2**: Woher kommen eigentlich die guten Zahlen in diesen Millionen Gewichten?

---

## Folie 15/28 — Wie das Modell lernt (16:15–17:30)

Willkommen im roten Bereich: **Training**.

Stellt euch vor, wir haben im Trainingstext den Satz **„Der Hund rennt“**. Beim Training drehen wir die Perspektive um und nutzen den Text in vier einfachen Schritten:

1. **Schätzen:** Wir geben „Der Hund“ hinein — das Modell berechnet seine Logits, genau wie eben.
2. **Fehler messen:** Jetzt kennen wir aber das echte nächste Wort aus dem Text, nämlich „rennt“. Wir messen mit einer Fehlerzahl — dem **Loss** —, wie weit das Modell danebenlag.
3. **Ursache finden:** Wir rechnen rückwärts durch das Modell aus, welche Gewichte zu diesem Fehler beigetragen haben.
4. **Anpassen:** Und schließlich dreht der Optimizer jedes Gewicht um einen winzigen Schritt in die bessere Richtung.

Rechts in der Grafik taucht dafür jetzt der rote Trainingszweig außerhalb des Modellkerns auf. Und ein wichtiges Missverständnis räumen wir gleich aus: „Richtig“ bedeutet hier nur „genau dieses Wort steht im Trainingstext“. Andere Fortsetzungen wie „bellt“ wären sprachlich genauso gut gewesen — über Millionen Beispiele mittelt sich das aber zu sinnvollen Wahrscheinlichkeiten aus.

---

## Folie 16/28 — Wie aus Text Trainingsbeispiele entstehen (17:30–19:00)

Eine Frage, die Entwickler fast immer sofort stellen: „Moment mal — wer labelt denn bitteschön Milliarden von Sätzen für so ein Sprachmodell?“

Die geniale Antwort: **Niemand.** Das Prinzip heißt **Self-Supervised Learning** — der ganz normale Rohtext ist selbst die Lösung.

Schaut auf das Beispiel links mit dem Satz „Der Hund rennt schnell .“. Wir nehmen die ersten vier Wörter als **Eingabe** („Der Hund rennt schnell“) und als **Ziel** denselben Ausschnitt, einfach um **ein Wort weiter** versetzt („Hund rennt schnell .“). Untereinander geschrieben steht unter jedem Eingabewort direkt sein richtiger Nachfolger.

Aus einem einzigen kurzen Satz entstehen so in einem einzigen Durchlauf gleich vier Trainingsbeispiele parallel: An Position 1 sieht das Modell „Der“ und soll „Hund“ vorhersagen. An Position 2 sieht es „Der Hund“ und soll „rennt“ vorhersagen — und dank unserer kausalen Maske aus Teil 1 spickt es dabei nicht auf die späteren Wörter.

Für eine saubere Auswertung gilt dabei eine eiserne Regel: Wir trennen den gesamten Textstrom **zuerst** — zum Beispiel 90 % für das Training und 10 % für die Validierung — und schneiden erst **danach** die Fenster. Sonst landet derselbe Satz halb im Training und halb in der Validierung, und wir belügen uns selbst.

---

## Folie 17/28 — Fehler messen: Cross-Entropy-Loss (19:00–20:30)

Jetzt schauen wir uns Schritt 2 des Trainings genauer an: Wie genau misst das Modell seinen Fehler?

Warum sagen wir nicht einfach „richtiges Wort = 0 Fehler, falsches Wort = 1 Fehler“? Weil das Modell dann nicht merken würde, ob es knapp danebenlag — etwa mit 45 % für das richtige Wort — oder völlig daneben mit 1 %. Ohne feine Abstufung gäbe es keine saubere Richtung zum Verbessern.

Deshalb nutzt man den **Cross-Entropy-Loss**. Die Formel dafür ist überraschend kurz: **`−ln(p)`**, also der negative natürliche Logarithmus von `p` — und `p` ist einfach die Softmax-Wahrscheinlichkeit von vorhin, die das Modell für das *echte* Zieltoken vergeben hat (in unserem Beispiel von Folie 12 also die 51,9 % für „rennt“).

Schaut auf die Kurve links: Vergibt das Modell für das echte Wort fast 100 %, ist der Fehler praktisch **0**. Vergibt es 50 %, liegt der Fehler bei 0,69. Vergibt es aber nur 1 % — es ist also selbstbewusst falsch —, schießt die Strafe steil nach oben auf **4,61** und weiter gegen unendlich.

Und das gibt uns für die Praxis einen genialen Richtwert: Ein untrainiertes Modell rät blind — wie ein Würfel mit **50.257 Seiten**. Jedes Wort bekommt im Schnitt nur die Chance `1 / 50.257`. Setzt man das in `−ln(p)` ein, landet man bei **10,82** — also rund **11**. Diese **11** ist unsere Nulllinie: Startet das Training bei rund 11, wissen wir, dass unsere Pipeline sauber rechnet; fällt der Wert darunter, ist das Modell besser als blindes Raten — steigt er darüber, liegt es selbstbewusst falsch. Genau diesen Startwert um 11 sehen wir gleich in unseren echten Messkurven wieder!

---

## Folie 18/28 — Backpropagation: Wer hatte Anteil am Fehler? (20:30–22:00)

Jetzt haben wir oben eine einzige Fehlerzahl — den Loss. Aber unser Modell hat hunderttausende oder Milliarden Gewichte, verteilt von der Ausgabeschicht ganz oben bis hinunter in die Embedding-Tabelle. Woher weiß ein einzelnes Gewicht ganz unten, ob es ein bisschen größer oder ein bisschen kleiner werden muss?

Die Antwort heißt **Backpropagation** — auf Deutsch: Rückwärts-Weitergabe.

Stellt euch eine Kette aus ineinandergreifenden Zahnrädern vor. Wenn das letzte Zahnrad am Ausgang zu weit gedreht hat, könnt ihr rückwärts durch die gesamte Kette berechnen, welches Zahnrad wie viel Anteil an diesem Fehler hatte. Mathematisch steckt dahinter die Kettenregel aus der Schule — sie liefert für jedes einzelne Gewicht seinen **Gradienten**, also Richtung und Stärke seiner Korrektur.

Rechts in der Grafik sieht man beide Richtungen: Vorwärts laufen die Tokens von unten nach oben bis zum Loss; rückwärts fließt das rote Signal von oben nach unten durch jede einzelne Schicht.

Und die beruhigende Nachricht für alle Entwickler im Raum: Niemand rechnet diese Millionen Ableitungen von Hand. Frameworks wie Burn oder PyTorch erledigen das automatisch per **Autodiff** — mit einem einzigen Aufruf. Genau das war übrigens auch der Grund, warum ich meine ursprüngliche Idee aufgegeben habe, ein eigenes LLM in **Kotlin** zu bauen: In der JVM-Welt fehlt dafür schlicht ein vergleichbar starkes Framework mit Autodiff und GPU-Unterstützung — deshalb bin ich bei Rust und Burn gelandet.

---

## Folie 19/28 — Wie werden Gewichte angepasst? (22:00–23:30)

Mit den Gradienten in der Hand geht es an Schritt 4: die eigentliche Anpassung der Gewichte.

Stellt euch die Fehlerfunktion als eine riesige Berglandschaft im dichten Nebel vor. Jede Position in dieser Landschaft entspricht einer Einstellung aller Gewichte, und die Höhe ist unser Fehler — der Loss. Wir wollen ganz nach unten ins Tal.

Zu Beginn landen wir irgendwo zufällig oben am Hang bei einem Loss um 11. Wir sehen das gesamte Tal im Nebel nicht — aber der Gradient sagt uns exakt, in welche Richtung es direkt unter unseren Füßen am steilsten bergab geht.

Die Rechenregel, die diesen kleinen Schritt ausführt, heißt **Optimizer**: `Gewicht_neu = Gewicht_alt − Lernrate × Gradient`. Und genau diese **Lernrate** ist heikel, wie ihr in der Grafik links seht: Ist der Schritt zu klein, kriechen wir im Schneckentempo und werden nie fertig. Ist er zu groß, springen wir mitten übers tiefe Tal hinaus und landen im flacheren Tal daneben — mit dauerhaft höherem Fehler.

*(Falls jemand nach der konkreten Rechnung fragt: Wir haben dazu eine Backup-Folie mit Zahlenbeispiel.)*

---

## Folie 20/28 — Warum eine feste Schrittweite nicht reicht (23:30–25:00)

In der Praxis stößt dieses einfache „Bergab im Nebel“ mit einer festen Schrittweite schnell auf drei typische Probleme — ihr seht sie links im Diagramm.

Erstens: Ein enges Tal mit steilen Wänden führt bei fester Schrittweite zu wildem **Zickzack**, statt zügig Richtung Minimum zu laufen. Zweitens: Am Anfang sind alle Gewichte zufällig, ein großer erster Schritt kann das Training sofort destabilisieren. Und drittens: Ein einzelner Ausreißer-Batch kann plötzlich einen riesigen Gradienten liefern und das Modell aus dem Tal katapultieren.

Moderne Trainings-Pipelines lösen genau diese drei Probleme mit drei gezielten Werkzeugen:

1. **Adam** als moderner Optimizer: Adam steht für *Adaptive Moment Estimation* und ist heute der Standard-Optimizer für Sprachmodelle. Er merkt sich pro Gewicht sowohl den Schwung der letzten Schritte als auch die typische Größenordnung der Gradienten — so bekommt jedes Gewicht sein eigenes Tempo, statt im Zickzack hin- und herzuspringen.
2. Ein **Lernraten-Plan**: Am Anfang starten wir vorsichtig mit einem kurzen *Warmup*, fahren hoch und senken die Schrittweite zum Ende für die Feinarbeit wieder ab.
3. **Gradient Clipping**: Wir deckeln extreme Ausschläge nach oben, bevor sie Schaden anrichten.

Zusammen bilden Adam, Lernraten-Plan und Gradient Clipping das Standard-Werkzeugset moderner Sprachmodelle. Sie sorgen dafür, dass das Training ruhig und stabil läuft — fehlende Trainingsdaten ersetzen sie aber natürlich nicht.

---

## Folie 21/28 — Lernen oder Auswendiglernen? (25:00–26:45)

Jetzt kommen wir zum zentralen Thema der **Validierung** — und zu unseren ersten **echten gemessenen Kurven** aus Kapitel 13 des Buchs.

Erinnert euch an unsere **90/10-Aufteilung** von Folie 16: Unser Trainingstext — die Kurzgeschichte *„The Verdict“* — umfasst insgesamt nur **5.145 Tokens**. 90 % davon (**4.630 Tokens**) gehen ins Training, 10 % (**515 Tokens**) bleiben streng getrennt für die Validierung. Eine **Epoche** bedeutet: Das Modell hat einmal alle 4.630 Trainings-Tokens gesehen. Schaut auf die **blaue Kurve** links — das ist der Trainings-Loss. Er startet, genau wie vorhergesagt, bei rund **11,2** und fällt sauber immer weiter nach unten, bis knapp unter 6 — konkret **5,78** in Epoche 20. Wenn wir nur diese blaue Kurve anschauen würden, könnten wir denken: „Großartig, einfach immer weiter trainieren!“

Aber jetzt schaut auf die **rote Kurve**: die **10 % Validierungs-Tokens**, die das Modell im Training nie gesehen hat. Bei der Validierung bleiben die Gewichte komplett eingefroren — wir messen nur den Loss.

Und da passiert etwas Spannendes: Bis **Epoche 16** fallen beide Kurven schön gemeinsam — an der gestrichelten Markierung erreicht der Validierungs-Loss seinen besten Stand bei **6,66**. Danach aber trennen sich die Wege: Die blaue Trainings-Kurve fällt weiter, während die rote Validierungs-Kurve in der rosa Overfitting-Zone wieder leicht steigt — auf **6,70** in Epoche 20.

Das ist der klassische Moment von **Overfitting**: Ab Epoche 16 lernt das Modell keine allgemeinen Muster mehr, sondern paukt seine wenigen Trainingsbeispiele auswendig. Ohne Validierung wären wir blind daran vorbeigelaufen.

---

## Folie 22/28 — Gegen Overfitting: Regularisierung (26:45–28:15)

Wie können wir das Modell gezielt davon abhalten, stumpf auswendig zu lernen? Mit zwei einfachen Bremsen — man nennt sie **Regularisierung**.

Die erste Bremse ist **Weight Decay** im Optimizer **AdamW** — also der Variante von Adam mit sauber eingebauter Gewichts-Bremse: Bei jedem Schritt zieht sie große Gewichte leicht Richtung Null zurück. Das zwingt das Modell zu einfacheren Lösungen, statt einzelne Textstellen über extrem hohe Gewichte auswendig zu speichern.

Die zweite Bremse ist **Dropout**: Während des Trainings schalten wir in jedem Schritt zufällig zum Beispiel **20 %** der Verbindungen stumm. Dadurch kann sich das Modell nicht auf einzelne „Abkürzungen“ verlassen, sondern muss sein Wissen breiter verteilen. Ganz wichtig: Bei Validierung und Inferenz ist Dropout wieder **komplett aus**.

Und unten im Balkendiagramm seht ihr keine Theorie, sondern unsere echten Messungen aus Kapitel 17 am Mini-Modell über drei Läufe gemittelt: Ohne Regularisierung explodiert der Validierungs-Loss auf **28,6** — schlechter als Zufall, weil das Modell beim Auswendiglernen selbstbewusst falsch liegt. Mit Weight Decay fällt er auf 20,8, mit Dropout auf 15,8, und kombiniert auf **14,6** — fast halbiert.

Ehrliche Einordnung dazu: 14,6 ist immer noch schlechter als der Startwert um 11. Regularisierung gewinnt wertvolle Zeit, ersetzt aber weder genügend Daten noch rechtzeitiges Stoppen.

---

## Folie 23/28 — Checkpoints: Warum und was wir speichern (28:15–29:45)

Ein praktischer Punkt, der in vielen Einsteiger-Vorträgen unter den Tisch fällt: Während des Trainings leben all diese mühsam gelernten Gewichte nur im **Arbeitsspeicher**. Sobald das Programm endet oder abstürzt, ist alles weg — wir könnten das Modell danach weder anwenden noch weitertrainieren.

Deshalb schreiben wir **Checkpoints** auf die Festplatte. Und weil wir eben auf Folie 21 gesehen haben, dass der letzte Stand oft schon übertrainiert ist, reicht ein einziger Speicherstand nicht aus — wir brauchen **zwei**.

Schaut auf die Zeitachse links: In **Epoche 16** erreichen wir den besten Validierungs-Loss. Genau diesen Stand sichern wir im Ordner **`best/`**. Da hinein gehören nur die Modellgewichte und die Konfiguration — das ist der Stand, den wir später für die **Inferenz** laden.

Das Training läuft aber bis **Epoche 20** weiter. Diesen aktuellen Stand sichern wir regelmäßig in **`last/`** — und zwar **inklusive** des Adam-Zustands und der Epochen-Nummer. Warum auch den Adam-Zustand? Weil Adam sich ja pro Gewicht Schwung und Größenordnung merkt — nur damit können wir nach einem Abbruch sauber weitertrainieren.

Damit schließen wir **Teil 2** ab. Jetzt wird es spannend — wir wechseln in **Teil 3** und schauen uns an, was unser kleines Modell tatsächlich ausspuckt.

---

## Folie 24/28 — Was unser kleines Modell wirklich schreibt (29:45–31:30)

Hier ist die Wahrheit, komplett ungeschönt — direkt aus Kapitel 16 unseres Projekts.

Als Trainingstext nutzen wir im Buch die gemeinfreie englische Kurzgeschichte *„The Verdict“* von Edith Wharton — insgesamt nur **5.145 Tokens**. Die allerersten drei Wörter dieser Geschichte lauten **`I HAD always`**. Genau diesen Prompt geben wir in unseren gespeicherten **`best/`**-Checkpoint und lassen das Modell mit Greedy-Auswahl 16 neue Tokens erzeugen.

Schaut in das dunkle Terminal-Fenster links. Grün ist unser Prompt `I HAD always`. Danach folgt in Weiß zuerst ein Punkt, ein Zeilenumbruch und `""I to--` — und in Gelb seht ihr die **Wiederholungsschleife**: **`to I to I to I to I`**. Warum bleibt das Modell darin hängen? Weil wir hier **Greedy** nutzen — es nimmt immer stur Platz 1. In einer so winzigen Kurzgeschichte sind `to` und `I` extrem häufig: Auf `I` folgt am wahrscheinlichsten `to`, und auf `to` wieder `I` — also pingpongt das Modell endlos zwischen den beiden hin und her.
Nicht gerade berauschend dieses Resultat, oder?

*(Kurze Pause zum Schmunzeln lassen.)*

Aber das ist kein Bug — das ist der ehrlichste Beweis dafür, wie Sprachmodelle funktionieren. **Was funktioniert:** Die gesamte Pipeline läuft End-to-End, Checkpoints lassen sich laden, und es kommen echte englische Wörter und Satzzeichen heraus statt reinem Zufallssalat. **Was für „ChatGPT“ fehlt:** schlicht Größe und Daten — wir trainieren hier ein 0,8-Millionen-Modell auf einer einzigen Kurzgeschichte auf einem Laptop statt auf einem Rechencluster. Und zweitens fehlt jedes Chat-Training: Ein Basismodell setzt Text nur fort, es beantwortet noch keine Fragen.

Und der Bogen zurück zu Folie 13: Auch Temperatur und Sampling hätten daraus keinen klugen Text gemacht — Wissen und Sprachqualität entstehen allein durch Größe, Daten und Training.

---

## Folie 25/28 — Drei Betriebsmodi auf einen Blick (31:30–33:00)

Bevor wir zum Fazit kommen, habe ich für euch als Entwickler und Application Managers einen kompakten Spickzettel gebaut — denn in vielen Artikeln werden diese drei Begriffe munter durcheinandergeworfen.

Dasselbe `GptModel` läuft im Alltag in genau **drei Betriebsmodi** — und ihr findet ihre drei Farben auch wieder im vollständigen Gesamtbild rechts:

- Im **Training** (rot) ändern sich die Gewichte über Adam, Backpropagation läuft mit und frisst den meisten RAM, Dropout ist aktiv, und wir schreiben regelmäßig `last/`.
- In der **Validierung** (türkis) sind die Gewichte fest, kein Backprop, **Dropout aus**, wir messen nur den Loss und entscheiden darüber, wann `best/` aktualisiert wird.
- In der **Inferenz** (grün) sind die Gewichte ebenfalls fest, kein Backprop, **Dropout aus**, wir laden `best/` und erzeugen Text per Greedy oder Sampling.

Unten in der gelben Box steht der wohl häufigste Praxis-Bug beim eigenen Modellbau: Vergisst man, das Modell vor Validierung oder Inferenz in den Eval-Modus zu schalten, bleibt Dropout aktiv — und schaltet mitten in der Produktion zufällig Teile des Modells ab.

---

## Folie 26/28 — Was bleibt — und was nicht (33:00–34:15)

Fassen wir zusammen, was wir aus diesem Blick unter die Haube mitnehmen — oben im dunklen Balken der eine Satz, der alles trägt:

**Ein Sprachmodell lernt Textfortsetzung. Ob seine Antworten verlässlich sind, muss man zusätzlich prüfen.**

Auf der grünen Seite — **was bleibt**: Hinter einem LLM steckt kein Zauber, sondern eine erstaunlich überschaubare Kette aus Tokenisierung, Embeddings, gestapelten Transformer-Blöcken, Logits und Softmax. Und die großen Stellhebel für Qualität sind immer dieselben: **Architektur, Datenqualität, Datenmenge — und Rechenleistung**. Denn eines macht unser kleines Experiment glasklar: Das Prinzip ist identisch, aber um ein wirklich gutes, flüssiges LLM zu trainieren, braucht es **extrem viel mehr Trainingsdaten** — statt einer einzelnen Geschichte mit  **5.145 Tokens** sprechen wir von Milliarden bis Billiarden Tokens — und **massiv mehr Rechenpower** auf großen GPU-Clustern, weit jenseits eines einzelnen Laptops.

Auf der gelben Seite — **was ein LLM allein nicht garantiert**: Bessere Loss-Werte bedeuten noch lange keine Faktentreue — selbst bei niedriger Temperatur bleiben Halluzinationen möglich. Und aus unserem kleinen Experiment folgt weder der Beweis für menschliches Denken noch der Gegenbeweis. Für eine echte Schlussbewertung im Projekt bräuchte es neben Training und Validierung außerdem immer noch einen völlig unberührten **Testdatensatz**.

---

## Folie 27/28 — Wie es im Buch weitergeht (34:15–35:30)

Mit Kapitel 1 bis 18 steht der Kern von `rusty-mind-llm` — rechts in der Grafik der durchgezogene Rahmen in der Mitte. Wer Lust bekommen hat, das Ganze weiter zu verfolgen, sieht hier den geplanten Ausbau im Buch für die Kapitel 19 bis 28:

1. **Bessere Daten & Tempo (Kap. 19–20):** sauberere Texte, ein unabhängiger Testdatensatz und schnellere Läufe.
2. **Fertiges Wissen laden (Kap. 21–22):** unsere Architektur feinabgleichen und echte vortrainierte GPT-2-Gewichte direkt importieren — plötzlich schreibt unser eigener Rust-Code flüssige Sätze.
3. **Eigener Chat (Kap. 23–24):** lokal im Terminal, als HTTP-API und mit eigener Web-UI.
4. **Praxis-Einsatz (Kap. 25–28):** eigenes Firmen- oder Dokumentenwissen per **RAG** einbinden, gezieltes **Fine-Tuning**, und am Ende Evaluation, Sicherheit und Betrieb.

---

## Folie 28/28 — Vielen Dank · Fragen & Diskussion (35:30–40:00)

Damit bin ich am Ende meines Durchgangs — vielen Dank für eure Aufmerksamkeit!

Über die beiden QR-Codes auf der Folie kommt ihr direkt ins **GitHub-Repository** und ins **Online-Buch** mit allen 18 Kapiteln und lauffähigen Code-Beispielen.

Bevor ich für eure Fragen öffne, eine kleine Verständnisfrage in die Runde, die alles von heute in einem Satz bündelt: **Was verändert sich beim Training — und was verändert sich bei der Inferenz?**

*(Kurze Pause — Antwort abholen: Training ändert die Modellgewichte; Inferenz hält die Gewichte fest und verlängert nur die Tokenfolge.)*

Perfekt — und jetzt freue ich mich auf eure Fragen!

---

## Backup-Folien (nur bei Bedarf im Q&A)

### Folie 29 (Backup) — Gradientenabstieg konkret

*(Nur öffnen, wenn nach der konkreten Mathematik hinter dem Gradientenabstieg auf Folie 19 gefragt wird.)*

Wenn man das „Bergab im Nebel“ einmal an einer winzigen Funktion mit nur einem einzigen Gewicht `w` durchrechnet, wird es sofort greifbar. Nehmen wir als Fehlerfunktion die Parabel `Loss(w) = (w − 3)²`. Das Minimum liegt offensichtlich bei `w = 3`. Die Ableitung — also unser Gradient — ist einfach `2 · (w − 3)`.

Starten wir zufällig bei `w = 1,0` mit einem Fehler von `4,00` und einer Lernrate von `0,2`. In Schritt 1 ist der Gradient `-4,0`, die Steigung geht nach rechts bergab. Wir rechnen `1,0 − 0,2 · (−4,0)` und landen bei `w = 1,8` — der Fehler halbiert sich fast auf `1,44`. In Schritt 2 landen wir bei `2,28` mit Fehler `0,52`, in Schritt 3 bei `2,57` mit Fehler `0,19`.

Der Gradient wird in der Nähe des Tals automatisch kleiner, die Schritte werden von selbst feiner. In einem echten LLM passiert exakt dasselbe — nur nicht für ein einziges `w`, sondern gleichzeitig für Millionen Gewichte in Millionen Dimensionen.

### Folie 30 (Backup) — Attention Head ≠ Experte (MoE)

*(Nur öffnen, wenn nach Mixture of Experts, Mixtral oder DeepSeek gefragt wird oder Attention Heads mit Experten verwechselt werden.)*

Eine Frage, die oft aufkommt: „Sind die Multi-Head Attention Heads eigentlich dasselbe wie die Experten bei Mixture of Experts?“

Die klare Antwort: **Nein — das sind zwei verschiedene Stellen im Block.**

In einem normalen **Dense Transformer** wie unserem `rusty-mind-llm` oder GPT-2 rechnen erstens alle Attention Heads bei jedem Token gleichzeitig mit, und zweitens durchläuft jedes Token danach genau **denselben** Feed-Forward-Block — 100 % der Parameter sind bei jedem Token aktiv.

Bei **Mixture of Experts (MoE)** wie Mixtral oder DeepSeek bleibt die Multi-Head Attention ganz normal bestehen. Ausgetauscht wird erst der **Feed-Forward-Teil** darunter: Statt eines großen Blocks gibt es viele parallele Feed-Forward-„Experten“, und ein kleiner gelernter **Router** schickt jedes Token nur an zum Beispiel die 2 passendsten Experten. So bekommt man gigantisches Gesamtwissen im Modell, muss pro Token aber nur einen Bruchteil der Parameter wirklich rechnen.

---

## Quellen & Abgrenzung

- **Didaktische Inspiration:** [„LLMs Finally Understood: You’ll See Them Differently After This“](https://www.youtube.com/watch?v=nYiP5mZC1Zw) (The Architecture Layer) für den schrittweisen Generierungsablauf.
- **Abgrenzung:** Keine pauschalen Aussagen über feste Schichtrollen, kein „Temperatur verhindert Halluzinationen“, klare Trennung zwischen illustrativen Beispielen („Der Hund …“, IDs `0..4`) und echten Messwerten aus `rusty-mind-llm` (Kap. 13, 16, 17, 18).
