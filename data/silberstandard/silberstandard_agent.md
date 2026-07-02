# Silberstandard – RunningBot Agent Evaluation


**Version:** 1.0  
**Fragen:** 25  
**Kategorien:** simple_fact, product_recommendation, knowledge, external_web, hybrid  
**Schwierigkeiten:** easy / medium / hard  
**Erstellungsmethode:** LLM-generiert (gpt-4o-mini), manuell geprüft  
**Zweck:** Evaluation des Agentic RAG (LangGraph) in `06_Agent_Evaluation.ipynb`  
**Zusatzfeld vs. Goldstandard:** `expected_route` (local / external / hybrid)

| Kategorie | IDs | Erwarteter Pfad | Beschreibung |
|-----------|-----|-----------------|--------------|
| `simple_fact` | SS-01 – SS-05 | local | Faktenfragen aus Produktdatenbank/Wissensbasis |
| `product_recommendation` | SS-06 – SS-10 | local | Empfehlung basierend auf Nutzerprofil |
| `knowledge` | SS-11 – SS-15 | local | Allgemeines Laufschuh-Wissen |
| `external_web` | SS-16 – SS-20 | external | Aktueller Preis / Neues Modell (Tavily) |
| `hybrid` | SS-21 – SS-25 | hybrid | Empfehlung + aktueller Preis (DB + Web) |

---

## SS-01 – [simple_fact] [easy] [local]

**Frage:** Was ist die Sprengung (Drop) bei einem Laufschuh und welche Werte sind typisch?

**Erwartete Antwort:**
Die Sprengung bezeichnet den Höhenunterschied zwischen Ferse und Vorfuss in mm. Typisch sind 8–12 mm für Alltagsläufer, 0–4 mm für Vorderfussläufer.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-02 – [simple_fact] [easy] [local]

**Frage:** Für welchen Untergrund ist der Salomon Speedcross 6 empfohlen?

**Erwartete Antwort:**
Der Salomon Speedcross 6 ist für Trail/Gelände mit weichem, matschigem Untergrund optimiert.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-03 – [simple_fact] [easy] [local]

**Frage:** Ist der ASICS GT-2000 13 ein Neutralschuh oder ein Stabilitätsschuh?

**Erwartete Antwort:**
Der ASICS GT-2000 13 ist ein Stabilitätsschuh mit leichter Pronationsstütze.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-04 – [simple_fact] [easy] [local]

**Frage:** Wie viel Platz sollte ein Laufschuh an der Zehenspitze haben?

**Erwartete Antwort:**
Ca. eine Daumenbreite (1–1,5 cm) vor der längsten Zehe, damit der Fuss beim Laufen nicht drückt.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-05 – [simple_fact] [medium] [local]

**Frage:** Für welche Körpergewichtsgruppe ist der ASICS Metaspeed Sky Tokyo empfohlen?

**Erwartete Antwort:**
Bis ca. 80 kg — Carbon-Rennschuh mit minimaler Dämpfung, setzt gute Lauftechnik voraus.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-06 – [product_recommendation] [easy] [local]

**Frage:** Ich habe Überpronation und laufe 3× pro Woche auf der Strasse. Budget CHF 150. Welchen Schuh empfiehlst du?

**Erwartete Antwort:**
Empfohlen: ASICS GT-1000 13 (CHF 109) oder ASICS GT-2000 13 (CHF 139) — beides Stabilitätsschuhe für Überpronation auf der Strasse.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-07 – [product_recommendation] [medium] [local]

**Frage:** Ich bin Frau, 60 kg, Laufeinsteigerin, kenne meinen Fusstyp nicht. Halbmarathon-Vorbereitung auf der Strasse.

**Erwartete Antwort:**
Empfehlung: Stabilitätsschuh mit leichter Pronationsstütze (z.B. ASICS GT-2000, Brooks Adrenaline GTS). Bei unbekanntem Fusstyp ist Stabilität präventiv sinnvoll.

**Relevante Quellen:**
- `eigene_produktliste`
- `wissensbasis_laufschuhe`

---

## SS-08 – [product_recommendation] [medium] [local]

**Frage:** Ich bin 85 kg, laufe Trailläufe bis 25 km, Budget CHF 220. Welchen Schuh empfiehlst du?

**Erwartete Antwort:**
Trailschuhe mit ausreichend Dämpfung für schwerere Läufer, z.B. Salomon Speedcross 6 oder ähnliche Trailschuhe im Budget.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-09 – [product_recommendation] [medium] [local]

**Frage:** Ich habe Hallux valgus und suche einen gut gedämpften Strassenschuh unter CHF 200.

**Erwartete Antwort:**
Schuh mit breiter Zehenbox für Hallux valgus, z.B. Hoka Clifton 9 oder New Balance Fresh Foam 1080 — maximale Dämpfung, breite Passform.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-10 – [product_recommendation] [hard] [local]

**Frage:** Ich trainiere 5×/Woche ca. 70 km, neutrale Pronation, Strassenläufe. Brauche einen langlebigen Trainingsschuh bis CHF 200.

**Erwartete Antwort:**
Für hochvolumiges Training: z.B. Brooks Ghost 16 oder ASICS Gel-Nimbus 26 — maximale Dämpfung, neutral, langlebig.

**Relevante Quellen:**
- `eigene_produktliste`

---

## SS-11 – [knowledge] [easy] [local]

**Frage:** Was bedeutet Überpronation beim Laufen und welche Schuhkategorie ist geeignet?

**Erwartete Antwort:**
Überpronation = zu starkes Einwärtskippen des Fusses beim Auftreten. Geeignet: Stabilitätsschuhe oder Schuhe mit Pronationsstütze.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-12 – [knowledge] [easy] [local]

**Frage:** Wann sollte ich meine Laufschuhe ersetzen?

**Erwartete Antwort:**
Nach ca. 600–800 km oder wenn die Dämpfung sichtbar nachlässt, die Sohle abgenutzt ist oder Beschwerden auftreten.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-13 – [knowledge] [medium] [local]

**Frage:** Was sind die Hauptunterschiede zwischen einem Trail- und einem Strassenlaufschuh?

**Erwartete Antwort:**
Trailschuhe: Profilsohle für Grip auf Naturuntergrund, verstärkte Schutzelemente, weniger Dämpfung. Strassenschuhe: glatte Sohle, mehr Dämpfung für harte Böden.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-14 – [knowledge] [medium] [local]

**Frage:** Warum empfiehlt man Einsteigern oft einen Stabilitätsschuh, auch wenn der Fusstyp unbekannt ist?

**Erwartete Antwort:**
Ca. 70–80% der Hobbyläufer neigen zu leichter Überpronation. Bei untrainierter Muskulatur rotieren Knie nach innen (Knievalgusmuster). Stabilitätsschuh stützt präventiv.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-15 – [knowledge] [hard] [local]

**Frage:** Was ist der Unterschied zwischen Fersenläufer und Mittelfussläufer und welche Schuhwahl folgt daraus?

**Erwartete Antwort:**
Fersenläufer: erster Kontakt an der Ferse → Schuh mit höherer Sprengung (8–12 mm) und Dämpfung im Fersenbereich. Mittelfussläufer: gleichmässige Last → Sprengung 4–8 mm, balancierte Dämpfung.

**Relevante Quellen:**
- `wissensbasis_laufschuhe`

---

## SS-16 – [external_web] [easy] [external]

**Frage:** Was kostet der Brooks Ghost 16 aktuell bei einem Schweizer Online-Händler?

**Erwartete Antwort:**
Der Brooks Ghost 16 kostet ca. CHF 149–169 (Stand April 2026). Aktuelle Preise bei ochsnersport.ch oder intersport.ch prüfen.

**Relevante Quellen:**
- `tavily_web_search`

---

## SS-17 – [external_web] [easy] [external]

**Frage:** Ist der Hoka Clifton 10 bereits erhältlich?

**Erwartete Antwort:**
Der Hoka Clifton 10 wurde 2025 lanciert. Aktuelle Verfügbarkeit bei Schweizer Händlern via Web prüfen.

**Relevante Quellen:**
- `tavily_web_search`

---

## SS-18 – [external_web] [medium] [external]

**Frage:** Was ist das aktuellste Modell der ASICS Kayano Serie und was kostet es?

**Erwartete Antwort:**
ASICS Gel-Kayano 31 (2024/2025) — ca. CHF 200–230. Aktuelle Modellgeneration und Preise via Web bestätigen.

**Relevante Quellen:**
- `tavily_web_search`

---

## SS-19 – [external_web] [easy] [external]

**Frage:** Was kostet der ON Cloudmonster aktuell in der Schweiz?

**Erwartete Antwort:**
ON Cloudmonster: ca. CHF 200 (Stand April 2026). Aktueller Preis via Web bei on.com oder ochsnersport.ch.

**Relevante Quellen:**
- `tavily_web_search`

---

## SS-20 – [external_web] [medium] [external]

**Frage:** Gibt es einen Nachfolger des Saucony Endorphin Speed 4?

**Erwartete Antwort:**
Saucony Endorphin Speed 5 könnte inzwischen verfügbar sein. Aktuelle Modellgeneration via Web bestätigen.

**Relevante Quellen:**
- `tavily_web_search`

---

## SS-21 – [hybrid] [medium] [hybrid]

**Frage:** Empfiehl mir einen ASICS Stabilitätsschuh für Strassenläufe und sag mir was er aktuell kostet.

**Erwartete Antwort:**
ASICS GT-2000 13 (Stabilitätsschuh, Strasse) — ca. CHF 139 (April 2026). Aktuellen Preis via Web bestätigt.

**Relevante Quellen:**
- `eigene_produktliste`
- `tavily_web_search`

---

## SS-22 – [hybrid] [medium] [hybrid]

**Frage:** Ich suche einen gut gedämpften Hoka-Schuh für neutrale Pronation – was gibt es und was kostet er aktuell?

**Erwartete Antwort:**
Hoka Clifton 9 (neutral, maximale Dämpfung) — ca. CHF 179 (April 2026). Aktueller Preis via Web.

**Relevante Quellen:**
- `eigene_produktliste`
- `tavily_web_search`

---

## SS-23 – [hybrid] [medium] [hybrid]

**Frage:** Welche Brooks-Schuhe für Überpronation auf der Strasse hast du und was kosten sie gerade?

**Erwartete Antwort:**
Brooks Adrenaline GTS 24 (Stabilitätsschuh) — ca. CHF 159 (April 2026). Aktueller Preis via Websuche.

**Relevante Quellen:**
- `eigene_produktliste`
- `tavily_web_search`

---

## SS-24 – [hybrid] [easy] [hybrid]

**Frage:** Ich bin Einsteigerin mit neutraler Pronation, Budget 160 CHF. Was empfiehlst du und was kostet er gerade?

**Erwartete Antwort:**
Brooks Ghost 16 oder New Balance Fresh Foam 880 — neutrale Einsteigerschuhe ca. CHF 149–169. Aktueller Preis via Web.

**Relevante Quellen:**
- `eigene_produktliste`
- `tavily_web_search`

---

## SS-25 – [hybrid] [hard] [hybrid]

**Frage:** Zeig mir Trailschuhe unter CHF 200 aus deiner Empfehlungsliste und prüfe was sie heute kosten.

**Erwartete Antwort:**
Trailschuhe unter CHF 200: z.B. Salomon Speedcross 6 oder ähnliche. Aktueller Preis via Web bestätigt.

**Relevante Quellen:**
- `eigene_produktliste`
- `tavily_web_search`
