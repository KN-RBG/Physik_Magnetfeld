# Projektplan – Magnetfeld (Kursstufe)

## Aktueller Bestands- und Prüfstand – 27.12.2026

18 Angebote im öffentlichen Portal, davon 18 mit HTML. Technische Veröffentlichung, persönliche Freigabe und Unterrichtspraxistest sind getrennte Informationen. Die Beta-Hinweise gelten weiterhin; native Windows- und Unterrichtspraxistests wurden am 27.12. nicht durchgeführt. Offene Praxistests sind kein Nachweis eines Funktionsfehlers. Die Verbesserungspakete (18 HTML-DPR-Fassungen, Induktionsübersicht, Dokumentation) wurden am 27.12.2026 um 11:09 Uhr persönlich zur Veröffentlichung freigegeben. Die neuen Versionsstände sind veröffentlicht (B01 V1.2, B02–B17 V1.1); die Live-Abnahme der HTML-Fassungen ist erfolgreich abgeschlossen.

Einzelne Versionen, HTML- und Python-Ziele, persönliche Freigaben, bekannte Probleme und tatsächliche Tests: [ENTWICKLUNGSSTAND.md](ENTWICKLUNGSSTAND.md). Die betroffenen HTML-Grafiken sind nach erteilter persönlicher Veröffentlichungsfreigabe in diesem Release optimiert; Python, Modelle, bisherige Adressen und QR-Codes bleiben unverändert. Freigabe erteilt am 27.12.2026 (11:09 Uhr). Vorab: 54/54 DPR-Prüfgruppen, 18/18 Echtzeit-Browserprüfungen, 173 Regler-/Auswahl-/Checkbox-Gruppen, 12/12 Mausinteraktionen, 3/3 bytegleiche Exporte, 120 Pixelvergleichsbereiche, 36 Screenshots; keine JS-Ausnahme. Live-Abnahme: GitHub-Pages-Workflow 52092929493 erfolgreich; 36/36 HTML-/Python-Dateien per HTTPS exakt (17 neue HTML-Dateien, 19 unverändert); 51/51 DPR-Prüfgruppen und 17/17 zusätzliche Echtzeit-Chromium-Prüfgruppen anhand der exakt geladenen Live-Dateien, 169 Regler-/Auswahl-/Checkbox-Gruppen, 10 Start-/Pause-Interaktionen, 12/12 Mausinteraktionen, 3/3 bytegleiche CSV-/JSON-Exporte und 117 Pixelvergleichsbereiche erfolgreich, keine JS-Ausnahme. Native Windows- und Unterrichtspraxistests bleiben ausstehend.

---

**Frühere Entwicklungsdokumentation (historischer Stand; aktuelle Abweichungen siehe oben):**

Stand: 12.12.2026. Implementierungsstand siehe Tabelle.

## Physikalische Simulationen
| Kapitel | Thema | HTML | Python |
|---|---|---|---|
| 2.1 | Magnetfelder und Feldlinien (Stabmagnete, Leiter, Spulen) | V1.1 freigegeben, 18 Browserprüfungen bestanden | V1.1 freigegeben, 5 Modelltests und 5 Darstellungsgruppen bestanden |
| 2.2 | Lorentzkraft und Dreifingerregel | Implementiert und im Portal mit QR-Code verlinkt; Praxistest offen | Überarbeitet, HTML-Umsetzung vom Nutzer beauftragt |
| 2.2 | Kräfte zwischen parallelen Leitern | Implementiert; HTML-Modelltests bestanden, Browser-Praxistest offen | Python nach Nutzerfeedback überarbeitet |
| 2.3 | Kraft auf stromdurchflossene Leiter | Implementiert, acht Modelltests bestanden; Browser-Praxistest offen | Implementiert; Modelltests und Praxistest offen |
| 2.4 | Hall-Effekt | Implementiert, elf Modelltests bestanden; Browser-Praxistest offen | Überarbeitet, elf Modelltests enthalten; Praxistest offen |
| 2.5 | Magnetfeld einer langen Spule | Implementiert; zehn Modelltests bestanden; Browser-Praxistest offen | Überarbeitet: Flusskonturen, μᵣ-Reset; zwölf Modelltests enthalten |
| 2.6 | Hysterese und Weiss’sche Bezirke | Implementiert; zehn Modelltests bestanden; Browser-Praxistest offen | Überarbeitet, materialabhängige H-Grenzen |
| 2.7 | Elektrisches Längsfeld | Implementiert; elf Modelltests bestanden; Browser-Praxistest offen | Vom Nutzer nach Ergänzung der Startposition freigegeben |
| 2.7 | Elektrisches Querfeld | Implementiert; 13 Modelltests bestanden; Browser-Praxistest offen | Vom Nutzer freigegeben |
| 2.7 | Braun’sche Röhre | Implementiert; 13 HTML-Modelltests bestanden; Browser-Praxistest offen | Vom Nutzer freigegeben |
| 2.7 | Kreis- und Schraubenbahnen | Implementiert; 14 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe nach Layoutkorrektur und Winkel-Schnellwahl |
| 2.7 | Fadenstrahlrohr und e/m | Implementiert; 18 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe nach Überarbeitung der Messwertaufnahme und Layoutkorrektur |
| 2.7 | Magnetische Flasche | Implementiert; 12 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe |
| 2.7 | Wien’sches Filter | Implementiert; 10 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe nach Layoutkorrektur und SI-Zehnerpotenzen |
| 2.7 | Massenspektrometer | Implementiert; 20 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe nach Filter-, Auto-Zoom- und Layoutkorrekturen |
| 2.7 | Zyklotron | Implementiert; 18 HTML-Modelltests bestanden; Browser-Praxistest offen | Nutzerfreigabe nach Bahnzoom-, Auskopplungs- und Layoutkorrekturen |
| 2.7 | Experimentierbaukasten für Teilchen in Feldern | Implementiert; 17 HTML-Modelltests bestanden | Python freigegeben; HTML-Browser-Praxistest offen |
| 2.8 | Überlagerung von Feldern | V1.1 freigegeben, 12 Browserprüfungen bestanden | V1.1 freigegeben, 17 Modelltests und 3 Darstellungsgruppen bestanden |

## Virtuelle Experimente
- [ ] Fadenstrahlrohr (Pilotprojekt)
- [ ] Kraft auf stromdurchflossenen Leiter
- [ ] Hall-Effekt
- [ ] Lange Spule mit verschiebbarer Hallsonde
- [ ] Braun’sche Röhre
- [ ] Hysterese
- [ ] Parallele Leiter

## Gerätebibliothek
- [ ] Regelbares Labornetzgerät
- [ ] Multimeter
- [ ] CASSY-Messsystem
- [ ] Spulen und Helmholtzspulen
- [ ] Hallsonden
- [ ] Elektronenröhren

Zunächst generische Geräte, später anhand eigener Gerätefotos. Realistische 2D-Darstellung als erster Schritt; 3D nach Bedarf.

## Standards
Deutschsprachige Oberfläche, Kursstufe, HTML und bei normalen Simulationen Python. Start/Pause/Reset soweit sinnvoll, Parameterregler, zuschaltbare Vektoren und Diagramme. Elektronenstrom und technische Stromrichtung klar unterscheiden. Gemeinsame physikalische Modelle, dokumentierte Annahmen und Referenztests für beide Implementierungen. Virtuelle Experimente: Modellansicht, Messwertaufnahme, optionales Messrauschen und CSV-Export. QR-Codes nach Veröffentlichung.

## Veröffentlichung
- [x] GitHub Pages aktivieren (durch Nutzer bestätigt)
- [ ] Öffentliche Startseite prüfen
- [ ] Bestehendes Portal Physik_Simulationen verlinken
- [ ] Projektzentrale aktualisieren

## Nächster Schritt
Alle 18 regulären Simulationen implementiert; als Nächstes virtueller Pilotversuch Fadenstrahlrohr; Praxistests der bereits implementierten Simulationen nachholen. Parallel Pilotversuch Fadenstrahlrohr mit wiederverwendbarem Netzgerät.

## Abnahme je Simulation
Fachliche Prüfung, Grenzfälle, Bedienbarkeit, Vergleich HTML/Python, Veröffentlichung und Portalverlinkung dokumentieren. Keine Aufgabe als erledigt markieren, bevor sie geprüft ist.

## Verbindlicher Standard für Zahlenanzeigen

- Dezimalkomma in allen sichtbaren Zahlen (Regler, Messwerte, Achsen, Tabellen, Eingabefelder).
- Wissenschaftliche Schreibweise als Mantisse · 10 mit hochgestelltem Exponenten, niemals e-Notation in der Benutzeroberfläche.
- Geeignete SI-Vorsilben bevorzugen, z. B. mT, µT, nC.
- Interne Berechnungen und technische Datenformate behalten ihre numerische Syntax. Eingabefelder akzeptieren Komma und möglichst auch Punkt.
- Bei der Freigabe prüfen, dass auch dynamisch aktualisierte Werte korrekt formatiert sind.

## Verbindlicher Standard für physikalische Schreibweise

- Formelzeichen physikalischer Größen und Variablen durchgängig kursiv (auch in Reglern, Messwerten, Diagrammachsen, Legenden, Vektoren und Formeln).
- Einheitenzeichen, Zahlen, mathematische Funktionen und beschreibende Indizes aufrecht; variable Indizes kursiv. Beispiele: *B* / mT, *I* / A, *v* / (m/s), *E*ₖᵢₙ / eV, *μ*₀, *μ*ᵣ.
- Python: Matplotlib-Mathtext für Formelzeichen (Einheiten außerhalb von Mathtext oder mit \\mathrm{}). HTML: kursiv gesetzte Formelzeichen, aufrechte Einheiten; Canvas-Beschriftungen mit getrennten Schriftstilen für Symbole und Einheiten. Keine Ersetzung interner Variablennamen.
- Vor Freigabe sämtliche sichtbaren Beschriftungen beider Versionen prüfen.

## Freigegebene Farbüberarbeitung am 25.12.2026

- B01 – Magnetfelder und Feldlinien: Südpol von Stabmagneten und Südende der Kompassnadel grün (`#21815e`), Nordpol weiterhin rot; beide Fassungen (Python/HTML).
- B18 – Überlagerung magnetischer Felder: Südpol der Stabmagnete grün (`#21815e`), Nordpol weiterhin rot; beide Fassungen (Python/HTML).
- Feldlinienfarben, sonstige Darstellungsfarben, Berechnungsmodelle, Bedienung und bisherige URLs unverändert.
- Prüfung: B01 5 Modelltests, 5 Python-Darstellungsgruppen, 18 Chromium-Browserprüfungen; B18 17 Modelltests, 3 Python-Darstellungsgruppen, 12 Chromium-Browserprüfungen. Drei Browserauflösungen (1920×1080, 1366×768, 1024×768). Native Windows-Ausführung nicht erneut geprüft. Persönliche Veröffentlichungsfreigabe vom 25.12.2026.

Die zentralen Versionsstände von B01 und B18 werden bei Veröffentlichung auf V1.1 aktualisiert. Andere Simulationen bleiben unverändert. Siehe [Entwicklungsstand](ENTWICKLUNGSSTAND.md).
