# Physik_Magnetfeld

## Aktueller Bestands- und Prüfstand – 27.12.2026

18 Angebote im öffentlichen Portal, davon 18 mit HTML. Technische Veröffentlichung, persönliche Freigabe und Unterrichtspraxistest sind getrennte Informationen. Die Beta-Hinweise gelten weiterhin; native Windows- und Unterrichtspraxistests wurden am 27.12. nicht durchgeführt. Offene Praxistests sind kein Nachweis eines Funktionsfehlers. Die Verbesserungspakete (18 HTML-DPR-Fassungen, Induktionsübersicht, Dokumentation) wurden am 27.12.2026 um 11:09 Uhr persönlich zur Veröffentlichung freigegeben. Die neuen Versionsstände sind veröffentlicht (B01 V1.2, B02–B17 V1.1); die Live-Abnahme der HTML-Fassungen ist erfolgreich abgeschlossen.

Einzelne Versionen, HTML- und Python-Ziele, persönliche Freigaben, bekannte Probleme und tatsächliche Tests: [ENTWICKLUNGSSTAND.md](ENTWICKLUNGSSTAND.md). Die betroffenen HTML-Grafiken sind nach erteilter persönlicher Veröffentlichungsfreigabe in diesem Release optimiert; Python, Modelle, bisherige Adressen und QR-Codes bleiben unverändert. Freigabe erteilt am 27.12.2026 (11:09 Uhr). Vorab: 54/54 DPR-Prüfgruppen, 18/18 Echtzeit-Browserprüfungen, 173 Regler-/Auswahl-/Checkbox-Gruppen, 12/12 Mausinteraktionen, 3/3 bytegleiche Exporte, 120 Pixelvergleichsbereiche, 36 Screenshots; keine JS-Ausnahme. Live-Abnahme: GitHub-Pages-Workflow 52092929493 erfolgreich; 36/36 HTML-/Python-Dateien per HTTPS exakt (17 neue HTML-Dateien, 19 unverändert); 51/51 DPR-Prüfgruppen und 17/17 zusätzliche Echtzeit-Chromium-Prüfgruppen anhand der exakt geladenen Live-Dateien, 169 Regler-/Auswahl-/Checkbox-Gruppen, 10 Start-/Pause-Interaktionen, 12/12 Mausinteraktionen, 3/3 bytegleiche CSV-/JSON-Exporte und 117 Pixelvergleichsbereiche erfolgreich, keine JS-Ausnahme. Native Windows- und Unterrichtspraxistests bleiben ausstehend.

---

**Frühere Entwicklungsdokumentation (historischer Stand; aktuelle Abweichungen siehe oben):**
Physik Kursstufe – Simulationen und virtuelle Experimente zum Magnetfeld


## Projektstruktur

Physikalische Simulationen (HTML und Python) und realistische virtuelle Experimente für die Kursstufe.

- [Projektplan](PROJEKTPLAN.md)
- [Simulationen](simulationen/README.md)
- [Virtuelle Experimente](virtuelle_experimente/README.md)
- [Gerätebibliothek](geraetebibliothek/README.md)
- [Gemeinsame Komponenten](gemeinsam/README.md)
- [Materialien](materialien/README.md)

[Zentrales Simulationsportal](https://kn-rbg.github.io/Physik_Simulationen/)

Stand: 18 Simulationen im zentralen Simulationsportal veröffentlicht; B01 und B18 V1.1 freigegeben.

## Freigegebene Überarbeitung V1.1 – 25.12.2026

- B01 – Magnetfelder und Feldlinien: Südpol von Stabmagneten und Südende der Kompassnadel grün (`#21815e`), Nordpol weiterhin rot; beide Fassungen (Python/HTML).
- B18 – Überlagerung magnetischer Felder: Südpol der Stabmagnete grün (`#21815e`), Nordpol weiterhin rot; beide Fassungen (Python/HTML).
- Feldlinienfarben, sonstige Darstellungsfarben, Berechnungsmodelle, Bedienung und bisherige URLs unverändert.
- Prüfung: B01 5 Modelltests, 5 Python-Darstellungsgruppen, 18 Chromium-Browserprüfungen; B18 17 Modelltests, 3 Python-Darstellungsgruppen, 12 Chromium-Browserprüfungen. Drei Browserauflösungen (1920×1080, 1366×768, 1024×768). Native Windows-Ausführung nicht erneut geprüft. Persönliche Veröffentlichungsfreigabe vom 25.12.2026.

[Entwicklungsstand](ENTWICKLUNGSSTAND.md)
