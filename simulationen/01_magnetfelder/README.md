# Magnetfelder und Feldlinien

Python-Prototyp: `magnetfelder.py`.

Installation: `python -m pip install numpy matplotlib`

Start: `python magnetfelder.py`

Modelltests: `python magnetfelder.py --test`

Stabmagnete: idealisierte Punktdipole, Innenbereich ausgeblendet. Gerade Leiter: unendlich lange Leiter, Querschnitt. Leiterschleife und Spule: numerische Biot-Savart-Integration im axialen Schnitt. Windungszahl der Spule diskret. Stromzeichen bezeichnet technische Stromrichtung; bei Leiterquerschnitten Punkt aus der Ebene, Kreuz in die Ebene. Feldvektoren sind normiert und zeigen die Richtung, nicht den Betrag. Kompass mit gedrückter linker Maustaste ziehen oder durch Klick positionieren; Anzeige in µT (interpoliert aus dem Feldraster).

## Version 2

Feldlinien werden als Konturen magnetischer Flussfunktionen dargestellt, mit Richtungspfeilen anhand des lokalen Feldvektors. Stabmagnet-Innenbereiche bleiben verdeckt. Konturen können am Bildrand oder an verdeckten Körpern enden. Feldberechnungen werden pro Geometrie zwischengespeichert. Slider aktualisieren das Feld beim Loslassen; Kompassbewegungen ändern nur die Kompassobjekte und den Messwert.

Status: Überarbeitung nach erstem Nutzertest implementiert; erneuter praktischer Test und grafische Abnahme noch offen. HTML-Version geplant.

## HTML-Version

`index.html` ist eine eigenständige Canvas-Anwendung ohne externe Bibliotheken. Gleiche Modellgleichungen, Flusskonturen per Marching Squares, getrennte Kompassebene. Drei numerische Referenztests, sechs Zeichenroutinen mit simuliertem Canvas und Nullstromtest bestanden. Visueller Browser-Praxistest offen. Python-Version vom Nutzer freigegeben; Reset-Layout korrigiert.

## Portalversion V1.1 (25.12.2026)

In Python und HTML ist der Südpol der Stabmagnete (einschließlich Polungsumkehr) und das Südende der Kompassnadel einheitlich grün (`#21815e`); Nord bleibt rot. Feldlinien, Berechnungen, Bedienung und URLs bleiben unverändert. 5 Modelltests, 5 Python-Darstellungsgruppen und 18 Chromium-Browserprüfungen in drei Auflösungen bestanden. Native Windows-Ausführung nicht erneut geprüft. Veröffentlichungsfreigabe erteilt.
