# Elektrisches Längsfeld

Start: `python laengsfeld.py` (numpy, matplotlib). Modelltests: `python laengsfeld.py --test`.

Homogenes Feld zwischen idealen Platten, U = Potential links minus Potential rechts, x nach rechts. Elektron, Proton, Alpha-Teilchen (Masse näherungsweise vier Protonenmassen). Startposition frei wählbar zwischen 0,5 und 99,5 % von d per Maus und Regler (Standard: 5 %), Anfangsgeschwindigkeit nach rechts. Analytische klassische Bewegung mit a = qU/(md), erste Kollision mit einer Platte beendet die Animation. Zeitlupe, Randfelder vernachlässigt. Vier Diagramme, zuschaltbare Feld-, Kraft- und Geschwindigkeitsvektoren. Plattenabstand grafisch normiert. Dezimalkomma und wissenschaftliche Darstellung mit Zehnerpotenz.

Status: Python implementiert; zehn Modelltests enthalten, tatsächliche Ausführung und grafischer Praxistest offen. HTML implementiert; elf Modelltests sowie Positionierung per Maus und Energiebilanz im simulierten DOM/Canvas erfolgreich geprüft. QR-Code erzeugt und Zieladresse per Decoder bestätigt. Visueller Browser-Praxistest offen.
