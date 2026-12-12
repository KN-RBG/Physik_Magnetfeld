# Elektrisches Querfeld

Start: `python querfeld.py` (numpy, matplotlib). Modelltests: `python querfeld.py --test`.

Idealer Plattenkondensator, U = Potential unten minus Potential oben, y positiv nach oben. Homogenes Feld innerhalb, außerhalb feldfrei. Analytische stückweise Bewegung mit exakter Ermittlung der ersten Plattenkollision bzw. Austrittszeit. Schirm bei x = 1,75 L. Frei wählbare Startposition in beiden Raumrichtungen, Eintrittswinkel, Teilchenart und Geschwindigkeit. Fünf synchronisierte Diagramme, zuschaltbare Vektoren und Bahn, Austrittswinkel und Schirmposition. Klassische Mechanik, Randfelder vernachlässigt, Alpha-Masse angenähert als vier Protonenmassen. Zeitlupe. Dezimalkomma und Zehnerpotenzen.

Status: Python implementiert; zwölf Modelltests enthalten, Ausführung und grafischer Praxistest offen. HTML implementiert; 13 Modelltests sowie Positionierung per Maus, Diagrammumschaltung und Animationsablauf im simulierten DOM/Canvas erfolgreich geprüft. QR-Code mit Python erzeugt und mit OpenCV decodiert. Visueller Browser-Praxistest offen.
