# Lorentzkraft und Dreifingerregel – Version 2

Start: `python lorentzkraft.py` (numpy und matplotlib). Modelltests: `python lorentzkraft.py --test`.

Drei Betriebsarten:
- Dreifingerregel: sechs Achsenrichtungen für v und B, drehbare 3D-Ansicht, Kraft ein-/ausblendbar.
- Übungsmodus: zufällige Achsenrichtungen, Antwortprüfung inklusive Nullkraft.
- Betrag: Regler für v, B und Winkel alpha; Diagramm F(v), F(B) oder F(alpha) mit aktuellem Arbeitspunkt.

Kraft: F = q (v × B). Linke Hand für negative Ladungen, rechte Hand für positive Ladungen. Pfeillängen dienen nur der Richtungsdarstellung; die tatsächliche Kraft wird im Betragsmodus berechnet.

Status: Version 2 implementiert, praktische und grafische Prüfung ausstehend. HTML folgt nach Python-Freigabe.

## HTML-Version

Drei Modi wie in Python, drehbare Canvas-Vektoransicht, Kraftdiagramme, Dezimalkomma und hochgestellte Zehnerpotenzen. QR-Code und Portaleintrag vorhanden. Browser-Praxistest offen.
