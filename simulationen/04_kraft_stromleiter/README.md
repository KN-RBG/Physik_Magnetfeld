# Kraft auf einen stromdurchflossenen Leiter

Python: `python kraft_stromleiter.py` (numpy, matplotlib). Modelltests: `python kraft_stromleiter.py --test`.

Homogenes Magnetfeld, gerader Leiter, betrachtete Länge vollständig im Feld. Kraftbetrag F = B |I| l sin α. Regler α beschreibt den Winkel zwischen +x und B; bei negativem I ist der tatsächliche Winkel 180° − α. Die Kraft kehrt bei Stromumkehr ihre Richtung um. Drehbare 3D-Ansicht, vier zuschaltbare Darstellungselemente, vier Kraftdiagramme. Dezimalkomma, mT, cm, mN. Pfeile qualitativ skaliert.

Status: Python implementiert; acht Modelltests enthalten, Ausführung und grafischer Praxistest offen. HTML nach Freigabe.

HTML: `index.html` (eigenständig, ohne Bibliotheken). Acht Modelltests sowie Initialisierung, Stromumkehr und Reset mit simuliertem DOM/Canvas erfolgreich geprüft. QR-Code erzeugt und Zieladresse per Decoder bestätigt. Browser-Praxistest und Pages-Veröffentlichung noch zu prüfen.
