# Hall-Effekt

Start: `python hall_effekt.py` (numpy, matplotlib). Modelltests: `python hall_effekt.py --test`.

Draufsicht: technische Stromrichtung entlang x, Magnetfeld entlang z, Hall-Spannung als Potential oben minus Potential unten. Ein-Ladungsträger-Modell U_H = -IB/(nqd). Normierte didaktische Relaxation 1−exp(−t/τ), keine reale Zeitmessung. Ladungsträgerwechsel, Feld- und Kraftvektoren, Pause/Reset, fünf Diagramme. Dezimalkomma und SI-Einheiten.

Status: Python implementiert; acht Modelltests enthalten, Ausführung und grafischer Praxistest offen. HTML nach Freigabe.

Überarbeitete Python-Version: elf Modelltests enthalten; Ladungsträgerzahl, Driftbewegung und Vektorlängen parameterabhängig; feste Plättchenbreite 10 mm.

HTML: `index.html`, elf Modelltests bestanden; Initialisierung, Animationsschritte, Verdopplung von n und Reset mit simuliertem DOM/Canvas geprüft. QR-Matrix erzeugt und Zieladresse per Decoder bestätigt. Browser-Praxistest und Pages-Veröffentlichung offen.
