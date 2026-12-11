# Magnetfeld einer Spule

Start: `python lange_spule.py` (numpy, matplotlib). Modelltests: `python lange_spule.py --test`.

Zwei Modelle: endliche Luftspule (axial analytisch, Längsschnitt numerische Biot-Savart-Integration über gleichmäßig verteilte Windungen); ideale lange Spule mit linearem Kern (B = μ₀ μᵣ NI/l, nur Innenfeld). Permeabilität logarithmisch 1–10000, nur im Kernmodell aktiv. Keine magnetische Sättigung oder Entmagnetisierung modelliert. Hallsonde entlang der Achse per Maus/Regler, sechs Diagramme, Vergleich mit idealer Luftspule. Stromrichtungswechsel, Dezimalkomma, mT/cm. Windungssymbole schematisch; Feldquerschnitt in unmittelbarer Nähe der Wicklung maskiert.

Status: Python implementiert; zwölf Modelltests enthalten, Ausführung und grafischer Praxistest offen. HTML nach Freigabe.

Überarbeitung: Feldlinien als Konturen der magnetischen Flussfunktion; Richtungsanzeige bei Stromumkehr; μᵣ wird beim Wechsel zur Luftspule auf 1 zurückgesetzt. HTML: zehn Modelltests bestanden; Modellwechsel und Permeabilitätsreset mit simuliertem DOM/Canvas getestet. QR-Matrix erzeugt und per Decoder geprüft. Browser-Praxistest offen.
