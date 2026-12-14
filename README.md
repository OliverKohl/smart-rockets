# Smart Rockets – Genetische Algorithmen lernen fliegen

Ein kleines Raumfahrt-Spiel in **pygame-ce**, in dem ein Computergegner mit **genetischen
Algorithmen** trainiert wird – ohne Machine Learning, ohne neuronale Netze, ohne NEAT, ohne
PyTorch/scikit-learn. Verwendet werden nur `numpy`, `polars` und `pygame-ce`.

Du steuerst eine Rakete durch einen Hindernisparcours (Mauern, bewegliche Blöcke, Laser, Wind),
sammelst Treibstoffkapseln, fliegst durch Checkpoints und landest weich auf der Plattform.
Gibt es noch keinen trainierten Gegner, fliegst du **solo**. Sobald ein Champion in
`models/` liegt, trittst du im **Duell** gegen ihn an – gewertet werden Punkte und Zeit.

## Schnellstart

Voraussetzung: [uv](https://docs.astral.sh/uv/) (installiert bei Bedarf auch Python).

| | macOS / Linux | Windows (PowerShell) |
|---|---|---|
| Einrichten | `./run.sh setup` | `.\run.ps1 setup` |
| Spielen | `./run.sh play` | `.\run.ps1 play` |
| Training ansehen | `./run.sh train-view` | `.\run.ps1 train-view` |
| Automatisches Training + Pipeline | `./run.sh pipeline --promote` | `.\run.ps1 pipeline --promote` |
| Alles wie in der CI | `./run.sh ci` | `.\run.ps1 ci` |

`./run.sh help` bzw. `.\run.ps1 help` listet alle Befehle. Die Wrapper rufen nur `uv run …` auf;
die eigentliche Logik steckt im Python-CLI (`uv run smart-rockets --help`).

## Das Spiel

* **Steuerung:** `↑`/`W`/`Leertaste` Schub, `←`/`→` bzw. `A`/`D` drehen, `P` Pause, `R` neu
  starten, `Esc` zurück ins Menü. Menü: Pfeiltasten/WASD und `Enter`.
* **Wertung (für Mensch und Computer identisch):** 150 Punkte je Checkpoint, 100 je Kapsel;
  bei erfolgreicher Landung 1000 + 10 je Sekunde unter der Par-Zeit + 2 je Resttreibstoff
  + bis zu 100 für eine saubere Landung. Gleichstand entscheidet die Zeit.
* **Gegnerstufen:** *beginner*, *intermediate* und *expert* sind Genome aus verschiedenen
  Phasen desselben Trainings (früher Entwicklungsstand = schwächerer Gegner).
* **Level:** 8 handgebaute Kampagnen-Level (`levels/campaign/`) und zufällige, prozedural
  erzeugte Level (Schwierigkeit 1–5). Level sind TOML-Dateien und leicht selbst erweiterbar.
* **Replay:** der zuletzt gespielte Flug (inklusive Gegner) wird gespeichert und kann im Menü
  oder auf dem Ergebnisbildschirm (`V`) erneut abgespielt werden – die Simulation ist
  deterministisch.

## Die zwei Trainingsmodi

1. **Zuschauen (`train-view`)** – Die ganze Population (z. B. 200 Raketen) fliegt gleichzeitig.
   Farben zeigen die Herkunft (Elite, Kind, Migrant, Neustart). Geschwindigkeit ×1 bis Turbo
   (`←`/`→`), Pause (`Leertaste`), nächste Generation (`N`), Level wechseln (`Tab`).
   Zu sehen sind außerdem Fitnesskurve, Landequote, MAP-Elites-Archiv und das **Genom des
   besten Kindes** neben seinen Eltern (rot = mutiertes Gen). Beim Beenden wird ein Lauf in
   `runs/` gespeichert.
2. **Automatisch (`train` / `pipeline`)** – ohne Fenster, parallel auf mehreren Kernen, mit
   Checkpoints (`--max-seconds` + `--resume` für lange Läufe). Das ist auch der Weg für die CI.

```bash
./run.sh train --config configs/train_autopilot.toml --run-id mein-lauf
./run.sh train --config configs/train_autopilot.toml --set ga.generations=300 --set ga.island_size=80
./run.sh pipeline --config configs/train_autopilot.toml --promote   # trainieren, bewerten, Gates, Freigabe
```

## Konzepte: Gen, Genom, Phänotyp

* **Gen** – die kleinste vererbbare Einheit: ein benannter Zahlenwert mit festem Wertebereich,
  z. B. `att_kp` (Verstärkung des Lageregelers) in [1, 10].
* **Genom** – die geordnete Liste *aller* Gene eines Individuums (hier ein `numpy`-Vektor).
  Das Genom wird gekreuzt, mutiert und vererbt.
* **Phänotyp** – das Verhalten, das aus dem Genom entsteht: der Flug in der Simulation.
  Bewertet (Fitness) wird immer der Phänotyp, vererbt wird immer das Genom.

Es gibt zwei Genom-Typen:

| Typ | Genom | Gilt für | Zweck |
|---|---|---|---|
| **A: Flugplan** | 100 Segmente × (Schub, Drehen, Dauer) = 300 Gene | genau ein Level | Lehrbuchfall: man sieht, wie die Evolution eine Abfolge von Befehlen „erfindet" |
| **B: Autopilot** | 36 Gene eines regelbasierten Piloten (Abstände, Verstärkungen, Bremsprofil …) | beliebige Level | der Computergegner im Duell, trainiert über viele zufällige Level |

Der Autopilot nutzt klassische KI (A\*-Wegsuche auf einem Belegungsraster, acht Strahlen-
Sensoren, Prioritätsregeln, PD-Regler). **Gelernt** werden nur seine Konstanten – das Lernen
selbst passiert ausschließlich durch den genetischen Algorithmus.

### Bausteine des genetischen Algorithmus (alle selbst mit numpy implementiert)

* reellwertige Gene mit Grenzen; Crossover: SBX (Standard), BLX-α, uniform, ein-/zwei-Punkt
  (blockweise); Mutation: Polynomial Mutation, selbstanpassende Mutationsstärke
* Selektion: Turnier, Rang, Roulette; Elitismus
* Inselmodell mit Ringmigration, Neustart bei Stagnation
* Novelty Search (Verhaltensvielfalt statt nur „näher am Ziel") und MAP-Elites-Archiv
* memetische Nachbesserung per Hill Climbing (nur im Headless-Training)
* Curriculum über prozedurale Level (Schwierigkeit 1–5) und robuste Fitness
  `Mittelwert − λ · Standardabweichung` über mehrere Level
* deterministisch durch `numpy.random.Generator(PCG64)`: gleicher Seed → gleiches Ergebnis

## MLOps: alles ist in der Pipeline überprüfbar

`pipeline` führt aus: Determinismus-Test → Training → Bewertung auf getrennten Level-Sets
(Train: Seeds 0–999, Validierung: 1000–1199, Test: 2000–2199) → **Quality Gates**
(`configs/gates.toml`) → HTML-Bericht → Freigabe in die Registry.

Gates für den Autopilot (Schwellen siehe `configs/gates.toml`): Landequote auf ungesehenen
Test-Leveln samt unterer Grenze des 95-%-Wilson-Intervalls, mittlere Spielwertung, Verbesserung
gegenüber Generation 0, **Sieg über eine Zufallssuche mit gleichem Budget**, keine Regression
gegenüber dem bisherigen Champion, Determinismus. Beim Flugplan: muss sein Level lösen.

Artefakte:

* `runs/<id>/` – Manifest (Git-Commit, Konfiguration, Seeds), Metriken (`metrics.csv/parquet`),
  Checkpoints, `report.html`, `summary.json`
* `models/<art>/<schlüssel>/vN/` – freigegebene Champions (`champion.json` mit Genomen und
  Stufen-Snapshots, `MODEL_CARD.md`). Das Spiel lädt **ausschließlich** Champions aus `models/`.
* `guard` – prüft Abhängigkeiten und Imports und lässt die CI fehlschlagen, wenn ein
  ML-Framework auftaucht (torch, sklearn, neat, …).
* `benchmark` – Zufallssuche vs. einfacher GA vs. voller GA im direkten Vergleich.

Die CI (`azure-pipelines.yml`, **Azure DevOps**) führt auf Linux, macOS und Windows über dieselben
Wrapper `run.sh ci` / `run.ps1 ci` aus: ruff, mypy (strict), guard, pytest, Kampagnen-Check und
eine Smoke-Pipeline mit milden Gates. Per Parameter `runFullTraining` lässt sich zusätzlich das
volle Training samt strengen Gates starten; der Bericht wird als Pipeline-Artefakt veröffentlicht.
Mit dem Parameter `trainingPool` läuft diese Stufe wahlweise auf einem Microsoft-Agenten oder auf
einem selbst gehosteten Pool, z. B. auf dem OpenShift-Cluster (siehe `deploy/README.md`).

## Projektstruktur

```
src/smart_rockets/
  sim/        Physik (vektorisiert, 60 Hz), Level, Sensoren, Level-Generator
  planning/   Belegungsraster, A*, Distanzfelder
  agents/     Autopilot (Typ B), Flugplan (Typ A), Mensch, Bewerter für das Training
  ga/         Schema, Operatoren, Engine, Novelty, MAP-Elites, Fitness
  mlops/      Konfiguration, Tracker, Registry, Gates, Pipeline, Guard, Benchmark
  game/       pygame-Anwendung, Szenen, Rendering, Assets
configs/      Trainings-, Gate- und Smoke-Konfigurationen (TOML)
levels/       Kampagnen-Level
models/       freigegebene Champions
tests/        pytest (inkl. hypothesis) – Physik, GA, Agenten, MLOps, Spiel headless
```

Code, Bezeichner, Konfiguration und Ausgaben sind englisch; Docstrings und diese README deutsch.

## Assets

Alle Grafiken und Töne werden von `smart-rockets assets` selbst erzeugt (Bilder mit pygame,
Musik und Effekte per numpy-Synthese) und stehen unter **CC0**. Es sind keine fremden Dateien
enthalten.

## Aktueller Stand und Grenzen

* Der mitgelieferte Autopilot-Champion (Version 1, 32 Gene) landet auf unbekannten Test-Leveln in
  rund **56 %** (95-%-Intervall 46–65 %); die Zufallssuche mit gleichem Budget kommt auf 30 %.
  Die Gates in `configs/gates.toml` verlangen 70 % (untere Grenze 60 %). Das **Ziel ist noch nicht
  erreicht**: Der neue Autopilot (36 Gene, folgt einem Raum-Zeit-Plan, siehe unten) kam nach 900
  Generationen auf **64 %** (untere Grenze 54 %) und besteht die Gates daher nicht. Er wurde
  deshalb nicht freigegeben, die Gates wurden nicht aufgeweicht. Auf den Stufen 1–3 landet er
  meist, auf Stufe 5 (viele bewegliche Hindernisse und Laser) nur selten. Die Ursachen: der
  Treibstoff (ca. 19 s Schweben) reicht bei langen Wartepfaden nicht, und die Lageregelung
  schwingt bei scharfen Kurven des Plans, sodass Hindernisse gestreift werden. Mehr Generationen
  brachten kaum noch etwas (Plateau bei 64 %); der nächste Schritt wäre ein dynamisch
  realisierbarer Plan (Beschleunigungsgrenzen) und eine Regelung mit Vorsteuerung.
* **Raum-Zeit-Planer** (`planning/spacetime.py`): ein A\* über (Zelle, Zeit) plant einen Flug
  durch Wände, bewegliche Hindernisse und Laser inklusive Checkpoints und Kapseln. Der Autopilot
  nutzt diesen Plan als Referenz (Gene `track_gain`, `lead_s`, `trust_radius`, `plan_push`);
  Genome mit nur 32 Genen fliegen weiter ohne Plan.
* Der Flugplan-Champion löst nur Level `01_first_flight` und ist nicht robust gegen Änderungen.
* Bewegliche Hindernisse und Laser werden beim Planen nur über weiche Zusatzkosten und beim
  Fliegen über Sensoren berücksichtigt; Schwerkraftfelder gibt es nicht.
* Alle Hindernisse sind achsenparallele Rechtecke, die Physik ist fest.
* Training auf einer Maschine mit vielen Kernen ist deutlich schneller (`workers = 0` nutzt
  alle Kerne außer einem, höchstens 8).

## Entwicklung

```bash
./run.sh test      # pytest
./run.sh lint      # ruff + mypy
./run.sh format    # ruff format
./run.sh assets    # Bilder/Audio neu erzeugen
```
