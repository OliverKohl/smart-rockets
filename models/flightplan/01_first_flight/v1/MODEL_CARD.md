# Model Card: flightplan / 01_first_flight

- Run: `flightplan-main`, seed 3
- Method: genetic algorithm (island model, SBX, polynomial mutation); no machine learning, no neural network
- Generations: 150, islands 4 x 75

## Metrics
- best_fitness_final: 1259.7228
- convergence_gain: 372.3099
- deterministic: 1.0000
- generations: 150.0000
- landed: 1.0000
- score: 1259.7228
- time: 11.4000
- train_seconds: 11.9357

## Gates
- PASS lands_on_level: 1.000 (threshold 1.000)
- PASS min_score: 1259.723 (threshold 1000.000)
- PASS convergence: 372.310 (threshold 0.000)
- PASS deterministic: 1.000 (threshold 1.000)

## Limits
- Autopilot: tested on procedurally generated levels (seed sets validation/test); obstacles are rectangular and the physics are fixed.
- Flight plan: valid only for its training level and not robust against changes.
