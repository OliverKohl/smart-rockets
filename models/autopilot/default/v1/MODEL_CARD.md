# Model Card: autopilot / default

- Run: `autopilot-main`, seed 7
- Method: genetic algorithm (island model, SBX, polynomial mutation); no machine learning, no neural network
- Generations: 150, islands 4 x 50

## Metrics
- best_fitness_final: 737.8273
- convergence_gain: -214.9230
- deterministic: 1.0000
- first_generation_landing_rate: 0.2750
- generations: 150.0000
- random_search_budget: 1000.0000
- random_search_test_landing_rate: 0.3000
- test_landing_rate: 0.5600
- test_landing_rate_high: 0.6533
- test_landing_rate_low: 0.4623
- test_levels: 100.0000
- test_mean_score: 756.6946
- test_mean_time: 13.1833
- train_seconds: 0.0069
- validation_landing_rate: 0.5000

## Gates
- PASS test_landing_rate: 0.560 (threshold 0.450)
- PASS test_landing_rate_lower_bound: 0.462 (threshold 0.350)
- PASS test_mean_score: 756.695 (threshold 500.000)
- PASS improvement_over_first_generation: 0.225 (threshold 0.050)
- PASS beats_random_search: 0.260 (threshold 0.000)
- PASS deterministic: 1.000 (threshold 1.000)

## Limits
- Autopilot: tested on procedurally generated levels (seed sets validation/test); obstacles are rectangular and the physics are fixed.
- Flight plan: valid only for its training level and not robust against changes.
