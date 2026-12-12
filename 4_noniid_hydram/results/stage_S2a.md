
S2a client-part aggregator (seq, layer1)
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S0_seq_layer1_lr0.03_a0.1_s42 | 78.10 | 79.54 | 55.8 |
| S2a_agg_M0.5_layer1_a0.1_s42 | 79.22 | 79.81 | 53.9 |
| S2a_agg_M0.9_layer1_a0.1_s42 | 78.02 | 78.34 | 35.9 |
| S2a_agg_A0.003_layer1_a0.1_s42 | 74.22 | 74.01 | 47.0 |
| S2a_agg_A0.01_layer1_a0.1_s42 | 76.72 | 77.49 | 46.3 |

S2a hydra / cycle
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S2a_hydra_h1_layer1_a0.1_s42 | 77.88 | 78.34 | 50.7 |
| S2a_hydra_h2_layer1_a0.1_s42 | 78.70 | 78.75 | 56.7 |
| S2a_cycle_layer1_a0.1_s42 | 80.82 | 80.94 | 57.9 |

SELECTED: {'best_agg': 'M0.5', 'best_head': 2}
