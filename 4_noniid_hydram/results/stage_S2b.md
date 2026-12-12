
S2b family: seq
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S0_seq_layer1_lr0.03_a0.1_s42 | 78.10 | 79.54 | 55.8 |
| S0b_seq_stem_lr0.03_a0.1_s42 | 80.48 | 80.57 | 64.4 |
| S0b_seq_layer2_lr0.03_a0.1_s42 | 74.94 | 74.38 | 44.8 |

S2b family: cycle
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S2a_cycle_layer1_a0.1_s42 | 80.82 | 80.94 | 57.9 |
| S2b_cycle_stem_a0.1_s42 | 82.64 | 82.42 | 62.0 |
| S2b_cycle_layer2_a0.1_s42 | 58.38 | 58.02 | 20.2 |

S2b family: hydra
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S2a_hydra_h2_layer1_a0.1_s42 | 78.70 | 78.75 | 56.7 |
| S2b_hydra_stem_a0.1_s42 | 81.02 | 81.44 | 56.1 |
| S2b_hydra_layer2_a0.1_s42 | 76.30 | 76.40 | 57.1 |

S2b family: agg
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S2a_agg_M0.5_layer1_a0.1_s42 | 79.22 | 79.81 | 53.9 |
| S2b_agg_stem_a0.1_s42 | 80.90 | 80.36 | 56.9 |
| S2b_agg_layer2_a0.1_s42 | 77.56 | 77.54 | 56.7 |

S2b family: combo
| run | final val % | final test % | worst-class val % |
|---|--:|--:|--:|
| S2b_combo_stem_a0.1_s42 | 81.28 | 80.94 | 61.8 |
| S2b_combo_layer1_a0.1_s42 | 79.06 | 79.60 | 55.6 |
| S2b_combo_layer2_a0.1_s42 | 78.68 | 79.03 | 59.2 |

mean val over the cuts: {'seq': 77.84, 'cycle': 73.95, 'hydra': 78.67, 'agg': 79.23, 'combo': 79.67}

SELECTED: {'best_method': 'combo', 'best_method_args': '--hydra_groups 5 --hydra_head_units 2 --client_agg FedAvgM --server_lr 1.0 --server_momentum 0.5'} (beats seq by >0.5: True)
