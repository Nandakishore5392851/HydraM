| config | n | seeds | final val % | final TEST % | best val % | worst-class TEST % | class gap TEST |
|---|--:|---|--:|--:|--:|--:|--:|
| mode=fl, server_update=step, cut=layer1, alpha=0.1, lr=0.01, momentum=0.0, wd=0.0, schedule=const | 3 | 100,101,102 | 49.64 ± 1.58 | 50.27 ± 0.83 | 49.97 ± 1.29 | 10.17 ± 15.74 | 66.60 ± 19.67 |
| mode=split, server_update=seq, cut=layer2, alpha=0.1, lr=0.01, momentum=0.0, wd=0.0, schedule=const | 3 | 100,101,102 | 69.14 ± 4.27 | 69.61 ± 4.03 | 70.01 ± 4.92 | 24.43 ± 29.76 | 67.57 ± 30.05 |
