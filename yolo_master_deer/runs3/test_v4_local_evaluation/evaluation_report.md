# runs3 test evaluation

Each checkpoint was evaluated on the test list matching its split seed. The two training seeds for a split share that split's test set.

| Run | Split seed | Train seed | Images | mAP50-95 | mAP50 | Precision | Recall | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| compare_master_split123_train2026 | 123 | 2026 | 561 | 0.660415 | 0.967905 | 0.961086 | 0.938619 | ok |
| compare_master_split123_train2027 | 123 | 2027 | 561 | 0.676923 | 0.969663 | 0.960494 | 0.932721 | ok |
| compare_master_split42_train2026 | 42 | 2026 | 561 | 0.667896 | 0.981898 | 0.947696 | 0.944161 | ok |
| compare_master_split42_train2027 | 42 | 2027 | 561 | 0.679107 | 0.978628 | 0.974162 | 0.954094 | ok |
| compare_master_split88_train2026 | 88 | 2026 | 561 | 0.653932 | 0.968929 | 0.963570 | 0.925466 | ok |
| compare_master_split88_train2027 | 88 | 2027 | 561 | 0.691860 | 0.977084 | 0.964356 | 0.941040 | ok |

## Test list hashes

- seed_123: source SHA-256 `07baf59a04588c69768147f5543676bb5ceaf5956df525a0cb74df1dad6e4847`, images 561
- seed_42: source SHA-256 `f534b7a92b6f17dfe1a4d59580d4f367f9dac3a14a8e7876a844d59214c65b77`, images 561
- seed_88: source SHA-256 `c410a29cc2454ae8c6e48524d4ba406e8a9994bc6adce8752c81cbb8793ef484`, images 561
