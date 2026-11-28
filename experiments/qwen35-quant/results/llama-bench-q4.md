| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen35 4B IQ4_XS - 4.25 bpw    |   2.30 GiB |     4.21 B | ROCm       |  99 |           pp512 |     7562.54 ± 537.69 |
| qwen35 4B IQ4_XS - 4.25 bpw    |   2.30 GiB |     4.21 B | ROCm       |  99 |          pp2048 |      7677.73 ± 44.58 |
| qwen35 4B IQ4_XS - 4.25 bpw    |   2.30 GiB |     4.21 B | ROCm       |  99 |           tg128 |        141.91 ± 1.53 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | ROCm       |  99 |           pp512 |     6644.98 ± 247.84 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | ROCm       |  99 |          pp2048 |      6644.66 ± 19.33 |
| qwen35 4B Q4_K - Medium        |   2.54 GiB |     4.21 B | ROCm       |  99 |           tg128 |        135.06 ± 0.21 |
| qwen35 4B Q4_K - Medium        |   2.70 GiB |     4.21 B | ROCm       |  99 |           pp512 |     6718.24 ± 274.56 |
| qwen35 4B Q4_K - Medium        |   2.70 GiB |     4.21 B | ROCm       |  99 |          pp2048 |      6774.80 ± 25.11 |
| qwen35 4B Q4_K - Medium        |   2.70 GiB |     4.21 B | ROCm       |  99 |           tg128 |        131.85 ± 0.76 |

build: 4c73444 (50)
