Tokens per round = output tokens / rounds, pooled over the prompts that both arms hold (no grading).

| Set | Prompts | base tok/round | g8k0 tok/round | Ratio | Rounds base -> g8k0 | Mean tokens | Same output | Completed base / g8k0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 2 | 5.295 | 5.279 | 0.997 | 78 -> 86 | 206 -> 227 | 0 | 2 / 2 |
| math500 | 2 | 8.561 | 8.929 | 1.043 | 132 -> 126 | 565 -> 562 | 0 | 2 / 2 |
| humaneval | 2 | 5.868 | 5.944 | 1.013 | 151 -> 161 | 443 -> 478 | 0 | 2 / 2 |
| mbpp | 2 | 5.481 | 5.451 | 0.995 | 133 -> 113 | 364 -> 308 | 0 | 2 / 2 |
| all | 8 | 6.393 | 6.486 | 1.015 | 494 -> 486 | 395 -> 394 | 0 | 8 / 8 |
