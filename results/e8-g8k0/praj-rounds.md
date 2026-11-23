Tokens per round = output tokens / rounds, pooled over the prompts that both arms hold (no grading).

| Set | Prompts | base tok/round | g8k0 tok/round | Ratio | Rounds base -> g8k0 | Mean tokens | Same output | Completed base / g8k0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm8k | 1319 | 6.246 | 6.402 | 1.025 | 63834 -> 62296 | 302 -> 302 | 11 | 1317 / 1315 |
| math500 | 500 | 7.835 | 8.223 | 1.049 | 50463 -> 48629 | 791 -> 800 | 5 | 443 / 430 |
| humaneval | 164 | 6.545 | 6.585 | 1.006 | 11104 -> 10751 | 443 -> 432 | 0 | 162 / 162 |
| mbpp | 257 | 5.847 | 6.064 | 1.037 | 14507 -> 14357 | 330 -> 339 | 2 | 255 / 252 |
| all | 2240 | 6.801 | 7.032 | 1.034 | 139908 -> 136033 | 425 -> 427 | 18 | 2177 / 2159 |
