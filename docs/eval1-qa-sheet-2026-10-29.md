# Eval 1: question and answer sheet (29 October 2026)

Short answers in plain words. All speed numbers are from the RTX 3090.

## About the method

**1. Why does retraining the big model not work?**
Three reasons. (a) Only about 1 in 10 wrong guesses is a close call; 80% are clearly wrong. So even perfect training gains at most +5 to 9%. (b) What it learns does not carry over: on new problems it wins and loses about the same number of blocks (best +0.4%). (c) A trained model must decide before it sees the guess. Retraining all weights cut checks by 9%, but only with shorter, worse answers (-4.2 points, code -17 points).

**2. How does the new rule work?**
It keeps a guess that is not the big model's first choice if: (1) it is a close second (at most about 55 times less likely, a log-probability gap of 4); (2) at least one more guess after it also matches; (3) at most 2 per block and about 3 per 100 tokens. No training. It runs inside the same check.

**3. Why "55 times"?**
A gap of 4 in natural-log probability: e^4 = 55. 4 out of 5 wrong guesses fail this check.

**4. What is the 8-bit compression limit?**
8-bit compression of the weights changes the model's top choice on 2.8% of tokens, and people accept that as harmless. Our rule changes about 2.2 to 2.3 choices per 100 tokens, so it stays below that level.

## About the numbers

**5. Why is the speed gain (+10%) smaller than the tokens-per-check gain (+13%)?**
The speed test also includes chat (MT-Bench), where the gain is only about 6%. The +13% is on the four test sets with checked answers.

**6. Is -0.85 accuracy points acceptable?**
It is not statistically significant (95% range -2.0 to +0.3). For scale: running the same unchanged DFlash on another GPU moves accuracy by about 0.5 points, and by 1 to 3 points on single sets. I cannot yet prove the loss is below 1 point; the trade-off curve in Eval 2 will show the cost of each setting.

**7. Why does HumanEval (code) lose more?**
Code is fragile. One changed word early in the answer can change the whole solution. Six HumanEval tasks failed under every rule after the same accepted word in the first sentence. Plan: a stricter limit inside code.

**8. Did you tune on your test set?**
Partly, and I say so. The three settings came from saved runs on 160 benchmark prompts (32 per set). 2,112 of the 2,240 accuracy problems were not used. Only 3 to 4 settings were tried. The speed test uses the same 160 prompts. A check on fresh problems is the second study of the plan.

**9. Why greedy decoding only?**
The official DFlash evaluation uses greedy decoding, and greedy is the hardest case: any changed word is visible. Sampling is a possible later study.

**9b. Why is DFlash's accuracy not exactly the big model's accuracy?**
In theory it is the same: DFlash keeps only tokens that equal the big model's own first choice. In practice the GPU rounds 16-bit numbers slightly differently when it checks 16 tokens at once than when it writes one token at a time. This flips rare near-ties, and then the text goes another way. On the 3090, 129 of 192 speed-test outputs differ from the plain model somewhere (first difference usually after about 50 tokens). On 128 checked problems the accuracy difference was 0.8 points, not significant. The plain model was not run on all 2,240 problems (4 times slower). This is also the noise floor for my own accuracy comparisons.

## About other work

**10. Why not just improve the small model?**
I did: a better-trained small model keeps about 6% more guesses with identical answers. A first look on the 3090 today (1 timed pass, 160 prompts): better small model + rule = x1.16 over DFlash [1.13, 1.20], x1.06 over the rule alone. Its accuracy on all 2,240 problems is the first study of Eval 2. The project question is what the checking side can do, and the two add up.

**11. How is this different from ASD and Judge Decoding?**
ASD (2026) also accepts close seconds with 2 per block and a running limit. New here: the "worth it" check (1.5 times more checks saved per accepted guess), a limit set by 8-bit compression, and the first careful test on a block drafter with real speed and answers that do not get longer. Judge Decoding trains a judge; my trained judge was no better than the simple rule.

**12. Why not use a lossless method?**
Lossless changes on the big model's side are capped (slide 6). A lossless "tree of guesses" check is in the plan as the bigger lever.

## About the hardware (profiling)

**13. Where does the time go?**
On the 3090: one check takes 33.4 ms with normal DFlash and 33.6 ms with the rule (+0.3%). One token of the big model alone takes 25.4 ms. So one check costs about 1.3 normal steps but produces 6.8 to 7.7 tokens.

**14. What about batch sizes above 1?**
Not measured yet. With more requests at once the GPU becomes busier and speculative decoding usually gains less. This is in the profiling study.

**15. Memory?**
About 9 GB of GPU memory per run (weights 8.5 GB). It fits on one 24 GB RTX 3090.
