"""Put the real round example (site/assets/example-rounds.json) into the project page.

The JSON comes from scripts/project_page_example.py. This script replaces the text between
<!--EXAMPLE-START--> and <!--EXAMPLE-END--> in site/index.html with static HTML, so the page
needs no JavaScript and works from a file.

    python scripts/project_page_fill_example.py [--json site/assets/example-rounds.json] [--page site/index.html]
"""
import argparse
import html
import json
import re

START, END = "<!--EXAMPLE-START-->", "<!--EXAMPLE-END-->"


def tok(t):
    cls = ' class="own"' if t.get("own") else ""
    return f"<span{cls}>{html.escape(t['t'])}</span>" if t["t"] else ""


def strip_svg(rounds, n_max):
    """One bar per round; bar height = tokens committed in that round (16 = full block)."""
    bars = "".join(f'<rect x="{i * 10 + 1}" y="{32 - 30 * len(r) / 16:.1f}" width="8" height="{30 * len(r) / 16:.1f}"/>'
                   for i, r in enumerate(rounds))
    return (f'<div class="strip"><svg viewBox="0 0 {n_max * 10} 32" preserveAspectRatio="none" role="img" '
            f'aria-label="Tokens committed in each of {len(rounds)} rounds">{bars}</svg></div>')


def arm_html(arm, title, hi, n_max):
    parts = [tok(arm["prefill_token"])]
    for i, rnd in enumerate(arm["rounds"]):
        inner = "".join(tok(t) for t in rnd if not t.get("end"))
        parts.append(f'<span class="r {"a" if i % 2 == 0 else "b"}">{inner}</span>')
    full = sum(1 for r in arm["rounds"] if len(r) == 16)
    meta = (f'{arm["output_tokens"]} tokens · {arm["n_rounds"]} rounds · '
            f'<b>{arm["tokens_per_round"]:.2f}</b> tokens per round · {full} full blocks of 16')
    return (f'<div class="ex{" hi" if hi else ""}"><h4>{title}</h4><div class="m">{meta}</div>'
            f'{strip_svg(arm["rounds"], n_max)}<div class="txt">{"".join(parts)}</div></div>')


def build(d):
    o, g = d["arms"]["original"], d["arms"]["guarded_rl"]
    s = d["stats"]
    rounds_cut = 1 - g["n_rounds"] / o["n_rounds"]
    n_max = max(o["n_rounds"], g["n_rounds"])
    return f"""
<p>Here is one GSM8K answer from the test run, decoded with the strict check. The bars show the tokens that each round committed (a full bar = 16). In the text, each shaded span is one round: the drafter guesses that the target kept, then one token that the target wrote itself (orange underline). Fewer, longer spans mean fewer passes of the target.</p>
<div class="ex-q"><b>Question (GSM8K test, problem {d["index"]}).</b> {html.escape(" ".join(d["question"].split()))} <span class="small">Correct answer: {html.escape(d["gold_answer"])}. Both models answer correctly.</span></div>
<div class="ex-grid">
{arm_html(o, "Original target", False, n_max)}
{arm_html(g, "Guarded RL target", True, n_max)}
</div>
<div class="ex-legend"><span><span class="sw" style="background:var(--ra)"></span><span class="sw" style="background:var(--rb)"></span>one round each</span><span><span class="sw" style="box-shadow:inset 0 -3px 0 var(--warn)"></span>token that the target wrote itself</span></div>
<p class="small" style="margin-top:12px">The guarded RL answer is {g["output_tokens"] - o["output_tokens"]} tokens longer, but it needs {o["n_rounds"] - g["n_rounds"]} round{"s" if o["n_rounds"] - g["n_rounds"] != 1 else ""} fewer ({rounds_cut:.0%} fewer). Tokens per round: x{s["chosen_ratio"]:.3f}. How we picked this answer: a fixed rule over {s["candidates"]} GSM8K problems where both answers are correct and have a similar length; the rule takes the problem at the 75th percentile of the gain. So this gain is larger than the average gain on GSM8K (x{s["pooled_gsm8k_ratio"]:.3f} over all {s["pooled_prompts"]:,} problems). Source: <code>site/assets/example-rounds.json</code>, made by <code>scripts/project_page_example.py</code>.</p>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="site/assets/example-rounds.json")
    ap.add_argument("--page", default="site/index.html")
    a = ap.parse_args()
    d = json.load(open(a.json, encoding="utf-8"))
    page = open(a.page, encoding="utf-8").read()
    pat = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if len(pat.findall(page)) != 1:
        raise SystemExit(f"expected one {START} ... {END} block in {a.page}")
    page = pat.sub(lambda _: START + build(d) + END, page)
    open(a.page, "w", encoding="utf-8").write(page)
    print(f"example {d['dataset']} {d['index']} written into {a.page}")


if __name__ == "__main__":
    main()
