#!/usr/bin/env python3
"""Rigorous deterministic grader & report generator for full_eval_suite.json.gz:
  - Part A:  Per-token PPL, paired 95% CI, Top-1 agreement (all ~493K tok),
             Top-5 recall & KL5 (~262K tok), + 8K long-context quartile drift analysis
  - Part B1: MMLU-Pro (500, 10-way) + Belebele-PL (300, 4-way) with McNemar exact p-value & KL
  - Part B2: HumanEval (164/164) real isolated subprocess unit-test pass@1
  - Part B3: MATH-500 Hard (25x L4 + 25x L5) balanced \\boxed{} + SymPy/numeric equivalence grader
  - Part B4: Polish Hard 20 (CJK leakage, EN code-switching phrase detector, 5 objective logic/math)
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

try:
    import sympy
    from sympy.parsing.latex import parse_latex
    HAS_SYMPY_LATEX = True
except Exception:
    HAS_SYMPY_LATEX = False
    try:
        import sympy
    except Exception:
        sympy = None  # type: ignore

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
# Strict English function/glue words that should NEVER appear inside natural Polish prose
EN_STOP_WORDS = {
    "the", "and", "with", "from", "that", "this", "these", "those", "which", "where",
    "when", "while", "because", "therefore", "however", "although", "through", "between",
    "during", "using", "based", "provides", "allows", "means", "such", "into", "about",
    "over", "under", "without", "within", "three", "two", "four", "voltage", "levels",
    "other", "each", "every", "some", "many", "more", "most", "less", "only", "also",
    "can", "will", "would", "should", "could", "have", "has", "been", "being", "are",
    "were", "was", "not", "but", "for", "your", "their", "our", "its", "they", "them",
    "than", "then", "thus", "hence", "here", "there", "instead", "rather", "actually",
}
WORD_RE = re.compile(r"\b[A-Za-ząćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}\b")


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # sum_{i=0..k} C(n, i) * 2^-n
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def quantile(s: list[float], q: float) -> float:
    if not s:
        return float("nan")
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo)


def kl_from_lp_dicts(lr: dict[str, float], lc: dict[str, float]) -> tuple[float | None, float, int]:
    shared = [k for k in lr if k in lc]
    if not shared:
        return None, 0.0, 0
    rp_all = {k: math.exp(v) for k, v in lr.items()}
    mass_all = sum(rp_all.values())
    zr = sum(rp_all[k] for k in shared)
    zc = sum(math.exp(lc[k]) for k in shared)
    if zr <= 0.0 or zc <= 0.0:
        return None, 0.0, len(shared)
    kl = 0.0
    for k in shared:
        p = rp_all[k] / zr
        q = math.exp(lc[k]) / zc
        if p > 0.0 and q > 0.0:
            kl += p * math.log(p / q)
    return max(0.0, kl), (zr / mass_all if mass_all > 0 else 0.0), len(shared)


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the block defining entry_point; otherwise longest block
        code = next((b for b in blocks if f"def {entry_point}" in b), max(blocks, key=len))
    else:
        code = text
    # Prepend original prompt if extracted defines entry_point so all imports & helper defs exist,
    # while the candidate's def overrides the stub cleanly.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        return prompt + "\n\n" + code
    # Otherwise candidate returned only indented function body
    return prompt + code


def _limit_child() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    except Exception:
        pass


def run_humaneval_one(task: dict, gen_text: str, tmpdir: str) -> tuple[bool, str]:
    code = extract_python_code(gen_text, task["prompt"], task["entry_point"])
    script = f"{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", script],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=5.0,
            preexec_fn=_limit_child,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if r.returncode == 0:
            return True, "ok"
        err = (r.stderr or r.stdout or "").strip().splitlines()
        return False, (err[-1][:120] if err else f"rc={r.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, f"RunnerError:{e}"


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed")
    if idx == -1:
        idx = text.rfind(r"\fbox")
    if idx == -1:
        return None
    j = text.find("{", idx)
    if j == -1:
        # Handle \boxed 5 shorthand
        m = re.match(r"\\boxed\s+([^\s$,.]+)", text[idx:])
        return m.group(1) if m else None
    depth = 0
    for k in range(j, len(text)):
        ch = text[k]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k].strip()
    return None


def norm_latex(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(r"\;", "").replace(r"\:", "").replace(r"\ ", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("−", "-").replace("–", "-")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ", "", s)
    s = s.replace(r"\circ", "").replace("°", "")
    # Strip trailing unit annotations like \text{ gallons}, \text{ degrees}, \text{ cm}, etc.
    s = re.sub(
        r"\\text\{\s*(?:gallons?|liters?|meters?|metres?|cm|mm|km|m|ft|feet|inch(?:es)?|miles?|yards?|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|years?|dollars?|cents?|degrees?|units?|sq\.?\s*units?|students?|ways?|people|boys?|girls?|apples?|eggs?|marbles?|books?|points?|coins?|percent)\s*\}\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{([^}]*)\}", r"\1", s)
    s = re.sub(r"^\((.*)\)$", r"\1", s) if "," not in s else s
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac([0-9a-zA-Z])\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Remove thousands commas inside numbers like 24,502,500 or 24{,}502{,}500
    s = s.replace("{,}", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Strip trailing period/percent text noise only carefully
    s = s.replace(r"\%", "%")
    s = re.sub(r"\s+", "", s)
    # Strip outer trailing common unit words (keep %)
    s = s.rstrip(".")
    return s


def latex_to_sympy(expr_str: str):
    if sympy is None:
        return None
    s = expr_str.strip()
    if HAS_SYMPY_LATEX:
        try:
            return parse_latex(s)
        except Exception:
            pass
    # Simple recursive fallback for \frac{a}{b}, \sqrt{a}, \pi, ^
    t = norm_latex(s)
    t = t.replace(r"\pi", "pi").replace(r"\infty", "oo")
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", t)
        if not m:
            break
        t = t[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + t[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", t)
        if not m:
            break
        t = t[: m.start()] + f"sqrt({m.group(1)})" + t[m.end() :]
    t = t.replace("^", "**")
    t = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", t)
    t = re.sub(r"(\))([a-zA-Z0-9(])", r"\1*\2", t)
    try:
        return sympy.sympify(t)
    except Exception:
        return None


def math_equiv(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    # Strip leading "x = " if gold has no "="
    p0 = pred.strip()
    g0 = gold.strip()
    if "=" not in g0 and "=" in p0:
        p0 = p0.split("=")[-1].strip()
    np = norm_latex(p0)
    ng = norm_latex(g0)
    if np == ng or np.lower() == ng.lower():
        return True
    # Strip trailing % if both or one has it in percent word problems
    if np.rstrip("%") == ng.rstrip("%") and (np.endswith("%") or ng.endswith("%")):
        return True
    # Strip base subscript formatting like 123_8 vs 123_{8}
    if re.sub(r"_\{([^}]+)\}", r"_\1", np) == re.sub(r"_\{([^}]+)\}", r"_\1", ng):
        return True
    # Tuple / interval / comma-separated list check
    if "," in np and "," in ng:
        # Remove matching outer parens/brackets if same shape
        p_in, g_in = np, ng
        if p_in[0] == g_in[0] and p_in[-1] == g_in[-1] and p_in[0] in "([{" and p_in[-1] in ")]}":
            p_in, g_in = p_in[1:-1], g_in[1:-1]
        ps = [x.strip() for x in p_in.split(",")]
        gs = [x.strip() for x in g_in.split(",")]
        if len(ps) == len(gs) and all(math_equiv(a, b) for a, b in zip(ps, gs)):
            return True
    # SymPy symbolic + numeric equivalence
    if sympy is not None:
        sp = latex_to_sympy(p0)
        sg = latex_to_sympy(g0)
        if sp is not None and sg is not None:
            try:
                if sp == sg:
                    return True
                diff = sympy.simplify(sp - sg)
                if diff == 0:
                    return True
                val = complex(diff.evalf(30))
                if abs(val) < 1e-9:
                    return True
            except Exception:
                pass
    return False


def detect_en_codeswitch(pid: str, text: str) -> list[str]:
    """Return snippets with >=2 consecutive English function words or suspicious isolated EN glue."""
    if pid == "pl_trans_en_pl":
        # Ignore if model quotes the source sentence inside quotes
        pass
    words = [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]
    hits: list[str] = []
    # Check runs of >= 2 English stop/ASCII words where at least 1 is in EN_STOP_WORDS
    n = len(words)
    i = 0
    while i < n:
        w = words[i][0].lower()
        if w in EN_STOP_WORDS:
            # Skip single 'for'/'can'/'not' inside backtick code if any; otherwise flag run >=2 EN words
            j = i + 1
            while j < n and words[j][0].isascii() and (words[j][0].lower() in EN_STOP_WORDS or len(words[j][0]) >= 3):
                # Stop if clearly a Polish ASCII word? Only extend if next is also in EN_STOP_WORDS or sandwiched
                if words[j][0].lower() in EN_STOP_WORDS:
                    j += 1
                elif j + 1 < n and words[j + 1][0].lower() in EN_STOP_WORDS:
                    j += 2
                else:
                    break
            # Flag either >=2 stop words in close span or unmistakable single stop word like 'using','because','which','therefore','between','through','without','however','although'
            strong = {"using", "because", "which", "therefore", "between", "through", "without", "however", "although", "voltage", "levels", "provides", "allows", "instead", "rather"}
            if j - i >= 2 or w in strong:
                s0 = max(0, words[i][1] - 20)
                e0 = min(len(text), words[min(j - 1, n - 1)][2] + 25)
                hits.append(text[s0:e0].replace("\n", " "))
                i = j
                continue
        i += 1
    return hits


def grade_pl_objective(pid: str, text: str, expected: str) -> bool:
    tl = text.lower()
    m = re.search(r"odpowied[źz]\s*:\s*([^\n]+)", tl)
    target = m.group(1) if m else tl[-160:]
    if pid == "pl_logic_rycerze":
        return ("a=rycerz" in target.replace(" ", "") or "a = rycerz" in target or "a: rycerz" in target or ("a" in target and "rycerz" in target and "b" in target and ("łgarz" in target or "lgarz" in target) and target.find("rycerz") < target.find("łgarz" if "łgarz" in target else "lgarz")))
    # Numeric match
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", target)
    if not nums:
        return False
    return nums[0].replace(",", ".") in (expected, f"{expected}.0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="./full_eval_suite.json.gz")
    ap.add_argument("--ref", default="./full_results_bf16_b200.json.gz")
    ap.add_argument("--cmp", default="./full_results_runG2.json.gz")
    ap.add_argument("--out", default="./full_eval_report.txt")
    ap.add_argument("--json-out", default="./full_eval_summary.json")
    args = ap.parse_args()

    suite = json.loads(gzip.decompress(Path(args.suite).read_bytes()).decode("utf-8"))
    ref = json.loads(gzip.decompress(Path(args.ref).read_bytes()).decode("utf-8"))
    cmp_d = json.loads(gzip.decompress(Path(args.cmp).read_bytes()).decode("utf-8"))

    lines: list[str] = []
    def p(s: str = "") -> None:
        lines.append(s)

    summary: dict = {"ref_meta": ref.get("meta", {}), "cmp_meta": cmp_d.get("meta", {}), "ppl": {}, "mc": {}, "humaneval": {}, "math500_hard": {}, "polish_hard": {}}

    p("=" * 116)
    p("QWEN4-35B-A3B FULL PUBLIC QUALITY BENCHMARK: ORIGINAL BF16 (Modal B200) vs RUN G2 (RTX 5090)")
    p("=" * 116)
    p(f"Reference : {ref['label']} | model={ref['model']} | eval_wall={ref['eval_wall_s']}s | meta={ref.get('meta')}")
    p(f"Candidate : {cmp_d['label']} | model={cmp_d['model']} | eval_wall={cmp_d['eval_wall_s']}s | workers={cmp_d.get('workers')}")
    p()
    p("Execution precision path notes:")
    p("  - Part A (PPL echo=True, ctx=2048/8192): Run G2 uses Cutlass W8A8 dynamic per-token FP8 on dense layers + lm_head.")
    p("  - Part B1 (MMLU-Pro / Belebele-PL 1-tok MC): prefill W8A8 -> final logit FP8 + NVFP4 MoE + FP8 PLE.")
    p(f"  - Part B2-B4 (HumanEval / MATH-500 / Polish-20, gen_workers={cmp_d.get('workers',{}).get('gen')}): M <= 16 <= 24 -> 100% Triton W8A16 (BF16 act) + DFlash2!")
    p()

    # =========================================================================
    # PART A: PERPLEXITY & LOGPROB DRIFT
    # =========================================================================
    p("-" * 116)
    p("PART A — EXACT PER-TOKEN PERPLEXITY & TOP-5 LOGPROB DRIFT (493,351 total scored tokens; 427,823 unique 2K tokens)")
    p("-" * 116)
    hdr = (
        f"{'Domain':18s} {'N':>7s} | {'PPL BF16':>8s} {'PPL G2':>8s} {'dPPL':>8s} {'dPPL%':>7s} {'95% CI%':>17s} {'t':>6s} | "
        f"{'med|d|':>6s} {'p95|d|':>6s} | {'Top1%':>6s} {'G2@5%':>6s} {'KL5':>7s} {'d>1/d<-1':>11s}"
    )
    p(hdr)
    p("-" * len(hdr))

    u_ref_sum = 0.0
    u_cmp_sum = 0.0
    u_ds: list[float] = []
    u_top1_eq = 0
    u_n = 0
    u_g2_5 = 0
    u_bf_5 = 0
    u_t5_n = 0
    u_kl_sum = 0.0
    u_kl_n = 0
    u_cov_sum = 0.0
    u_sh_sum = 0
    u_gt1 = 0
    u_lt1 = 0

    for dom in ("wikitext2_test", "pl_wiki", "python_csn", "wikitext2_long8k"):
        rd = ref["ppl"][dom]
        cd = cmp_d["ppl"][dom]
        scale = float(rd["scale"])
        rn_q = rd["nlls_q"]
        cn_q = cd["nlls_q"]
        assert len(rn_q) == len(cn_q), f"len mismatch {dom}"
        rv = rd["vocab"]
        cv = cd["vocab"]
        rt1 = rd["top1_i"]
        ct1 = cd["top1_i"]

        ds: list[float] = []
        abs_ds: list[float] = []
        top1_eq = 0
        gt1 = 0
        lt1 = 0
        for i in range(len(rn_q)):
            if rn_q[i] < -1000000 or cn_q[i] < -1000000:
                continue
            rval = rn_q[i] / scale
            cval = cn_q[i] / scale
            d = cval - rval
            ds.append(d)
            abs_ds.append(abs(d))
            if d > 1.0:
                gt1 += 1
            elif d < -1.0:
                lt1 += 1
            rs = rv[rt1[i]] if rt1[i] >= 0 else None
            cs = cv[ct1[i]] if ct1[i] >= 0 else None
            if rs == cs:
                top1_eq += 1

        n = len(ds)
        mean_d = sum(ds) / n
        var_d = sum((x - mean_d) ** 2 for x in ds) / (n - 1)
        se_d = math.sqrt(var_d / n)
        t_stat = mean_d / se_d if se_d > 0 else 0.0
        ci_lo = 100.0 * (math.exp(mean_d - 1.96 * se_d) - 1.0)
        ci_hi = 100.0 * (math.exp(mean_d + 1.96 * se_d) - 1.0)
        s_abs = sorted(abs_ds)

        # Top-5 metrics on common stored chunks
        g2_5 = bf_5 = t5_n = kl_n = sh_sum = 0
        kl_sum = cov_sum = 0.0
        for ckey in rd["top5_packed"]:
            if ckey not in cd["top5_packed"]:
                continue
            r_rows = rd["top5_packed"][ckey]
            c_rows = cd["top5_packed"][ckey]
            for rr, cr in zip(r_rows, c_rows):
                lr = {rv[rr[j]]: rr[j + 1] / scale for j in range(0, len(rr), 2) if rr[j] >= 0}
                lc = {cv[cr[j]]: cr[j + 1] / scale for j in range(0, len(cr), 2) if cr[j] >= 0}
                if not lr or not lc:
                    continue
                t5_n += 1
                r_top = rv[rr[0]]
                c_top = cv[cr[0]]
                if c_top in lr:
                    g2_5 += 1
                if r_top in lc:
                    bf_5 += 1
                kl, cov, sh = kl_from_lp_dicts(lr, lc)
                sh_sum += sh
                cov_sum += cov
                if kl is not None:
                    kl_sum += kl
                    kl_n += 1

        ppl_r = rd["ppl"]
        ppl_c = cd["ppl"]
        dppl = ppl_c - ppl_r
        dppl_pct = 100.0 * (ppl_c / ppl_r - 1.0)
        ci_str = f"[{ci_lo:+.2f}%,{ci_hi:+.2f}%]"
        p(
            f"{dom:18s} {n:7,d} | {ppl_r:8.4f} {ppl_c:8.4f} {dppl:+8.4f} {dppl_pct:+6.2f}% {ci_str:>17s} {t_stat:+6.2f} | "
            f"{quantile(s_abs,0.50):6.4f} {quantile(s_abs,0.95):6.4f} | "
            f"{100*top1_eq/n:5.2f}% {100*g2_5/t5_n:5.2f}% {kl_sum/kl_n:7.5f} {gt1:5d}/{lt1:<5d}"
        )
        summary["ppl"][dom] = {
            "n_scored": n,
            "n_top5": t5_n,
            "ppl_bf16": round(ppl_r, 4),
            "ppl_g2": round(ppl_c, 4),
            "dppl": round(dppl, 4),
            "dppl_pct": round(dppl_pct, 3),
            "ci95_pct": [round(ci_lo, 3), round(ci_hi, 3)],
            "t_stat": round(t_stat, 2),
            "mean_dnll": round(mean_d, 6),
            "med_abs_dnll": round(quantile(s_abs, 0.50), 5),
            "p95_abs_dnll": round(quantile(s_abs, 0.95), 5),
            "p99_abs_dnll": round(quantile(s_abs, 0.99), 5),
            "max_abs_dnll": round(s_abs[-1], 4),
            "top1_agree_pct": round(100.0 * top1_eq / n, 3),
            "g2_in_bf5_pct": round(100.0 * g2_5 / t5_n, 3),
            "bf_in_g2_5_pct": round(100.0 * bf_5 / t5_n, 3),
            "mean_shared_top5": round(sh_sum / t5_n, 3),
            "kl5": round(kl_sum / kl_n, 5),
            "cov5_pct": round(100.0 * cov_sum / t5_n, 2),
            "gt1": gt1,
            "lt1": lt1,
        }

        if dom != "wikitext2_long8k":
            u_ref_sum += rd["mean_nll"] * n
            u_cmp_sum += cd["mean_nll"] * n
            u_ds.extend(ds)
            u_top1_eq += top1_eq
            u_n += n
            u_g2_5 += g2_5
            u_bf_5 += bf_5
            u_t5_n += t5_n
            u_kl_sum += kl_sum
            u_kl_n += kl_n
            u_cov_sum += cov_sum
            u_sh_sum += sh_sum
            u_gt1 += gt1
            u_lt1 += lt1

    um = sum(u_ds) / u_n
    use = math.sqrt(sum((x - um) ** 2 for x in u_ds) / (u_n - 1) / u_n)
    ut = um / use
    uci_lo = 100.0 * (math.exp(um - 1.96 * use) - 1.0)
    uci_hi = 100.0 * (math.exp(um + 1.96 * use) - 1.0)
    us_abs = sorted(abs(x) for x in u_ds)
    up_r = math.exp(u_ref_sum / u_n)
    up_c = math.exp(u_cmp_sum / u_n)
    p("-" * len(hdr))
    p(
        f"{'UNIQUE_2K_TOTAL':18s} {u_n:7,d} | {up_r:8.4f} {up_c:8.4f} {up_c-up_r:+8.4f} {100*(up_c/up_r-1):+6.2f}% "
        f"{f'[{uci_lo:+.2f}%,{uci_hi:+.2f}%]':>17s} {ut:+6.2f} | "
        f"{quantile(us_abs,0.50):6.4f} {quantile(us_abs,0.95):6.4f} | "
        f"{100*u_top1_eq/u_n:5.2f}% {100*u_g2_5/u_t5_n:5.2f}% {u_kl_sum/u_kl_n:7.5f} {u_gt1:5d}/{u_lt1:<5d}"
    )
    summary["ppl"]["UNIQUE_2K_TOTAL"] = {
        "n_scored": u_n,
        "n_top5": u_t5_n,
        "ppl_bf16": round(up_r, 4),
        "ppl_g2": round(up_c, 4),
        "dppl": round(up_c - up_r, 4),
        "dppl_pct": round(100.0 * (up_c / up_r - 1.0), 3),
        "ci95_pct": [round(uci_lo, 3), round(uci_hi, 3)],
        "t_stat": round(ut, 2),
        "mean_dnll": round(um, 6),
        "top1_agree_pct": round(100.0 * u_top1_eq / u_n, 3),
        "g2_in_bf5_pct": round(100.0 * u_g2_5 / u_t5_n, 3),
        "bf_in_g2_5_pct": round(100.0 * u_bf_5 / u_t5_n, 3),
        "kl5": round(u_kl_sum / u_kl_n, 5),
        "cov5_pct": round(100.0 * u_cov_sum / u_t5_n, 2),
        "mean_shared_top5": round(u_sh_sum / u_t5_n, 3),
        "gt1": u_gt1,
        "lt1": u_lt1,
    }

    # Exact controlled 2K vs 8K on the SAME first 65,536 tokens of WikiText-2 + 8K position quartile drift!
    r2 = ref["ppl"]["wikitext2_test"]
    c2 = cmp_d["ppl"]["wikitext2_test"]
    sc = float(r2["scale"])
    first32_n = 32 * 2047
    r2_m = sum(r2["nlls_q"][:first32_n]) / first32_n / sc
    c2_m = sum(c2["nlls_q"][:first32_n]) / first32_n / sc
    p()
    p(
        f"Controlled NVFP4 QSA KV check (exact same first 65,536 WikiText-2 tok): "
        f"ctx=2048 -> BF16={math.exp(r2_m):.4f}, G2={math.exp(c2_m):.4f} ({100*(math.exp(c2_m-r2_m)-1):+.2f}%) | "
        f"ctx=8192 -> BF16={ref['ppl']['wikitext2_long8k']['ppl']:.4f}, G2={cmp_d['ppl']['wikitext2_long8k']['ppl']:.4f} "
        f"({100*(cmp_d['ppl']['wikitext2_long8k']['ppl']/ref['ppl']['wikitext2_long8k']['ppl']-1):+.2f}%)"
    )
    r8 = ref["ppl"]["wikitext2_long8k"]["nlls_q"]
    c8 = cmp_d["ppl"]["wikitext2_long8k"]["nlls_q"]
    q_stats = []
    for qi, (lo, hi) in enumerate([(0, 2047), (2047, 4095), (4095, 6143), (6143, 8191)], 1):
        qd = []
        qr = []
        qc = []
        for ch in range(8):
            base = ch * 8191
            for pos in range(lo, hi):
                rv_i = r8[base + pos] / sc
                cv_i = c8[base + pos] / sc
                qr.append(rv_i)
                qc.append(cv_i)
                qd.append(cv_i - rv_i)
        qm = sum(qd) / len(qd)
        q_str = f"Q{qi} ({lo+1}-{hi}): BF16={math.exp(sum(qr)/len(qr)):.3f} G2={math.exp(sum(qc)/len(qc)):.3f} dPPL={100*(math.exp(qm)-1):+.2f}%"
        q_stats.append(q_str)
    p("  8K position quartile drift: " + " | ".join(q_stats))
    summary["ppl"]["long8k_quartiles"] = q_stats

    # =========================================================================
    # PART B1: LOGPROB MULTIPLE CHOICE
    # =========================================================================
    p()
    p("-" * 116)
    p("PART B1 — LOGPROB MULTIPLE CHOICE (MMLU-Pro 500 10-way + Belebele-PL 300 4-way)")
    p("-" * 116)
    for bkey, bname in (("mmlu_pro", "MMLU-Pro (10-way)"), ("belebele_pl", "Belebele-PL (4-way)")):
        items = suite.get(bkey, [])
        if not items:
            continue
        rr_l = ref[bkey]
        cr_l = cmp_d[bkey]
        n = len(items)
        r_ok = c_ok = agree = both_ok = both_bad = r_only = c_only = 0
        kls: list[float] = []
        cat_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # n, r_ok, c_ok
        for it, rr, cr in zip(items, rr_l, cr_l):
            gold = it["answer"]
            rp, cp = rr["pred"], cr["pred"]
            ro = rp == gold
            co = cp == gold
            r_ok += int(ro)
            c_ok += int(co)
            agree += int(rp == cp)
            if ro and co:
                both_ok += 1
            elif not ro and not co:
                both_bad += 1
            elif ro and not co:
                r_only += 1
            else:
                c_only += 1
            kl, _, _ = kl_from_lp_dicts(rr["letter_lps"], cr["letter_lps"])
            if kl is not None:
                kls.append(kl)
            cat = it.get("category")
            if cat:
                cat_stats[cat][0] += 1
                cat_stats[cat][1] += int(ro)
                cat_stats[cat][2] += int(co)
        mp = mcnemar_exact_p(r_only, c_only)
        mkl = sum(kls) / len(kls) if kls else float("nan")
        p(
            f"  {bname:20s} n={n:3d} | BF16={r_ok:3d}/{n} ({100*r_ok/n:5.2f}%) | "
            f"G2={c_ok:3d}/{n} ({100*c_ok/n:5.2f}%) | delta={100*(c_ok-r_ok)/n:+5.2f} pp | "
            f"agree={100*agree/n:5.2f}% | flips BF✓G2✗={r_only} vs BF✗G2✓={c_only} (McNemar p={mp:.4f}) | KL={mkl:.4f}"
        )
        summary["mc"][bkey] = {
            "n": n, "bf16_ok": r_ok, "g2_ok": c_ok,
            "bf16_pct": round(100 * r_ok / n, 2), "g2_pct": round(100 * c_ok / n, 2),
            "delta_pp": round(100 * (c_ok - r_ok) / n, 2),
            "agree_pct": round(100 * agree / n, 2),
            "both_ok": both_ok, "both_bad": both_bad,
            "bf16_only": r_only, "g2_only": c_only,
            "mcnemar_p": round(mp, 4), "kl": round(mkl, 5),
        }
        if cat_stats:
            c_parts = [f"{c}:{ro}/{nn}→{co}/{nn}" for c, (nn, ro, co) in sorted(cat_stats.items())]
            p("    Per-category (BF16→G2): " + " | ".join(c_parts))

    # =========================================================================
    # PART B2: HUMANEVAL 164 REAL EXECUTABLE UNIT TESTS
    # =========================================================================
    p()
    p("-" * 116)
    p("PART B2 — HUMANEVAL FULL 164/164 (isolated subprocess execution, timeout=5s, temp=0.0, W8A16 decode)")
    p("-" * 116)
    he_tasks = suite["humaneval"]
    he_ref = ref["humaneval"]
    he_cmp = cmp_d["humaneval"]
    with tempfile.TemporaryDirectory() as td:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            r_res = list(ex.map(lambda pair: run_humaneval_one(pair[0], pair[1]["text"], td), zip(he_tasks, he_ref)))
            c_res = list(ex.map(lambda pair: run_humaneval_one(pair[0], pair[1]["text"], td), zip(he_tasks, he_cmp)))
    n_he = len(he_tasks)
    hr_ok = sum(1 for ok, _ in r_res if ok)
    hc_ok = sum(1 for ok, _ in c_res if ok)
    h_r_only = [t["task_id"] for t, (ro, _), (co, _) in zip(he_tasks, r_res, c_res) if ro and not co]
    h_c_only = [t["task_id"] for t, (ro, _), (co, _) in zip(he_tasks, r_res, c_res) if not ro and co]
    h_both_bad = [t["task_id"] for t, (ro, _), (co, _) in zip(he_tasks, r_res, c_res) if not ro and not co]
    h_exact = sum(1 for rr, cr in zip(he_ref, he_cmp) if rr["text"].strip() == cr["text"].strip())
    h_rtok = sum(rr["completion_tokens"] for rr in he_ref)
    h_ctok = sum(cr["completion_tokens"] for cr in he_cmp)
    h_mp = mcnemar_exact_p(len(h_r_only), len(h_c_only))
    p(
        f"  HumanEval pass@1 n={n_he} | BF16={hr_ok}/{n_he} ({100*hr_ok/n_he:5.2f}%) | "
        f"G2={hc_ok}/{n_he} ({100*hc_ok/n_he:5.2f}%) | delta={100*(hc_ok-hr_ok)/n_he:+5.2f} pp | "
        f"flips BF✓G2✗={len(h_r_only)} vs BF✗G2✓={len(h_c_only)} (McNemar p={h_mp:.4f}) | "
        f"exact_code_match={h_exact}/{n_he} | gen_tok BF16={h_rtok:,d} G2={h_ctok:,d}"
    )
    p(f"    BF16✓ G2✗ ({len(h_r_only)}): {h_r_only}")
    p(f"    BF16✗ G2✓ ({len(h_c_only)}): {h_c_only}")
    p(f"    Both✗     ({len(h_both_bad)}): {h_both_bad}")
    for tid in h_r_only[:10]:
        idx = next(i for i, t in enumerate(he_tasks) if t["task_id"] == tid)
        p(f"      [BF✓ G2✗] {tid}: G2_err={c_res[idx][1]}")
    for tid in h_c_only[:10]:
        idx = next(i for i, t in enumerate(he_tasks) if t["task_id"] == tid)
        p(f"      [BF✗ G2✓] {tid}: BF16_err={r_res[idx][1]}")
    summary["humaneval"] = {
        "n": n_he, "bf16_ok": hr_ok, "g2_ok": hc_ok,
        "bf16_pct": round(100 * hr_ok / n_he, 2), "g2_pct": round(100 * hc_ok / n_he, 2),
        "delta_pp": round(100 * (hc_ok - hr_ok) / n_he, 2),
        "bf16_only": h_r_only, "g2_only": h_c_only, "both_bad": h_both_bad,
        "mcnemar_p": round(h_mp, 4), "exact_code_match": h_exact,
        "bf16_tokens": h_rtok, "g2_tokens": h_ctok,
    }

    # =========================================================================
    # PART B3: MATH-500 HARD (25x L4 + 25x L5, enable_thinking=True)
    # =========================================================================
    p()
    p("-" * 116)
    p(f"PART B3 — MATH-500 HARD 50 (25x L4 + 25x L5, enable_thinking=True, max_tok=2560, sympy={sympy is not None}, latex_parser={HAS_SYMPY_LATEX})")
    p("-" * 116)
    m_tasks = suite["math500_hard"]
    m_ref = ref["math500_hard"]
    m_cmp = cmp_d["math500_hard"]
    mr_ok = mc_ok = mr_trunc = mc_trunc = 0
    m_r_only_rows, m_c_only_rows, m_both_bad_rows = [], [], []
    by_lvl = {4: [0, 0, 0], 5: [0, 0, 0]}
    for t, rr, cr in zip(m_tasks, m_ref, m_cmp):
        gold = t["answer"]
        rt = rr["text"]
        ct = cr["text"]
        r_ans_part = rt.split("</think>")[-1] if "</think>" in rt else rt
        c_ans_part = ct.split("</think>")[-1] if "</think>" in ct else ct
        rp = extract_last_boxed(r_ans_part) or extract_last_boxed(rt)
        cp = extract_last_boxed(c_ans_part) or extract_last_boxed(ct)
        ro = math_equiv(rp, gold)
        co = math_equiv(cp, gold)
        mr_ok += int(ro)
        mc_ok += int(co)
        mr_trunc += int(rr.get("finish_reason") == "length")
        mc_trunc += int(cr.get("finish_reason") == "length")
        lvl = t["level"]
        by_lvl[lvl][0] += 1
        by_lvl[lvl][1] += int(ro)
        by_lvl[lvl][2] += int(co)
        rec = (t["unique_id"], lvl, t["subject"], gold, rp, cp, rr["finish_reason"], cr["finish_reason"], rr["completion_tokens"], cr["completion_tokens"])
        if ro and not co:
            m_r_only_rows.append(rec)
        elif not ro and co:
            m_c_only_rows.append(rec)
        elif not ro and not co:
            m_both_bad_rows.append(rec)
    nm = len(m_tasks)
    m_mp = mcnemar_exact_p(len(m_r_only_rows), len(m_c_only_rows))
    m_rtok = sum(rr["completion_tokens"] for rr in m_ref)
    m_ctok = sum(cr["completion_tokens"] for cr in m_cmp)
    p(
        f"  MATH-500 Hard n={nm} | BF16={mr_ok}/{nm} ({100*mr_ok/nm:5.1f}%, trunc={mr_trunc}) | "
        f"G2={mc_ok}/{nm} ({100*mc_ok/nm:5.1f}%, trunc={mc_trunc}) | delta={100*(mc_ok-mr_ok)/nm:+5.1f} pp | "
        f"flips BF✓G2✗={len(m_r_only_rows)} vs BF✗G2✓={len(m_c_only_rows)} (McNemar p={m_mp:.4f}) | "
        f"gen_tok BF16={m_rtok:,d} G2={m_ctok:,d}"
    )
    for lvl in (4, 5):
        nn, ro, co = by_lvl[lvl]
        p(f"    Level {lvl}: BF16={ro}/{nn} ({100*ro/nn:.1f}%) | G2={co}/{nn} ({100*co/nn:.1f}%) | delta={100*(co-ro)/nn:+.1f} pp")
    for tag, rows in (("BF✓ G2✗", m_r_only_rows), ("BF✗ G2✓", m_c_only_rows), ("Both✗", m_both_bad_rows)):
        if rows:
            p(f"    --- {tag} ({len(rows)}) ---")
            for uid, lvl, subj, gold, rp, cp, rf, cf, rct, cct in rows:
                p(f"      L{lvl} {uid} ({subj}): gold={gold!r} | BF16={rp!r} ({rf},{rct}t) | G2={cp!r} ({cf},{cct}t)")
    summary["math500_hard"] = {
        "n": nm, "bf16_ok": mr_ok, "g2_ok": mc_ok,
        "bf16_pct": round(100 * mr_ok / nm, 1), "g2_pct": round(100 * mc_ok / nm, 1),
        "delta_pp": round(100 * (mc_ok - mr_ok) / nm, 1),
        "bf16_trunc": mr_trunc, "g2_trunc": mc_trunc,
        "by_level": by_lvl,
        "bf16_only": len(m_r_only_rows), "g2_only": len(m_c_only_rows),
        "both_bad": len(m_both_bad_rows), "mcnemar_p": round(m_mp, 4),
        "bf16_tokens": m_rtok, "g2_tokens": m_ctok,
    }

    # =========================================================================
    # PART B4: POLISH HARD 20 (CJK + EN CODE-SWITCHING + 5 OBJECTIVE LOGIC/MATH)
    # =========================================================================
    p()
    p("-" * 116)
    p("PART B4 — POLISH HARD 20 (CJK leakage, EN code-switching detector, 5 objective logic/math tasks)")
    p("-" * 116)
    pl_tasks = suite["polish_hard"]
    pl_ref = ref["polish_hard"]
    pl_cmp = cmp_d["polish_hard"]
    r_cjk_tot = c_cjk_tot = 0
    r_cs_prompts = c_cs_prompts = 0
    r_obj_ok = c_obj_ok = n_obj = 0
    cs_details: list[str] = []
    for t, rr, cr in zip(pl_tasks, pl_ref, pl_cmp):
        pid = t["id"]
        rcjk = len(CJK_RE.findall(rr["text"]))
        ccjk = len(CJK_RE.findall(cr["text"]))
        r_cjk_tot += rcjk
        c_cjk_tot += ccjk
        rcs = detect_en_codeswitch(pid, rr["text"])
        ccs = detect_en_codeswitch(pid, cr["text"])
        if rcs:
            r_cs_prompts += 1
            cs_details.append(f"      [BF16 CS] {pid}: {rcs}")
        if ccs:
            c_cs_prompts += 1
            cs_details.append(f"      [G2   CS] {pid}: {ccs}")
        if t.get("expected") is not None:
            n_obj += 1
            ro = grade_pl_objective(pid, rr["text"], t["expected"])
            co = grade_pl_objective(pid, cr["text"], t["expected"])
            r_obj_ok += int(ro)
            c_obj_ok += int(co)
            if not (ro and co):
                cs_details.append(f"      [PL OBJ ] {pid} exp={t['expected']!r}: BF16={ro} ({rr['text'][-80:].replace(chr(10),' ')!r}) | G2={co} ({cr['text'][-80:].replace(chr(10),' ')!r})")
    p(
        f"  Polish Hard n={len(pl_tasks)} | CJK chars: BF16={r_cjk_tot} vs G2={c_cjk_tot} | "
        f"EN code-switch prompts flagged: BF16={r_cs_prompts}/20 vs G2={c_cs_prompts}/20 | "
        f"Objective logic/math: BF16={r_obj_ok}/{n_obj} vs G2={c_obj_ok}/{n_obj}"
    )
    for ln in cs_details:
        p(ln)
    summary["polish_hard"] = {
        "n": len(pl_tasks), "bf16_cjk": r_cjk_tot, "g2_cjk": c_cjk_tot,
        "bf16_cs_flagged": r_cs_prompts, "g2_cs_flagged": c_cs_prompts,
        "obj_n": n_obj, "bf16_obj_ok": r_obj_ok, "g2_obj_ok": c_obj_ok,
    }

    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report, end="")
    print(f"\n[Saved report -> {args.out} | summary -> {args.json_out}]")


if __name__ == "__main__":
    main()
