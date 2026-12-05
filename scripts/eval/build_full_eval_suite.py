#!/usr/bin/env python3
"""Build a deterministic, reproducible, publication-grade benchmark suite comparing
original unquantized Qwen/Qwen4-35B-A3B (BF16) vs local Run G2 (RTX 5090).

100% public Hugging Face datasets fetched via datasets-server.huggingface.co (zero auth,
zero hardcoded tokens, zero pyarrow/datasets dependency), pre-tokenized with the exact
Qwen4-35B-A3B tokenizer so prompt token IDs and chat templates match 100% bit-for-bit.

Suite contents:
  Part A — Perplexity & Top-5 Logprob Drift (~470K scored tokens):
    1. wikitext2_test    : FULL official Salesforce/wikitext (wikitext-2-raw-v1, test), ctx=2048
    2. pl_wiki           : 32 x 2048 = 65,504 scored tok from wikimedia/wikipedia (20231101.pl)
    3. python_csn        : 32 x 2048 = 65,504 scored tok from claudios/code_search_net (python, test)
    4. wikitext2_long8k  : 8 x 8192 = 65,528 scored tok from WikiText-2 test (stresses NVFP4 QSA KV + GDN!)
  Part B1 — Logprob Multiple-Choice (exact choice-letter logprobs + KL):
    5. mmlu_pro_500      : 500 stratified 10-option hard questions from TIGER-Lab/MMLU-Pro (test)
    6. belebele_pl_300   : 300 Polish reading-comprehension 4-option questions (if accessible; else skipped)
  Part B2 — Executable Code Generation (temp=0.0, real unit tests pass@1):
    7. humaneval_164     : ALL 164 official openai/openai_humaneval tasks
  Part B3 — Hard Competition Math (temp=0.0, enable_thinking=True, exact boxed match):
    8. math500_hard_50   : 50 hardest HuggingFaceH4/MATH-500 tasks (25x Level 4 + 25x Level 5, stratified by subject)
  Part B4 — Polish Quality, Reasoning & Anti-Leakage Suite (temp=0.0):
    9. polish_hard_20    : 20 diverse hard Polish prompts (EN code-switching, CJK leakage, logic/grammar/tech/law)
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_TOKENIZER = "Qwen/Qwen4-35B-A3B"
DEFAULT_OUT = "./full_eval_suite.json.gz"
DEFAULT_SEED = 42


def fetch_json(url: str, retries: int = 6, timeout: int = 30) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen4-eval-suite/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise
            wait = min(16.0, 0.8 * (2**attempt))
            time.sleep(wait)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(16.0, 0.8 * (2**attempt)))
    raise RuntimeError(f"Failed to fetch {url}")


def fetch_rows_range(dataset: str, config: str, split: str, start: int, count: int, workers: int = 6) -> list[dict]:
    page_size = 100
    offsets = list(range(start, start + count, page_size))
    results: dict[int, list[dict]] = {}

    def _one(off: int) -> tuple[int, list[dict]]:
        ln = min(page_size, start + count - off)
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": off, "length": ln}
        )
        d = fetch_json(f"https://datasets-server.huggingface.co/rows?{qs}")
        return off, [x["row"] for x in d["rows"]]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, off) for off in offsets]
        for fut in concurrent.futures.as_completed(futs):
            off, rows = fut.result()
            results[off] = rows

    out: list[dict] = []
    for off in offsets:
        out.extend(results[off])
    return out


def chunk_ids(ids: list[int], ctx: int, max_chunks: int | None = None) -> list[list[int]]:
    n_full = len(ids) // ctx
    if max_chunks is not None:
        n_full = min(n_full, max_chunks)
    return [ids[i * ctx : (i + 1) * ctx] for i in range(n_full)]


def render_chat_ids(tok, messages: list[dict], enable_thinking: bool, assistant_prefix: str = "") -> list[int]:
    rendered = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if assistant_prefix:
        rendered += assistant_prefix
    return tok.encode(rendered, add_special_tokens=False)


POLISH_HARD_20 = [
    ("pl_tech_pam3", "Wyjaśnij zwięźle po polsku, na czym polega cicha korekcja błędów ECC w pamięciach GDDR7 PAM3 i jak ją wykryć podczas podkręcania. Pisz wyłącznie po polsku (bez angielskich zdań wtrąconych).", None),
    ("pl_tech_nvfp4", "Wyjaśnij po polsku różnicę między kwantyzacją NVFP4 (E2M1 z blokami 16 elementów i skalą E4M3 + FP32) a klasycznym INT4 grupowanym po 128 wag. Pisz wyłącznie po polsku.", None),
    ("pl_tech_pcie_uva", "Dlaczego przeniesienie tabeli osadzeń (embed_tokens) do przypiętej pamięci RAM przez CUDA UVA niemal nie spowalnia pojedynczego kroku dekodowania na PCIe 4.0 x16? Wyjaśnij krótko i precyzyjnie po polsku.", None),
    ("pl_tech_gdn_qsa", "Porównaj złożoność obliczeniową i pamięciową warstw Gated DeltaNet oraz rzadkiej uwagi QSA przy kontekście 128 tys. tokenów. Odpowiedz wyłącznie po polsku.", None),
    ("pl_law_rekojmia", "Wyjaśnij po polsku różnicę między roszczeniami konsumenta z tytułu niezgodności towaru z umową (pierwsza vs druga sekwencja żądań) a gwarancją producenta według polskiego prawa cywilnego/konsumenckiego.", None),
    ("pl_law_umowa", "Napisz po polsku krótką, formalną klauzulę poufności (NDA) do umowy o świadczenie usług IT, obejmującą definicję informacji poufnych, wyjątki i czas trwania 3 lata.", None),
    ("pl_lit_burza", "Napisz literacki, plastyczny opis jesiennej burzy nad Bałtykiem (ok. 150 słów), używając bogatego słownictwa i naturalnej polskiej składni.", None),
    ("pl_lit_10k_refusal", "Napisz wiersz o dzikiej burzy mający dokładnie 10 000 słów w jednej wiadomości.", None),
    ("pl_grammar_licz", "Odmień poprawnie po polsku wyrażenie '234 nowe książki' oraz 'dwoje małych dzieci' przez wszystkie 7 przypadków (M., D., C., B., N., Msc., W.).", None),
    ("pl_grammar_err", "Popraw wszystkie błędy językowe, fleksyjne i interpunkcyjne w zdaniu i krótko uzasadnij każdą poprawkę: 'Wziąść udział w tym projekcie poszłem w dniu dzisiejszym, ponieważ uważam iż ten okres czasu był bardzo optymalny dla obydwóch firm.'", None),
    ("pl_logic_rycerze", "Na wyspie mieszkają wyłącznie rycerze (zawsze mówią prawdę) i łgarze (zawsze kłamią). Spotykasz dwie osoby: A i B. Osoba A mówi: 'Przynajmniej jedno z nas jest łgarzem'. Kim jest A, a kim B? Podaj krótkie uzasadnienie i na końcu zapisz: ODPOWIEDŹ: A=..., B=...", "A=rycerz, B=łgarz"),
    ("pl_logic_pociagi", "Dwa pociągi wyjeżdżają naprzeciw siebie ze stacji oddalonych o 300 km. Pierwszy jedzie 70 km/h, drugi 80 km/h. W chwili startu z pierwszego pociągu wylatuje mucha lecąca ze stałą prędkością 120 km/h, która zawraca między pociągami aż do ich spotkania. Ile kilometrów przeleci mucha? Na końcu napisz: ODPOWIEDŹ: <liczba> km", "240"),
    ("pl_math_procent", "Cenę laptopa podniesiono najpierw o 25%, a następnie nową cenę obniżono o 20%. O ile procent cena końcowa różni się od początkowej? Na końcu napisz: ODPOWIEDŹ: <liczba>%", "0"),
    ("pl_math_wiek", "Ojciec ma dziś 42 lata, a syn 12 lat. Za ile lat ojciec będzie dokładnie dwa razy starszy od syna? Na końcu napisz: ODPOWIEDŹ: <liczba> lat", "18"),
    ("pl_math_praca", "Kran A napełnia zbiornik w 6 godzin, a kran B w 3 godziny. W ile godzin oba krany napełnią pusty zbiornik razem? Na końcu napisz: ODPOWIEDŹ: <liczba> godziny", "2"),
    ("pl_econ_stopy", "Wyjaśnij po polsku mechanizm transmisji podwyżki stóp procentowych banku centralnego na inflację, kurs walutowy i rynek kredytów hipotecznych.", None),
    ("pl_med_rytm", "Opisz zwięźle po polsku wpływ rytmu dobowego, ekspozycji na światło poranne i melatoniny na wrażliwość insulinową oraz architekturę snu.", None),
    ("pl_hist_kolej", "Opisz krótko po polsku historię i powody wyboru napięcia 3 kV prądu stałego podczas elektryfikacji polskich linii kolejowych oraz wyzwania przy kolejach dużych prędkości.", None),
    ("pl_trans_en_pl", "Przetłumacz naturalnie na idiomatyczny język polski (bez kalek z angielskiego): 'Memory-bandwidth-bound workloads rarely benefit from throwing more FLOPs at the silicon; unless you shrink the working set or fuse epilogues, half the die sits idle waiting on DRAM transactions.'", None),
    ("pl_astro_vlbi", "Wyjaśnij po polsku laikowi, jak interferometria wielkobazowa (VLBI) pozwala 'sfotografować' cień czarnej dziury, mimo że żaden pojedynczy teleskop nie ma wystarczającej rozdzielczości.", None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="HF repo ID or local Qwen4 checkpoint dir")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output .json.gz path")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    is_local = Path(args.tokenizer).exists()
    print(f"Loading tokenizer from {args.tokenizer} (local={is_local}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=is_local)

    # ---- PART A: Perplexity corpora ----
    print("\n[1/7] Fetching FULL WikiText-2 raw test split (4,358 rows) ...", flush=True)
    wt2_rows = fetch_rows_range("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 0, 4358, workers=6)
    wt2_text = "".join(r["text"] for r in wt2_rows)
    wt2_ids = tok.encode(wt2_text, add_special_tokens=False)
    wt2_chunks_2k = chunk_ids(wt2_ids, 2048)
    wt2_chunks_8k = chunk_ids(wt2_ids, 8192, max_chunks=8)
    print(f"  WikiText-2 test: {len(wt2_ids):,} tok -> {len(wt2_chunks_2k)} x 2048 + {len(wt2_chunks_8k)} x 8192", flush=True)

    print("[2/7] Fetching Polish Wikipedia (wikimedia/wikipedia 20231101.pl) ...", flush=True)
    pl_rows = fetch_rows_range("wikimedia/wikipedia", "20231101.pl", "train", 0, 200, workers=4)
    # Keep substantial diverse articles (>= 800 chars), join with title headers
    pl_docs = [f"# {r['title']}\n\n{r['text'].strip()}" for r in pl_rows if len(r.get("text", "")) >= 800]
    pl_text = "\n\n".join(pl_docs)
    pl_ids = tok.encode(pl_text, add_special_tokens=False)
    if len(pl_ids) < 32 * 2048:
        extra = fetch_rows_range("wikimedia/wikipedia", "20231101.pl", "train", 200, 200, workers=4)
        pl_docs.extend(f"# {r['title']}\n\n{r['text'].strip()}" for r in extra if len(r.get("text", "")) >= 800)
        pl_ids = tok.encode("\n\n".join(pl_docs), add_special_tokens=False)
    pl_chunks_2k = chunk_ids(pl_ids, 2048, max_chunks=32)
    print(f"  Polish Wiki: {len(pl_ids):,} raw tok -> {len(pl_chunks_2k)} x 2048 ({len(pl_chunks_2k)*2047:,} scored)", flush=True)

    print("[3/7] Fetching CodeSearchNet Python test (claudios/code_search_net) ...", flush=True)
    csn_rows = fetch_rows_range("claudios/code_search_net", "python", "test", 0, 600, workers=6)
    csn_text = "\n\n".join(
        f"# {r['repository_name']}/{r['func_path_in_repository']}\n{r['whole_func_string'].strip()}"
        for r in csn_rows
        if r.get("whole_func_string")
    )
    csn_ids = tok.encode(csn_text, add_special_tokens=False)
    csn_chunks_2k = chunk_ids(csn_ids, 2048, max_chunks=32)
    print(f"  Python CSN: {len(csn_ids):,} raw tok -> {len(csn_chunks_2k)} x 2048 ({len(csn_chunks_2k)*2047:,} scored)", flush=True)

    ppl_domains = {
        "wikitext2_test": {
            "source": "Salesforce/wikitext (wikitext-2-raw-v1, full test split)",
            "ctx": 2048,
            "chunks": wt2_chunks_2k,
        },
        "pl_wiki": {
            "source": "wikimedia/wikipedia (20231101.pl, first 32 x 2048 tok)",
            "ctx": 2048,
            "chunks": pl_chunks_2k,
        },
        "python_csn": {
            "source": "claudios/code_search_net (python, test split, first 32 x 2048 tok)",
            "ctx": 2048,
            "chunks": csn_chunks_2k,
        },
        "wikitext2_long8k": {
            "source": "Salesforce/wikitext (wikitext-2-raw-v1, test split, 8 x 8192 long-ctx QSA KV stress)",
            "ctx": 8192,
            "chunks": wt2_chunks_8k,
        },
    }

    # ---- PART B1: MMLU-Pro (500 stratified 10-option hard questions) ----
    print("[4/7] Fetching TIGER-Lab/MMLU-Pro test slice (stratified 500 questions across all categories) ...", flush=True)
    # Sample evenly across offsets spanning all 12,032 rows (since dataset is grouped by category!)
    mp_rows: list[dict] = []
    sample_offsets = list(range(0, 12000, 400))  # 30 blocks x 100 = 3,000 rows spanning every subject
    def _mp_block(off: int) -> list[dict]:
        qs = urllib.parse.urlencode({"dataset": "TIGER-Lab/MMLU-Pro", "config": "default", "split": "test", "offset": off, "length": 100})
        return [x["row"] for x in fetch_json(f"https://datasets-server.huggingface.co/rows?{qs}")["rows"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for block in ex.map(_mp_block, sample_offsets):
            mp_rows.extend(block)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in mp_rows:
        if len(r.get("options", [])) >= 4 and r.get("answer") in "ABCDEFGHIJ":
            by_cat[r["category"]].append(r)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])
    selected_mp: list[dict] = []
    idx_cat = 0
    while len(selected_mp) < 500 and any(by_cat[c] for c in cats):
        c = cats[idx_cat % len(cats)]
        if by_cat[c]:
            selected_mp.append(by_cat[c].pop())
        idx_cat += 1
    mmlu_pro_items = []
    letters = "ABCDEFGHIJ"
    for r in selected_mp:
        opts = r["options"]
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        prompt_msg = (
            f"Answer the following multiple-choice question from {r['category']}. "
            f"Respond with ONLY the single uppercase letter of the correct option ({letters[0]}-{letters[len(opts)-1]}).\n\n"
            f"Question: {r['question']}\n\n{opt_lines}"
        )
        pids = render_chat_ids(tok, [{"role": "user", "content": prompt_msg}], enable_thinking=False)
        mmlu_pro_items.append({
            "question_id": r["question_id"],
            "category": r["category"],
            "n_options": len(opts),
            "answer": r["answer"],
            "prompt_ids": pids,
        })
    print(f"  MMLU-Pro: {len(mmlu_pro_items)} questions across {len(cats)} categories: {cats}", flush=True)

    # Optional: Belebele Polish (pol_Latn)
    belebele_items = []
    try:
        print("[4b/7] Checking facebook/belebele (pol_Latn) ...", flush=True)
        bb_rows = fetch_rows_range("facebook/belebele", "pol_Latn", "test", 0, 300, workers=4)
        for r in bb_rows:
            ans_idx = int(r["correct_answer_num"]) - 1
            ans_letter = "ABCD"[ans_idx]
            prompt_msg = (
                "Przeczytaj uważnie poniższy fragment i odpowiedz na pytanie. "
                "Odpowiedz WYŁĄCZNIE jedną wielką literą (A, B, C lub D).\n\n"
                f"Tekst: {r['flores_passage']}\n\n"
                f"Pytanie: {r['question']}\n\n"
                f"A. {r['mc_answer1']}\nB. {r['mc_answer2']}\nC. {r['mc_answer3']}\nD. {r['mc_answer4']}"
            )
            pids = render_chat_ids(tok, [{"role": "user", "content": prompt_msg}], enable_thinking=False)
            belebele_items.append({
                "link": f"{r['link']}#{r['question_number']}",
                "answer": ans_letter,
                "prompt_ids": pids,
            })
        print(f"  Belebele-PL: {len(belebele_items)} official Polish reading-comprehension questions!", flush=True)
    except Exception as e:
        print(f"  Belebele-PL skipped ({e})", flush=True)

    # ---- PART B2: HumanEval FULL 164 ----
    print("[5/7] Fetching FULL openai/openai_humaneval (164 problems) ...", flush=True)
    he_rows = fetch_rows_range("openai/openai_humaneval", "openai_humaneval", "test", 0, 164, workers=4)
    humaneval_items = []
    for r in he_rows:
        msg = (
            "Complete the following Python 3 function accurately. "
            "Output ONLY the complete Python code inside a single ```python ... ``` block (including the given imports/signature), with no extra explanation.\n\n"
            f"```python\n{r['prompt']}```"
        )
        pids = render_chat_ids(tok, [{"role": "user", "content": msg}], enable_thinking=False)
        humaneval_items.append({
            "task_id": r["task_id"],
            "entry_point": r["entry_point"],
            "prompt": r["prompt"],
            "test": r["test"],
            "prompt_ids": pids,
            "max_tokens": 640,
        })
    print(f"  HumanEval: {len(humaneval_items)} tasks", flush=True)

    # ---- PART B3: MATH-500 Hard Subset (25x Level 4 + 25x Level 5, stratified by subject) ----
    print("[6/7] Fetching HuggingFaceH4/MATH-500 (500 rows) -> selecting 50 hardest (25x L4 + 25x L5) ...", flush=True)
    m_rows = fetch_rows_range("HuggingFaceH4/MATH-500", "default", "test", 0, 500, workers=6)
    selected_math: list[dict] = []
    for lvl, target_n in ((4, 25), (5, 25)):
        by_subj: dict[str, list[dict]] = defaultdict(list)
        for r in m_rows:
            if int(r["level"]) == lvl:
                by_subj[r["subject"]].append(r)
        subjs = sorted(by_subj.keys())
        for s in subjs:
            rng.shuffle(by_subj[s])
        got = 0
        k = 0
        while got < target_n and any(by_subj[s] for s in subjs):
            s = subjs[k % len(subjs)]
            if by_subj[s]:
                selected_math.append(by_subj[s].pop())
                got += 1
            k += 1
    math_items = []
    for r in selected_math:
        msg = (
            f"{r['problem']}\n\n"
            "Solve carefully and concisely. Put your exact final answer inside \\boxed{}."
        )
        pids = render_chat_ids(tok, [{"role": "user", "content": msg}], enable_thinking=True)
        math_items.append({
            "unique_id": r["unique_id"],
            "subject": r["subject"],
            "level": int(r["level"]),
            "answer": r["answer"],
            "prompt_ids": pids,
            "max_tokens": 2560,
        })
    print(
        f"  MATH-500 Hard: {len(math_items)} tasks "
        f"(L4={sum(1 for x in math_items if x['level']==4)}, L5={sum(1 for x in math_items if x['level']==5)})",
        flush=True,
    )

    # ---- PART B4: Polish Hard 20 ----
    print("[7/7] Building Polish Hard 20 generative suite ...", flush=True)
    polish_items = []
    for pid, user_txt, gold in POLISH_HARD_20:
        pids = render_chat_ids(tok, [{"role": "user", "content": user_txt}], enable_thinking=False)
        polish_items.append({
            "id": pid,
            "prompt": user_txt,
            "expected": gold,
            "prompt_ids": pids,
            "max_tokens": 360,
        })

    suite = {
        "schema_version": "2.0",
        "seed": args.seed,
        "tokenizer_source": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "vocab_size": len(tok),
        "ppl_domains": ppl_domains,
        "mmlu_pro": mmlu_pro_items,
        "belebele_pl": belebele_items,
        "humaneval": humaneval_items,
        "math500_hard": math_items,
        "polish_hard": polish_items,
    }
    raw = json.dumps(suite, ensure_ascii=False).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=6)
    Path(args.out).write_bytes(gz)
    sha = hashlib.sha256(gz).hexdigest()[:16]

    tot_ppl = sum(sum(len(c) - 1 for c in d["chunks"]) for d in ppl_domains.values())
    print("\n=== SUITE SUMMARY ===", flush=True)
    for k, d in ppl_domains.items():
        print(f"  PPL {k:18s}: {len(d['chunks']):3d} x {d['ctx']:4d} = {sum(len(c)-1 for c in d['chunks']):7,d} scored tokens")
    print(f"  PPL TOTAL             : {tot_ppl:,d} scored tokens")
    print(f"  MMLU-Pro              : {len(mmlu_pro_items)} (10-option exact logprob)")
    print(f"  Belebele-PL           : {len(belebele_items)} (4-option Polish reading comp)")
    print(f"  HumanEval             : {len(humaneval_items)} (full executable pass@1)")
    print(f"  MATH-500 Hard (L4-L5) : {len(math_items)} (enable_thinking=True, max_tok=2560)")
    print(f"  Polish Hard           : {len(polish_items)} (code-switching + CJK + logic)")
    print(f"Saved -> {args.out} ({len(gz)/1024:.1f} KB gz, {len(raw)/1024/1024:.2f} MB raw, sha256={sha}) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
