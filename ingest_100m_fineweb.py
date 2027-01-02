#!/usr/bin/env python3
"""
ingest_100m_fineweb.py
Streams up to 1B+ Qwen/Qwen2.5-1.5B tokens from HuggingFaceFW/fineweb-edu
(streaming=True, 0 MB SSD usage) using LEARN_STREAM, while simultaneously
extracting high-density encyclopedic definition/mechanism episodes into
episode_bank via LEARN (preserving real numbers & entities).
"""

import argparse
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset
from transformers import AutoTokenizer
from collections import deque

MECH_VERB_LIST = [
    # Original list (all preserved)
    "causes", "produces", "converts", "enables", "prevents", "requires",
    "contains", "measures", "regulates", "forms", "divides into",
    "depends on", "leads to", "refers to", "is defined as", "denotes",
    "represents", "consists of", "occurs when",
    "led to", "resulted in", "triggered", "is composed of", "corresponds to",
    "is proportional to", "is inversely proportional to",
    "catalyzes", "inhibits", "oxidizes", "reduces", "absorbs", "emits",
    "conducts", "exerts", "induces", "generates", "dissipates",
    "secretes", "synthesizes", "metabolizes", "transports", "binds to",
    "activates", "suppresses", "stimulates", "encodes", "transcribes",
    "replicates", "differentiates into", "characterizes", "is caused by",
    "approximates", "converges to", "implies", "entails", "satisfies",
    "partitions", "minimizes", "maximizes", "establishes", "prohibits",
    "mandates", "governs", "increases", "decreases", "offsets",

    # Definitions, taxonomy & classification (all domains)
    "is a type of", "is a form of", "is a branch of", "is a subset of",
    "is classified as", "is categorized as", "is known as", "is termed",
    "is characterized by", "comprises", "encompasses", "includes",
    "excludes", "distinguishes", "contrasts with", "is equivalent to",
    "is analogous to", "is synonymous with", "is derived from",
    "originates from", "stems from", "evolves into", "transforms into",

    # Physics, astronomy, earth science & engineering
    "accelerates", "decelerates", "deflects", "refracts", "reflects",
    "diffracts", "radiates", "propagates through", "oscillates at",
    "resonates with", "stabilizes", "destabilizes", "compresses",
    "expands", "ionizes", "polarizes", "magnetizes", "attenuates",
    "amplifies", "modulates", "transmits", "stores", "conserves",
    "erodes", "deposits", "subducts beneath", "orbits", "revolves around",

    # Chemistry & materials science
    "reacts with", "dissolves in", "precipitates", "neutralizes",
    "hydrolyzes", "polymerizes", "cleaves", "chelates", "adsorbs",
    "corrodes", "crystallizes into", "sublimates into", "condenses into",
    "evaporates into", "is soluble in", "is catalyzed by",

    # Biology, medicine, neuroscience & ecology
    "phosphorylates", "methylates", "translates into", "mutates into",
    "innervates", "inhibits the release of", "upregulates", "downregulates",
    "mediates", "modulates", "triggers", "attenuates", "predisposes to",
    "manifests as", "presents with", "diagnoses", "treats", "alleviates",
    "exacerbates", "contraindicates", "immunizes against", "infects",
    "colonizes", "pollinates", "decomposes", "preys on", "competes with",
    "symbiotically associates with",

    # Mathematics, logic & computer science
    "maps", "projects onto", "is isomorphic to", "is homeomorphic to",
    "is orthogonal to", "is continuous on", "is differentiable on",
    "diverges to", "bounds", "dominates", "generalizes", "specializes",
    "iff", "if and only if", "is decidable by", "reduces to",
    "compiles to", "parses", "authenticates", "encrypts", "decrypts",
    "hashes", "indexes", "schedules", "allocates", "encapsulates",
    "inherits from", "implements", "instantiates", "queries",

    # Economics, finance & business
    "drives", "stimulates", "curbs", "inflates", "deflates",
    "depreciates", "appreciates", "subsidizes", "taxes", "finances",
    "underwrites", "hedges", "diversifies", "liquidates", "amortizes",
    "yields", "correlates with", "is inversely correlated with",
    "incentivizes", "disincentivizes", "crowds out", "internalizes",

    # Law, politics, sociology & history
    "enacts", "repeals", "amends", "ratifies", "codifies", "invalidates",
    "overturns", "adjudicates", "enforces", "penalizes", "sanctions",
    "authorizes", "delegates", "restricts", "infringes on", "violates",
    "grants", "confers", "supersedes", "succeeded", "preceded",
    "annexed", "colonized", "unified", "instigated", "sparked",
    "catalyzed", "precipitated", "culminated in", "stemmed from",

    # Linguistics, philosophy, psychology & arts
    "signifies", "connotes", "modifies", "inflects", "governs",
    "presupposes", "refutes", "corroborates", "falsifies", "postulates",
    "axiomatizes", "exemplifies", "symbolizes", "depicts", "evokes",
    "reinforces", "conditions", "biases", "impairs", "facilitates"
]

# Deduplicate while preserving order
MECH_VERB_LIST = list(dict.fromkeys(MECH_VERB_LIST))

ALL_VERBS_RE = "|".join(
    sorted(
        [re.escape(v) for v in (["is", "are", "was", "were"] + MECH_VERB_LIST)],
        key=len,
        reverse=True,
    )
)
MECH_VERBS = set(MECH_VERB_LIST)

DEF_PAT = re.compile(
    r"^(?:(?:In|During|Within|Under|For|According to)\s+[A-Za-z0-9\s\-]{2,40},\s+)?"
    r"([A-Za-z][A-Za-z0-9\s\-\(\)/',]{2,65}?)\s+"
    rf"\b({ALL_VERBS_RE})\b\s+"
    r"(.{25,240}[.!?])$"
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
BAD_PREFIX_RE = re.compile(
    r"^(It|This|That|These|Those|There|Here|He|She|They|We|You|I|As|On|At|With|By|From|"
    r"The following|Figure|Table|Chapter|Section|However|Therefore|Thus|Moreover|Furthermore|"
    r"Notably|Specifically|Consequently|Nevertheless|Nonetheless|Meanwhile|In contrast|For example)\b",
    re.IGNORECASE,
)
TECH_TOKEN_RE = re.compile(r"\d|[A-Z]{2,}|%|\b[a-z]{8,}\b")


def score_fact_density(subj: str, verb: str, pred: str) -> float:
    s = 0.0
    if verb.lower() in MECH_VERBS:
        s += 2.5
    s += 0.8 * len(TECH_TOKEN_RE.findall(subj + " " + pred))
    s += 0.4 * len(re.findall(r"\b[A-Z][a-z]{2,}\b", subj))
    words = pred.split()
    if 8 <= len(words) <= 28:
        s += 1.0
    return s


def extract_fact_episodes(doc_text: str) -> list[tuple[float, str]]:
    episodes = []
    for sent in SENT_SPLIT_RE.split(doc_text.strip()):
        sent = sent.strip()
        if len(sent) < 40 or len(sent) > 320 or BAD_PREFIX_RE.match(sent):
            continue
        m = DEF_PAT.match(sent)
        if not m:
            continue
        subj = m.group(1).strip()
        verb = m.group(2).strip()
        pred = m.group(3).strip()
        if len(subj.split()) > 8:
            continue
        sc = score_fact_density(subj, verb, pred)
        episodes.append((sc, f"Question: What is {subj}?\nAnswer: {subj} {verb} {pred}"))
    return episodes


def worker_ingest(worker_id: int, num_workers: int, target_tokens: int,
                  daemon_bin: str, base_cart: str, out_shard: str,
                  tokenizer_name: str, vocab_cap: int,
                  skip_tokens: int = 0, save_every: int = 100_000_000,
                  n_spin: int = 32, max_fact_episodes: int = 0,
                  reserve_episodes: int = 100_000,
                  probe_every: int = 50_000, probe_n: int = 60,
                  probe_csv: str = "phase_transition_s64.csv"):
    import csv
    import itertools
    import json
    import math
    import tempfile
    import zlib
    import numpy as np

    p_total = 3600 * n_spin
    p_cap = max_fact_episodes if max_fact_episodes > 0 else max(1000, p_total - reserve_episodes)

    tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if base_cart == "fresh":
        proc = subprocess.Popen([daemon_bin], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        proc.stdout.readline()
        proc.stdin.write(f"INIT w {vocab_cap} {n_spin * 4}\n")
        proc.stdin.flush()
        proc.stdout.readline()
    else:
        proc = subprocess.Popen([daemon_bin, f"w:{base_cart}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        proc.stdout.readline()

    probe_qs = []
    if probe_every > 0 and worker_id == 0:
        parts = [f"SET_WORD_HASHES {vocab_cap}"]
        for tid in range(vocab_cap):
            ws = [w for w in re.findall(r"[a-z]{3,}", tok.decode([tid]).lower()) if len(w) >= 3]
            if ws:
                hs = [zlib.crc32(w.encode("utf-8")) & 0xFFFFFFFF for w in ws]
                parts.append(f"{tid} {len(hs)} " + " ".join(map(str, hs)))
        proc.stdin.write(" ".join(parts) + "\n")
        proc.stdin.flush()
        proc.stdout.readline()

        with tempfile.TemporaryDirectory(prefix="pmad_val_") as tmp_v:
            val_ds = load_dataset("cais/mmlu", "all", split="validation", cache_dir=tmp_v)
            step_v = max(1, len(val_ds) // probe_n)
            for row in [val_ds[i] for i in range(0, len(val_ds), step_v)][:probe_n]:
                q_ids = [min(i, vocab_cap - 1) for i in tok.encode(f"Question: {row['question'].strip()}", add_special_tokens=False)]
                ch_ids = []
                for c_txt in row["choices"]:
                    ci = [min(i, vocab_cap - 1) for i in tok.encode(" " + c_txt.strip(), add_special_tokens=False)] or [0]
                    ch_ids.append(ci)
                probe_qs.append((q_ids, ch_ids, int(row["answer"])))

    null_pref = [min(i, vocab_cap - 1) for i in tok.encode("Answer:", add_special_tokens=False)]

    def run_manifold_probe():
        v_pos_norms, cos_list, hits_opt, hits_pmi = [], [], 0, 0
        for q_ids, ch_ids, gold_i in probe_qs:
            ch_pay = " ".join(f"{len(ct)} " + " ".join(map(str, ct)) for ct in ch_ids)
            proc.stdin.write(f"SCORE_MMLU_QUERY w none 1 {len(q_ids)} " + " ".join(map(str, q_ids)) + " | " + ch_pay + "\n")
            proc.stdin.flush()
            qr = json.loads(proc.stdout.readline())
            wres = np.array(qr["wres"], dtype=np.float64)[7]  # K=113 checkpoint
            tres = np.array(qr["tres"], dtype=np.float64)[7]
            vp = (wres + tres) - np.mean(wres + tres)
            norm_vp = float(np.linalg.norm(vp))
            v_pos_norms.append(norm_vp)

            top3 = [tok.decode(m["tokens"], skip_special_tokens=True).strip() for m in (qr.get("top3_pos") or []) if m.get("tokens")]
            ctx = ("\n\n".join([d for d in top3 if d]) + "\n\n") if top3 else ""
            q_pref = [min(i, vocab_cap - 1) for i in tok.encode(f"{ctx}Answer:", add_special_tokens=False)] if ctx else null_pref
            pmi_v = np.zeros(4)
            for ci, ct in enumerate(ch_ids):
                f_ids = (q_pref + ct) if len(q_pref + ct) >= 2 else (q_pref + ct + [0])
                n_ids = (null_pref + ct) if len(null_pref + ct) >= 2 else (null_pref + ct + [0])
                proc.stdin.write("SCORE w " + " ".join(map(str, f_ids)) + "\n")
                proc.stdin.flush()
                pc = float(json.loads(proc.stdout.readline()).get("ppl", 1e9))
                proc.stdin.write("SCORE w " + " ".join(map(str, n_ids)) + "\n")
                proc.stdin.flush()
                pn = float(json.loads(proc.stdout.readline()).get("ppl", 1e9))
                pmi_v[ci] = -(math.log(max(1e-12, pc)) * (len(f_ids) - 1) - 0.85 * math.log(max(1e-12, pn)) * (len(n_ids) - 1)) / max(1, len(ct))

            vpmi = pmi_v - np.mean(pmi_v)
            norm_pmi = float(np.linalg.norm(vpmi))
            if norm_vp > 1e-12 and norm_pmi > 1e-12:
                cos_list.append(float(np.dot(vpmi, vp) / (norm_pmi * norm_vp)))
            if int(np.argmax(pmi_v)) == gold_i:
                hits_pmi += 1

            def n01(x):
                s = x.max() - x.min()
                return (x - x.min()) / (s if s > 1e-12 else 1.0)

            if int(np.argmax(n01(pmi_v) + 1.0 * n01(wres) + 0.8 * n01(tres))) == gold_i:
                hits_opt += 1

        med_vp = float(np.median(v_pos_norms))
        med_cos = float(np.median(cos_list)) if cos_list else 0.0
        dev_acc = 100.0 * hits_opt / max(1, len(probe_qs))
        pmi_acc = 100.0 * hits_pmi / max(1, len(probe_qs))
        return med_vp, med_cos, dev_acc, pmi_acc

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds_shard = ds.shard(num_shards=num_workers, index=worker_id)

    # Dynamic 2-second calibration over first 250 docs to measure exact candidate/token yield
    cal_docs = list(itertools.islice(ds_shard, 250))
    cal_toks, cal_cands = 0, 0
    for r in cal_docs:
        t_str = (r.get("text") or "").strip()
        if not t_str:
            continue
        cal_toks += len(tok.encode(t_str, add_special_tokens=False))
        cal_cands += len(extract_fact_episodes(t_str))
    obs_rate = max(1e-5, cal_cands / max(1, cal_toks))
    est_stream_eps = target_tokens * obs_rate
    keep_frac = min(1.0, p_cap / max(1.0, est_stream_eps))
    score_win = deque(maxlen=2500)
    print(f"  [Worker {worker_id}] Manifold N_spin={n_spin} (d_eff={3*n_spin}, P_total={p_total:,}, reserved={reserve_episodes:,}) -> "
          f"calibrated rate={obs_rate:.5f} eps/tok (est {int(est_stream_eps):,}), P_cap={p_cap:,}, keep={keep_frac*100:.1f}%", flush=True)

    stream_iter = itertools.chain(cal_docs, ds_shard)

    skipped = 0
    ingested = 0
    tokens_scanned = 0
    cand_seen = 0
    ep_stored = 0
    next_save = save_every
    t0 = time.perf_counter()
    buf = []

    for row in stream_iter:
        txt = (row.get("text") or "").strip()
        if not txt:
            continue

        # Keep real numbers & entities intact for world-knowledge bigrams and episodes
        ids = [min(t, vocab_cap - 1) for t in tok.encode(txt, add_special_tokens=False)]
        if skipped < skip_tokens:
            skipped += len(ids)
            if skipped >= skip_tokens:
                print(f"  [Worker {worker_id}] Fast-forwarded {skipped:,} already-ingested tokens in {time.perf_counter()-t0:.1f}s.", flush=True)
                t0 = time.perf_counter()
            continue

        tokens_scanned += len(ids)

        # Adaptive high-density quantile gate across the entire token stream up to P_cap
        if ep_stored < p_cap:
            cands = extract_fact_episodes(txt)
            cand_seen += len(cands)
            if tokens_scanned >= 500_000:
                obs_rate = max(1e-5, cand_seen / tokens_scanned)
            rem_eps = p_cap - ep_stored
            rem_toks = max(1, target_tokens - tokens_scanned)
            keep_frac = min(1.0, max(0.02, rem_eps / max(1.0, rem_toks * obs_rate)))

            for sc, ep in cands:
                score_win.append(sc)
                if keep_frac < 1.0 and len(score_win) >= 100:
                    q_idx = min(len(score_win) - 1, int(len(score_win) * (1.0 - keep_frac)))
                    if sc < sorted(score_win)[q_idx]:
                        continue
                ep_ids = [min(t, vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
                if 10 <= len(ep_ids) <= 256:
                    proc.stdin.write("LEARN w " + " ".join(map(str, ep_ids)) + "\n")
                    proc.stdin.flush()
                    proc.stdout.readline()
                    ep_stored += 1

                    if probe_qs and (ep_stored % probe_every == 0):
                        med_vp, med_cos, dev_acc, pmi_acc = run_manifold_probe()
                        print(f"  [Manifold Probe @ {ep_stored:,} eps | {skip_tokens+ingested:,} tok] "
                              f"med(||v_pos||_2)={med_vp:.4f} | med_cos={med_cos:+.3f} | "
                              f"dev_acc={dev_acc:.2f}% (PMI={pmi_acc:.2f}%)", flush=True)
                        write_hdr = not os.path.exists(probe_csv)
                        with open(probe_csv, "a", newline="") as cf:
                            cw = csv.writer(cf)
                            if write_hdr:
                                cw.writerow(["episodes", "tokens", "med_v_pos_norm", "med_cos_pmi_pos", "dev_acc_pct", "pmi_acc_pct"])
                            cw.writerow([ep_stored, skip_tokens + ingested, round(med_vp, 5), round(med_cos, 5), round(dev_acc, 2), round(pmi_acc, 2)])

                    if ep_stored >= p_cap:
                        break

        buf.extend(ids)
        while len(buf) >= 4096 and ingested < target_tokens:
            chunk = buf[:4096]
            buf = buf[4096:]
            proc.stdin.write("LEARN_STREAM w " + " ".join(map(str, chunk)) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
            ingested += len(chunk)
            if ingested % 10_000_000 < 4096:
                dt = time.perf_counter() - t0
                tot_pos = skip_tokens + ingested
                print(f"  [Worker {worker_id}] +{ingested:,}/{target_tokens:,} new (total {tot_pos:,} tok, {ep_stored:,}/{p_cap:,} fact eps, keep={keep_frac*100:.1f}% @ {ingested/max(1e-3,dt):.0f} tok/s)", flush=True)
            if ingested >= next_save:
                proc.stdin.write(f"SAVE w {out_shard}\n")
                proc.stdin.flush()
                proc.stdout.readline()
                print(f"  [Auto-Save @ total {skip_tokens + ingested:,} tok, {ep_stored:,} fact eps] -> {out_shard}", flush=True)
                next_save += save_every
        if ingested >= target_tokens:
            buf.clear()
            break

    proc.stdin.write(f"SAVE w {out_shard}\n")
    proc.stdin.flush()
    proc.stdout.readline()
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()
    return worker_id, ingested




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--base", default="cartridges/pmad_fineweb_100m_v152064.pmad")
    p.add_argument("--out", default="cartridges/pmad_fineweb_1b_v152064.pmad")
    p.add_argument("--tokens", type=int, default=900_000_000, help="New tokens to ingest")
    p.add_argument("--skip-tokens", type=int, default=100_000_000, help="Tokens already in --base to skip")
    p.add_argument("--save-every", type=int, default=100_000_000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--n-spin", type=int, default=32, help="SU(2)^k spinor channels (32=128 osc, 64=256 osc)")
    p.add_argument("--max-fact-episodes", type=int, default=0, help="Max encyclopedic fact episodes (0 = auto 3600 * n_spin)")
    p.add_argument("--probe-every", type=int, default=50_000, help="Evaluate R^4 manifold geometry every N fact episodes (0=off)")
    p.add_argument("--probe-n", type=int, default=60, help="Held-out MMLU validation questions per geometric probe")
    p.add_argument("--probe-csv", default="phase_transition_s64.csv", help="CSV log of episode count vs ||v_pos||_2, cos(pmi,pos), dev_acc")
    p.add_argument("--reserve-episodes", type=int, default=100_000, help="Episodes reserved for downstream Q&A (subtracted from 3600 * n_spin)")

    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.perf_counter()

    if args.workers == 1:
        wid, cnt = worker_ingest(
            0, 1, args.tokens, args.daemon, args.base, args.out,
            args.tokenizer, args.vocab_cap, args.skip_tokens, args.save_every,
            args.n_spin, args.max_fact_episodes, args.reserve_episodes,
            args.probe_every, args.probe_n, args.probe_csv
        )

        print(f"All done ({cnt:,} new tokens, {args.skip_tokens + cnt:,} total) in {(time.perf_counter() - t_start)/60.0:.1f} min.")
        return

    per_worker = args.tokens // args.workers
    skip_per_worker = args.skip_tokens // args.workers
    per_worker_eps = args.max_fact_episodes // args.workers
    tmp_dir = args.out + ".shards"
    os.makedirs(tmp_dir, exist_ok=True)
    shard_paths = [os.path.join(tmp_dir, f"shard_{i}.pmad") for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(worker_ingest, i, args.workers, per_worker, args.daemon,
                      args.base, shard_paths[i], args.tokenizer, args.vocab_cap,
                      skip_per_worker, args.save_every, args.n_spin, per_worker_eps)
            for i in range(args.workers)
        ]
        for f in futs:
            wid, cnt = f.result()
            print(f"Worker {wid} finished ({cnt:,} tokens).", flush=True)

    proc = subprocess.Popen([args.daemon], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    proc.stdout.readline()
    proc.stdin.write(f"LOAD dst {shard_paths[0]}\n"); proc.stdin.flush(); proc.stdout.readline()
    for i in range(1, args.workers):
        proc.stdin.write(f"LOAD src {shard_paths[i]}\n"); proc.stdin.flush(); proc.stdout.readline()
        proc.stdin.write("MERGE dst src\n"); proc.stdin.flush(); proc.stdout.readline()
    proc.stdin.write(f"SAVE dst {args.out}\n"); proc.stdin.flush()
    print("Saved merged cartridge:", proc.stdout.readline().strip(), flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.terminate()

    print(f"All done in {(time.perf_counter() - t_start)/60.0:.1f} min.")
    os._exit(0)


if __name__ == "__main__":
    main()

