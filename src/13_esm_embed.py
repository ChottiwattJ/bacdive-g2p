"""Embed every unique predicted protein with ESM-2 (GPU), resumably.

Run in the esm environment (environment-esm.yml):

    python src/13_esm_embed.py --model esm2_t33_650M_UR50D        # the real run
    python src/13_esm_embed.py --benchmark esm2_t33_650M_UR50D    # time a sample
    python src/13_esm_embed.py --check          # accuracy vs fair-esm in fp32
    python src/13_esm_embed.py --check-tokens   # fast tokeniser vs fair-esm's
    python src/13_esm_embed.py --gpu-test       # matmul TFLOPS (GPU unlock?)

Speed (RTX 3090, locked, 9.36M proteins): 35M ~2.8 h, 650M ~23.6 h in
fp16, using the lean forward pass and tokeniser below (fair-esm's own code:
~11.5 h and ~41.5 h).

Input: data/proteins/<acc>.faa.gz (06), genomes listed ok/fallback in
data/genomes/manifest.csv.

Output, in data/esm/:
- genome_map.parquet   genome, protein_id, uidx: which unique protein each
                        predicted protein is (identical sequences share one)
- unique_lengths.npy   length of each unique protein, by uidx
- <model>/emb.f16      float16 memmap, shape (n_unique, dim): per-protein
                        embedding = mean of the last layer over residues
                        (start/end tokens excluded)
- <model>/done.npy     bool per uidx; the run resumes from it after a stop
- <model>/RUN_INFO.json

Proteins longer than 1,022 residues (ESM-2's limit) are cut into
consecutive 1,022-residue chunks; the embedding is the length-weighted
mean of the chunk means, i.e. the mean over all residues.

Unique proteins are numbered in order of first appearance, reading genomes
sorted by accession, so the numbering is the same on every run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from runtime import keep_awake  # noqa: E402

MAX_RES = 1022
OUT = Path("data/esm")
SIZES = ["esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D", "esm2_t33_650M_UR50D"]


# ------------------------------------------------------------ proteins ---

def read_faa_gz(path: Path):
    name, chunks = None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name:
                    yield name, "".join(chunks)
                name, chunks = line[1:].split()[0], []
            elif line:
                chunks.append(line)
    if name:
        yield name, "".join(chunks)


def unique_proteins(genomes_dir: Path, proteins_dir: Path) -> list[str]:
    """All unique sequences (index = uidx); writes genome_map on first run."""
    with (genomes_dir / "manifest.csv").open(newline="") as fh:
        accs = sorted(r["used"] for r in csv.DictReader(fh)
                      if r["status"] in ("ok", "fallback"))
    seqs, index, rows = [], {}, []
    t = time.time()
    for i, acc in enumerate(accs, 1):
        for pid, s in read_faa_gz(proteins_dir / f"{acc}.faa.gz"):
            k = hashlib.blake2b(s.encode(), digest_size=16).digest()
            u = index.get(k)
            if u is None:
                u = index[k] = len(seqs)
                seqs.append(s)
            rows.append((acc, pid, u))
        if i % 500 == 0:
            print(f"  read {i:,}/{len(accs):,} genomes ({time.time() - t:.0f} s)",
                  flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    gm = OUT / "genome_map.parquet"
    if not gm.exists():
        pd.DataFrame(rows, columns=["genome", "protein_id", "uidx"]).to_parquet(
            gm, index=False)
        np.save(OUT / "unique_lengths.npy", np.array([len(s) for s in seqs], np.int32))
    print(f"{len(rows):,} proteins, {len(seqs):,} unique", flush=True)
    return seqs


# --------------------------------------------------------------- model ---

DTYPES = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
FAST = True          # lean forward pass (see fast_forward); False = fair-esm's own


class FastConverter:
    """Drop-in for fair-esm's BatchConverter on plain amino-acid strings.

    fair-esm tokenises character by character in Python, which became a
    large share of run time once the GPU part was faster. Here a 256-entry
    lookup table maps bytes to token ids in numpy. Output is the same
    (labels, strs, tokens) triple: <cls> + residues + <eos>, padded with
    <pad>; characters not in the vocabulary map to <unk>, as in fair-esm.
    `--check-tokens` confirms identical tokens on real proteins.
    """

    def __init__(self, alphabet):
        import torch
        self.torch = torch
        self.a = alphabet
        self.lut = np.full(256, alphabet.unk_idx, np.int64)
        for tok, idx in alphabet.tok_to_idx.items():
            if len(tok) == 1:
                self.lut[ord(tok)] = idx

    def __call__(self, raw_batch):
        labels, strs = zip(*raw_batch)
        L = max(len(s) for s in strs)
        out = np.full((len(strs), L + 2), self.a.padding_idx, np.int64)
        out[:, 0] = self.a.cls_idx
        for i, s in enumerate(strs):
            out[i, 1:len(s) + 1] = self.lut[np.frombuffer(s.encode("ascii"), np.uint8)]
            out[i, len(s) + 1] = self.a.eos_idx
        return list(labels), list(strs), self.torch.from_numpy(out)


def load_model(name: str, dtype: str = "fp16"):
    import esm
    import torch
    model, alphabet = getattr(esm.pretrained, name)()
    model = model.eval().to(getattr(torch, DTYPES[dtype])).cuda()
    return model, FastConverter(alphabet), model.num_layers, model.embed_dim, torch


def check_tokens(seqs, n=20000):
    """FastConverter vs fair-esm's BatchConverter on real proteins."""
    import esm
    _, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    slow, fast = alphabet.get_batch_converter(), FastConverter(alphabet)
    rng = np.random.default_rng(2)
    pick = rng.choice(len(seqs), n, replace=False)
    same = 0
    for i in range(0, n, 50):
        batch = [(str(u), seqs[u]) for u in pick[i:i + 50]]
        same += int(slow(batch)[2].equal(fast(batch)[2])) * len(batch)
    t = time.time(); slow([(str(u), seqs[u]) for u in pick[:3000]]); t_slow = time.time() - t
    t = time.time(); fast([(str(u), seqs[u]) for u in pick[:3000]]); t_fast = time.time() - t
    print(f"tokens identical for {same:,}/{n:,} proteins | 3,000 proteins: "
          f"fair-esm {t_slow:.2f} s, fast {t_fast:.2f} s")


def fast_forward(model, tokens):
    """ESM-2's forward pass (fair-esm esm2.py + modules.TransformerLayer),
    rewritten for inference speed with the same weights and the same maths:

    - activations stay (batch, length, channels) throughout; fair-esm works
      in (length, batch, channels), which makes every linear layer copy its
      input (~20% of GPU time)
    - attention via torch's fused scaled_dot_product_attention, restricted
      to the cuDNN / memory-efficient kernels (this Windows build has no
      FlashAttention, and the default would fall back to the slow path)
    - exact (erf) GELU as one fused kernel, identical to fair-esm's gelu()
    - rotary position tables computed in float32, then cast; fair-esm builds
      them in the model's dtype, which loses position precision (badly in
      bf16, where integers above 256 are not exact)

    Returns the final-layer representation (after emb_layer_norm_after),
    i.e. fair-esm's representations[num_layers]. `--check` compares the two.
    """
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    pad = tokens.eq(model.padding_idx)                       # B, T
    x = model.embed_scale * model.embed_tokens(tokens)
    if model.token_dropout:
        x.masked_fill_((tokens == model.mask_idx).unsqueeze(-1), 0.0)
        mask_ratio_train = 0.15 * 0.8
        src_lengths = (~pad).sum(-1)
        mask_ratio_observed = (tokens == model.mask_idx).sum(-1).to(x.dtype) / src_lengths
        x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
    x = x * (1 - pad.unsqueeze(-1).type_as(x))
    attn_mask = (~pad)[:, None, None, :] if pad.any() else None   # True = attend

    B, T, E = x.shape
    a0 = model.layers[0].self_attn
    h, hd = a0.num_heads, a0.head_dim
    inv_freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=x.device,
                                             dtype=torch.float32) / hd))
    freqs = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)       # T, hd

    def rope(t):                                                   # B, h, T, hd
        t1, t2 = t.chunk(2, dim=-1)
        return t * cos + torch.cat((-t2, t1), dim=-1) * sin

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        for layer in model.layers:
            a = layer.self_attn
            y = layer.self_attn_layer_norm(x)
            q = (a.q_proj(y) * a.scaling).view(B, T, h, hd).transpose(1, 2)
            k = a.k_proj(y).view(B, T, h, hd).transpose(1, 2)
            v = a.v_proj(y).view(B, T, h, hd).transpose(1, 2)
            o = F.scaled_dot_product_attention(rope(q), rope(k), v,
                                               attn_mask=attn_mask, scale=1.0)
            x = x + a.out_proj(o.transpose(1, 2).reshape(B, T, E))
            y = layer.final_layer_norm(x)
            x = x + layer.fc2(F.gelu(layer.fc1(y)))
    return model.emb_layer_norm_after(x)


def batches(order: np.ndarray, lengths: np.ndarray, token_budget: int):
    """Groups of uidx with similar length, each within the token budget."""
    batch, longest = [], 0
    for u in order:
        L = min(int(lengths[u]), MAX_RES) + 2
        if batch and max(longest, L) * (len(batch) + 1) > token_budget:
            yield batch
            batch, longest = [], 0
        batch.append(u)
        longest = max(longest, L)
    if batch:
        yield batch


def embed_batch(model, convert, n_layers, torch, seqs: list[str]) -> np.ndarray:
    """Mean last-layer embedding per sequence (all <= MAX_RES residues)."""
    _, _, toks = convert([(str(i), s) for i, s in enumerate(seqs)])
    with torch.inference_mode():
        toks = toks.cuda(non_blocking=True)
        if FAST:
            rep = fast_forward(model, toks)
        else:
            rep = model(toks, repr_layers=[n_layers])["representations"][n_layers]
        # mean over residue positions 1..len (token 0 is <cls>), whole batch at once
        lens = torch.tensor([len(s) for s in seqs], device=rep.device)
        pos = torch.arange(rep.shape[1], device=rep.device)
        mask = ((pos >= 1) & (pos <= lens[:, None])).unsqueeze(-1)
        out = (rep.float() * mask).sum(1) / lens[:, None]
    return out.cpu().numpy()


def embed_long(model, convert, n_layers, torch, s: str) -> np.ndarray:
    parts = [s[i:i + MAX_RES] for i in range(0, len(s), MAX_RES)]
    vecs = [embed_batch(model, convert, n_layers, torch, [p])[0] for p in parts]
    w = np.array([len(p) for p in parts], np.float32)
    return (np.stack(vecs) * w[:, None]).sum(0) / w.sum()


# ---------------------------------------------------------------- main ---

def benchmark(seqs, lengths, sizes, n=3000, budget=12000, dtype="fp16"):
    rng = np.random.default_rng(0)
    pick = rng.choice(len(seqs), n, replace=False)
    total_res = lengths.sum()
    for name in sizes:
        model, convert, n_layers, dim, torch = load_model(name, dtype)
        order = pick[np.argsort(lengths[pick])]
        embed_batch(model, convert, n_layers, torch, [seqs[order[0]]])   # warm-up
        torch.cuda.synchronize()
        t = time.time()
        for b in batches(order, lengths, budget):
            short = [u for u in b if lengths[u] <= MAX_RES]
            if short:
                embed_batch(model, convert, n_layers, torch, [seqs[u] for u in short])
            for u in b:
                if lengths[u] > MAX_RES:
                    embed_long(model, convert, n_layers, torch, seqs[u])
        torch.cuda.synchronize()
        dt = time.time() - t
        res_per_s = lengths[pick].sum() / dt
        print(f"{name} [{dtype}, {'lean' if FAST else 'fair-esm'} forward]: "
              f"dim {dim} | {n / dt:,.0f} proteins/s | "
              f"all {len(seqs):,} unique: ~{total_res / res_per_s / 3600:.1f} h | "
              f"embeddings {len(seqs) * dim * 2 / 1e9:.0f} GB | "
              f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
              flush=True)
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def check(seqs, lengths, name, budget=12000, n_short=600, n_long=20):
    """Compare forward-pass versions and precisions with the fair-esm fp32
    reference on real proteins (incl. some > 1,022 residues), then stop."""
    global FAST
    import torch
    rng = np.random.default_rng(1)
    pick = np.concatenate([
        rng.choice(np.flatnonzero(lengths <= MAX_RES), n_short, replace=False),
        rng.choice(np.flatnonzero(lengths > MAX_RES), n_long, replace=False)])
    order = pick[np.argsort(lengths[pick])]

    def run(fast, dtype):
        global FAST
        FAST = fast
        model, convert, n_layers, _, torch_ = load_model(name, dtype)
        out = []
        for b in batches(order, lengths, budget):
            short = [u for u in b if lengths[u] <= MAX_RES]
            res = dict(zip(short, embed_batch(model, convert, n_layers, torch_,
                                               [seqs[u] for u in short]))) if short else {}
            for u in b:
                if lengths[u] > MAX_RES:
                    res[u] = embed_long(model, convert, n_layers, torch_, seqs[u])
            out += [res[u] for u in b]
        del model
        torch_.cuda.empty_cache()
        return torch.tensor(np.stack(out), dtype=torch.float32, device="cuda")

    ref = run(False, "fp32")
    rn = torch.nn.functional.normalize(ref, dim=1)
    sim = rn @ rn.T
    sim.fill_diagonal_(-2)
    nn_ref = sim.argmax(1)
    print(f"\n{name}: {len(order)} proteins ({n_long} longer than {MAX_RES}), "
          f"compared with fair-esm in fp32", flush=True)
    for fast, dtype in [(False, "fp16"), (True, "fp32"), (True, "fp16"), (True, "bf16")]:
        e = run(fast, dtype)
        en = torch.nn.functional.normalize(e, dim=1)
        cos = (en * rn).sum(1)
        s2 = en @ en.T
        s2.fill_diagonal_(-2)
        same_nn = (s2.argmax(1) == nn_ref).float().mean().item()
        label = f"{'lean' if fast else 'fair-esm'} {dtype}"
        print(f"  {label:14s} cosine to reference: min {cos.min().item():.5f}, "
              f"median {cos.median().item():.6f} | same nearest neighbour "
              f"{same_nn:.1%}", flush=True)
    FAST = True


def gpu_test(n=8192, reps=30):
    """Dense matmul TFLOPS with FP32 accumulate. RTX 3090 locked: ~71
    (half rate); with the tensor-core cap lifted it should be well above."""
    import torch
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn(n, n, device="cuda", dtype=dtype)
        b = torch.randn(n, n, device="cuda", dtype=dtype)
        for _ in range(5):
            a @ b
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(reps):
            a @ b
        torch.cuda.synchronize()
        tf = 2 * n ** 3 / ((time.time() - t) / reps) / 1e12
        print(f"{str(dtype).split('.')[-1]:9s} matmul (FP32 accumulate): {tf:6.1f} TFLOPS",
              flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def main():
    global OUT, FAST
    if "--gpu-test" in sys.argv:          # no protein reading needed
        gpu_test()
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--proteins", type=Path, default=Path("data/proteins"))
    ap.add_argument("--model", choices=SIZES, default="esm2_t33_650M_UR50D")
    ap.add_argument("--tokens", type=int, default=12000,
                    help="max (longest length x batch size) per GPU batch")
    ap.add_argument("--benchmark", nargs="*", choices=SIZES, default=None,
                    help="time these sizes (all if none given) on a sample, then stop")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (for tests)")
    ap.add_argument("--progress-every", type=int, default=60, help="seconds")
    ap.add_argument("--save-every", type=int, default=300, help="seconds")
    ap.add_argument("--stop-after", type=float, default=None,
                    help="minutes; save and exit cleanly (for tests)")
    ap.add_argument("--dtype", choices=DTYPES, default="fp16",
                    help="precision; keep one choice for a whole run")
    ap.add_argument("--reference-forward", action="store_true",
                    help="use fair-esm's own forward pass instead of the lean one")
    ap.add_argument("--check", action="store_true",
                    help="compare forward versions / precisions on a sample, then stop")
    ap.add_argument("--check-tokens", action="store_true",
                    help="compare the fast tokeniser with fair-esm's, then stop")
    ap.add_argument("--gpu-test", action="store_true",
                    help="measure matmul TFLOPS (shows whether the cap is lifted)")
    args = ap.parse_args()

    OUT = args.out
    FAST = not args.reference_forward
    keep_awake()
    seqs = unique_proteins(args.genomes, args.proteins)
    lengths = np.array([len(s) for s in seqs], np.int64)
    if args.check_tokens:
        check_tokens(seqs)
        return
    if args.check:
        check(seqs, lengths, args.model, budget=args.tokens)
        return
    if args.benchmark is not None:
        benchmark(seqs, lengths, args.benchmark or SIZES, budget=args.tokens,
                  dtype=args.dtype)
        return

    model, convert, n_layers, dim, torch = load_model(args.model, args.dtype)
    d = OUT / args.model
    d.mkdir(parents=True, exist_ok=True)
    emb_path, done_path = d / "emb.f16", d / "done.npy"
    mode = "r+" if emb_path.exists() else "w+"
    emb = np.memmap(emb_path, np.float16, mode, shape=(len(seqs), dim))
    done = np.load(done_path) if done_path.exists() else np.zeros(len(seqs), bool)

    def save():
        """Flush embeddings first, then the done-list (atomically), so the
        done-list never claims a protein whose embedding is not on disk."""
        emb.flush()
        tmp = done_path.with_name("done.tmp.npy")
        np.save(tmp, done)
        tmp.replace(done_path)
    (d / "RUN_INFO.json").write_text(json.dumps({
        "model": args.model, "dim": dim, "n_unique": len(seqs),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "machine": platform.platform(), "pooling": "mean of last layer over residues",
        "max_residues_per_chunk": MAX_RES, "dtype": args.dtype,
        "forward": "lean (fast_forward)" if FAST else "fair-esm original",
        "stored_as": "float16"},
        indent=2))

    todo = np.flatnonzero(~done)
    order = todo[np.argsort(lengths[todo], kind="stable")]
    # batches are built from length-sorted proteins (little padding), then run
    # in shuffled order so the speed, and the time-left estimate, are
    # representative from the first minutes instead of drifting upwards
    all_batches = list(batches(order, lengths, args.tokens))
    np.random.default_rng(0).shuffle(all_batches)
    n_total, res_total = len(seqs), int(lengths.sum())
    res_todo = int(lengths[todo].sum())
    print(f"{args.model} (dim {dim}) -> {d}\n"
          f"  already done {done.sum():,}/{n_total:,} proteins | to embed "
          f"{len(todo):,} ({res_todo / 1e9:.2f} billion residues) in "
          f"{len(all_batches):,} batches\n"
          f"  progress every {args.progress_every} s, saved every "
          f"{args.save_every} s; Ctrl+C is safe (loses at most the last save "
          f"interval), rerun the same command to resume", flush=True)

    def hms(s):
        s = int(s)
        return f"{s // 3600}h{s % 3600 // 60:02d}m"

    t0 = time.time()
    last_save = last_print = t0
    res_done = n_done = 0
    for i, b in enumerate(all_batches, 1):
        short = [u for u in b if lengths[u] <= MAX_RES]
        if short:
            emb[short] = embed_batch(model, convert, n_layers, torch,
                                     [seqs[u] for u in short])
        for u in b:
            if lengths[u] > MAX_RES:
                emb[u] = embed_long(model, convert, n_layers, torch, seqs[u])
        done[b] = True
        res_done += int(lengths[b].sum())
        n_done += len(b)
        now = time.time()
        if now - last_save >= args.save_every:
            save()
            last_save = now
        if now - last_print >= args.progress_every or i == len(all_batches):
            el = now - t0
            res_rate = res_done / el
            print(f"  [{time.strftime('%H:%M:%S')}] "
                  f"{done.sum():,}/{n_total:,} proteins ({done.sum() / n_total:.2%}) | "
                  f"residues {(res_total - res_todo + res_done) / res_total:.2%} | "
                  f"batch {i:,}/{len(all_batches):,} | "
                  f"{n_done / el:,.0f} prot/s, {res_rate / 1e3:,.1f}k res/s | "
                  f"elapsed {hms(el)}, left ~{hms((res_todo - res_done) / res_rate)} | "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | "
                  f"last save {hms(now - last_save)} ago", flush=True)
            last_print = now
            torch.cuda.reset_peak_memory_stats()
        if args.stop_after and now - t0 >= args.stop_after * 60:
            save()
            print(f"stopped after {args.stop_after} min as asked; saved "
                  f"{done.sum():,} done", flush=True)
            return
    save()
    print(f"finished: {done.sum():,}/{n_total:,} embedded "
          f"in {hms(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
