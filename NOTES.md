# Project notes — BacDive genotype-to-phenotype

Rotation project, Tong Wang lab (SIM Lab), Purdue. Started Nov 2026.

## Question

Can microbial phenotypes — metabolite utilization and antibiotic
susceptibility — be predicted from genome sequence, and does a protein
language model representation beat protein-family presence/absence?

Hypothesis: embeddings help where resistance/utilization depends on *which
variant* of a gene is present (point mutations, allele differences), and tie
with presence/absence where the trait depends on simply having the gene.

## Prior work to position against

- Karlsen et al. 2023, FEMS Microbiol Rev, 10.1093/femsre/fuad030 — the review
  Wang sent. Methods survey, food-industry focus.
- Koblitz et al. 2025, Commun Biol, 10.1038/s42003-025-08313-3 — DSMZ group.
  Random Forest on Pfam presence/absence, 8 traits (oxygen tolerance, motility,
  Gram stain, spore formation, growth temperature). Wrote 50,396 predicted
  values back into BacDive. Does NOT cover metabolite utilization or AMR.
- Li, Selim & Kuehn 2023, PLOS Comput Biol, 10.1371/journal.pcbi.1011705 —
  carbon utilization from gene content, using BacDive (4,397 strains), KEGG
  ortholog presence/absence, random forest, out-of-clade splits. Code:
  github.com/zeqianli/CarbonUtilization. **Closest prior work — overlaps
  heavily with the classical arm of this project. Ask Wang about this.**
- AMR ML benchmark 2024, PMC11070729 — 78 species–antibiotic datasets,
  phylogeny-aware folds. Beta-lactams predict worst.

## Data provenance

Source: BacDive REST API via the `bacdive` Python package (API v2).

- Database size at time of fetch: 100,866 strains / 22,125 type strains
  (bacdive.dsmz.de homepage, Nov 2026).
- BacDive IDs are sparse AND blocky. Probed layout (Nov 2026):

      1 - ~34,000          populated   (23,928 records)
      ~34,000 - 95,000     EMPTY       (~61k dead IDs)
      ~100,000 - ~175,000  populated   (the bulk of the database)
      185,000+             empty

  ~101k strains over ~175k IDs. Naively looping 1..180,000 wastes ~610
  requests on the dead block; fetch the two live ranges instead.
- Note: `client.search()` returns the number of IDs *requested*, not the
  number found. Only `client.retrieve()` tells you what actually exists.
- Fetched into `data/raw_strains.jsonl`, one JSON record per line.
- **Release identifier**: each record carries a `General.doi` field of the form
  `10.13145/bacdive<ID>.<YYYYMMDD>.<n>` — the date encodes the release. Record
  the release used in the methods section. Re-fetching only adds *new* IDs;
  corrections to existing records are NOT picked up, so delete and refetch
  clean before finalizing a dataset.
- `client.excludePredictions()` is applied: Koblitz's ML-predicted values are
  excluded, so labels are measurements only. Keep this — training on another
  model's output would mean learning to imitate it.

## Record structure (API v2)

Gotchas found the hard way:

- Genome accessions: `Sequence information` → `Genome sequences` (capital G,
  plural) → `INSDC accession` (e.g. `GCA_003269275`). API v2 changed this
  structure; older docs and the R package show different names.
- A strain can have several assemblies, listed in **no reliable order** (sorted
  by score for only 48% of multi-assembly strains). Entries also carry
  `assembly level` (contig/scaffold/chromosome/complete), `BV-BRC accession`,
  `IMG accession`, `NCBI tax ID`, `description` and a `score`. Some entries
  have no `INSDC accession` (BV-BRC/IMG only) and are skipped.
- `Physiology and metabolism` → `antibiotic resistance` entries have
  `metabolite`, `is resistant`, `is sensitive`. There is **no** `is antibiotic`
  field — filtering on it silently returns nothing.
- `antibiogram` entries are flat dicts of antibiotic → inhibition zone in mm,
  as strings, including ranges like `"10-12"`. Needs real parsing.
- API strip sections are named `API <panel>` (e.g. `API rID32STR`).
- Most strains are missing most sections. All parsers return `[]`/`None`
  rather than raising.

## Audit — full database (102,187 records, Nov 2026 release)

Fetched 102,187 records; BacDive's homepage reports 100,866 strains, so the
dump is complete.

```
strains                 102,187
with genome accession    19,639  (19%)
type strains             22,126
distinct genera           4,145

metabolite utilization   any  30,314   with genome  11,144
API tests                any  24,738   with genome   6,980
antibiotic resistance    any   6,870   with genome   2,494
antibiogram              any     277   with genome     120
```

**Genome coverage is 19%, not the ~70% seen in the IDs 1-500 pilot.** Low
BacDive IDs are the oldest, best-characterised DSMZ strains. Never quote
pilot rates.

### Metabolite utilization — the strong arm

769,642 (strain, metabolite) pairs after normalisation; 18,613 (2.4%) dropped
because sources disagreed. 907 distinct compounds, 88 pass the thresholds
(>=500 strains, >=10% minority class, >=10 genera).

```
nitrate      2907+ / 4054-   1674 genera / 349 families
maltose      3915+ / 2586-   1519 / 332
esculin      3551+ / 2703-   1401 / 295
sucrose      3510+ / 2376-   1419 / 330
D-mannitol   1956+ / 3545-   1186 / 272
```

Comparison: Kuehn et al. used 4,397 strains total. Top traits here have
4,000-7,000 strains each across 1,000+ genera.

### Antibiotic resistance — thin, but a different regime

25,506 pairs, only 43 conflicts. 241 antibiotics, 8 pass thresholds:

```
chloramphenicol  130+ / 478-   362 genera
tetracycline     169+ / 408-   328
ampicillin       207+ / 364-   342
kanamycin        236+ / 308-   321
gentamicin       196+ / 342-   318
streptomycin     222+ / 296-   312
erythromycin     120+ / 384-   285
0129 (vibriostatic agent, not a clinical antibiotic)  877+ / 507-  347
```

~500-600 strains per drug is tiny next to clinical AMR-ML datasets (tens of
thousands of genomes). **But 300+ genera per drug**, where existing work is
near-exclusively deep-within-species on clinical pathogens.

This reframes the AMR arm. Competing with ResFinder on clinical isolates is
a losing proposition. The question BacDive can uniquely answer is whether
resistance prediction generalises ACROSS genera at all — the 2024 benchmark
found cross-genera gene transfer is rare (8 genes across distantly related
species). No other dataset has this breadth.

### Open data issues

- `glucose` (n=4288) and `D-glucose` (n=4817) are separate rows. Also case
  variants in antibiotics (`Lincomycin`/`lincomycin`, `Oxacillin`/`oxacillin`,
  `penicillin`/`penicillin g`). Case folding is safe; merging stereoisomer or
  near-synonym names is a judgement call that must be documented.
- Conflict rule currently used: a (strain, analyte) pair is kept only if all
  observations agree; contradictory pairs are dropped and counted. Conservative
  — a contradictory label is noise in training and worse in the test set.
- `+/-` ('variable') utilization values are dropped, not guessed at.
- **Assembly choice (decided 2026-11-22): highest BacDive score**, ties broken
  by assembly level (complete > chromosome > scaffold > contig), then by
  accession. Implemented in `bacdive_io.pick_best_genome()`.
  - Score definition (hub.dsmz.de/wiki/bacdive/genomes/): start at 100;
    −25 not in RefSeq; −50 GenBank suppressed / −30 replaced; − contigs/5;
    − (100 − CheckM completeness); − CheckM contamination; floored at 0.
    BacDive states it exists to rank assemblies and recommend a best one.
  - Chosen over level-first because the score also penalises contamination
    (false gene presence) and suppressed/replaced records (likely download
    failures); level-first ignores both (e.g. strain 17: level-first picks a
    scaffold scoring 0 over a contig scoring 38.6).
  - Affects 4,991 strains with >1 INSDC assembly; changes the pick vs. the
    old `genomes[0]` for 2,227 of them (1,636 accessions in
    `accessions.txt`). Labels and strain sets are unchanged.
  - Chosen genome's score is kept as `genome_score`. 620 genome strains (279
    in the metabolite modelling set) have a best score of 0, and 1,508
    modelling strains score < 50. **A minimum-score filter is not yet
    decided** — set it as part of the evaluation protocol, before results.
- **AMR arm design (decided 2026-11-22): per-drug models AND pooling.**
  - Per-drug: antibiotics use `MIN_STRAINS_ABX = 500` (metabolites stay at
    800). Eight drugs pass: O/129 (1,384 strains), chloramphenicol 626,
    ampicillin 621, tetracycline 596, kanamycin 563, gentamicin 540,
    erythromycin 524, streptomycin 518. Error bars will be wide; report them.
    O/129 is a vibriostatic identification agent, not a clinical antibiotic.
  - Pooling ladder, from `dataset_antibiotic_pooled.parquet` (13,643 labels,
    2,489 strains, 200 drugs; `drug_class` / `drug_target` set for the seven
    drugs): single drug (~520–630) → same class (aminoglycosides 1,620) →
    same target (ribosome 30S+50S 3,365) → all drugs (13,643).
  - Caveat: ~1.14 strains per species and 85% type strains, so the AMR arm
    tests cross-genus transfer far more than within-species variant effects.
- Case variants ('Lincomycin'/'lincomycin') are collapsed per strain with the
  same agree-or-drop rule as source conflicts. This removed 3 duplicate rows
  and 1 conflicting pair (strain 170920, glycerol) from the metabolite dataset.

## Plan (updated 2026-11-22)

Compute: CJ's PC only (no RCAC). AMR arm first, metabolite arm as extension.

1. ~~Audit~~ and ~~target selection~~ — done.
2. Download genome DNA for `data/accessions_amr.txt` (2,489) first, then the
   rest of `accessions.txt`. NCBI's download endpoint needs versioned
   accessions (`GCA_x.1`), so resolve versions via the dataset_report
   endpoint first. Log failures; fall back to the next-best assembly.
   **AMR arm done (2026-11-23): 2,488 of 2,489.** The one failure,
   GCA_001050015 (strain 133382, *Mycobacterium malmesburyense*, type
   strain), is suppressed at NCBI and has no other assembly.
3. Gene calling with Prodigal (pyrodigal) on every genome — one tool for all,
   to avoid annotation batch effects. ~1–4 s per genome.
4. Pfam 39.0 scan (pyhmmer, GA cutoffs, all 53,275 families) → strain ×
   family presence/absence. Measured 40–105 s per genome on 12 threads
   (~34 h for the AMR arm, ~6 days for everything). Dedup identical proteins.
   **AMR arm done (2026-11-23): all 2,488 genomes**, split between the PC
   (1,608, forward) and a MacBook (880, `--reverse`); which machine did each
   genome is in `data/pfam_hits/SCANNED_BY.csv`, run details in
   `RUN_INFO.json` (PC) and `RUN_INFO_mac.json` (Apple ARM).
   - Cross-machine check (9 genomes scanned on both): proteins identical;
     every (protein, family) pair and domain count identical, so the
     presence/absence table does not depend on the machine. Bit scores
     differ in the last rounded digit, and 3 of ~86,000 rows have a domain
     envelope shifted (1–14 residues) — floating-point differences between
     Apple ARM and x86. Matters only if scores or envelopes are used
     directly (e.g. cutting domains for ESM-2); then rescan on one machine.
   - Sanity: median 87% of proteins with ≥1 Pfam domain, median 2,769
     families per genome, 54 ribosomal-protein families in ≥95% of genomes.
     Lowest coverage (23–58%) is in score-0, highly fragmented assemblies,
     which bears on the minimum-score decision.
   - Single resistance families barely separate resistant from sensitive
     (e.g. chloramphenicol resistant 29% with CAT vs 23% without), so the
     known-gene baseline (step 5) matters.
5. Known-gene baseline for AMR (AMRFinderPlus or DIAMOND vs CARD).
   **Done (2026-11-23): `src/10_amr_hmm.py` → `data/amr_hits/`,
   `src/11_baseline_amrgenes.py` → `results/baseline_amrgenes[_folds].csv`.**
   - AMRFinderPlus itself needs Linux/macOS (no WSL or Docker here), so
     this is its HMM step only, run with pyhmmer: database 2026-10-29.1,
     798 NCBIfams HMMs, rules from the AMRFinderPlus methods page (full
     score ≥ tc1 and best domain ≥ tc2 from fam.tsv; best family per
     protein; reportable = 0 "decoy" families dropped). No BLASTP step, so
     gene families rather than named alleles, and BLAST-only genes and
     point mutations are missed. ~2.3 s/genome on 12 threads.
   - 7,648 hits in 2,488 genomes (5,274 AMR type); 242 AMR families in
     ≥ 2 genomes. Sanity: mecA/mecR1/mecI + blaZ in *S. epidermidis*,
     blaOXA in *C. jejuni*, blaCVI in *C. violaceum*.
   - **Known resistance genes explain little of BacDive's resistance.** A
     gene of the drug's class is present in 6–15% of genomes for most
     drugs (beta-lactam 52%), while 24–46% are resistant. Rule "carries a
     matching gene → resistant": MCC 0.24–0.27 for ampicillin,
     chloramphenicol, tetracycline; ≈ 0 for the aminoglycosides; 0 for
     O/129 (the trimethoprim/dfr mapping was a hypothesis and failed:
     3 genomes). Gene-only models lose to taxonomy in grouped splits.
   - Interpretation: mostly type strains from the environment, whose
     resistance is largely intrinsic and lineage-wide (membranes, pumps,
     targets), plus label noise across labs and methods. Known-gene
     catalogues are built mainly from acquired genes in clinical pathogens.
   - **Trained taxonomy reference** (`src/12_taxonomy_reference.py` →
     `results/baseline_taxonomy_trained_folds.csv`): logreg/forest on
     one-hot taxonomy alone match "genes + taxonomy", so those apparent
     gains were taxonomy, not genes. Against the best of the three
     taxonomy references per fold (deliberately strict), only **Pfam
     logreg on chloramphenicol** still wins consistently (5/5 family
     folds, 4/5 genus folds); ampicillin drops to 3/5.
6. ESM-2 embeddings of selected families (GPU, alongside step 4).
   **Decided 2026-11-23: embed all proteins ("option 1"), then cluster
   embeddings → genome × cluster presence → same models.** Embedding only
   the known-gene proteins was dropped after step 5. Mean-pooling a whole
   proteome is a lineage fingerprint and would dilute single genes, so
   clusters are the main design.
   - Separate env `esm` (`environment-esm.yml`: torch 2.14.1+cu130,
     fair-esm 2.0.0), so PyTorch can't break `g2p`.
   - `src/13_esm_embed.py`: 10.31M proteins → 9.36M unique (identical
     sequences embedded once; `data/esm/genome_map.parquet`), 3.02 billion
     residues. Per protein: mean of the last layer over residues; proteins
     > 1,022 aa cut into chunks, length-weighted. Stored float16 memmap.
     Resumable (checkpoint every 5 min; tested with a forced kill: the
     resume point was exact and saved embeddings matched fresh ones,
     cosine 1.00000).
   - Speed work, each step verified: a lean forward pass with the same
     weights and maths (no layout copies, cuDNN / memory-efficient fused
     attention; this Windows build has no FlashAttention), and a lookup-
     table tokeniser (tokens identical on 20,000/20,000 proteins). Against
     fair-esm in fp32 on 620 proteins: lean fp32 cosine 1.00000 / 100%
     same nearest neighbour; lean fp16 min 0.99968 / 99.5% (fair-esm's
     own fp16: 0.99903 / 99.2%); bf16 min 0.99477 / 97.9% → **fp16**.
   - RTX 3090 time for all proteins, 650M fp16: fair-esm code ~41.5 h →
     lean ~23.6 h → ~16.2 h with CJ's "gpu-unlock" tensor-core mod
     (matmul 71.5 → 119.7 TFLOPS; ESM's GEMMs are FP32-accumulate
     `s16816gemm`, the capped path). Results unchanged with the unlock.
     35M: ~2.3–2.8 h.
   - **650M run done (2026-11-24)**, ~16 h at 162 proteins/s. The GDDR6X
     memory hit 110 °C and throttled (SW thermal slowdown) until a fan on
     the backplate held it at 92–100 °C. Checks: all 9,363,100 done; no
     non-finite or all-zero rows; vector lengths 4.3–10.3; 420 random
     proteins re-embedded from scratch (20 of them > 1,022 aa) match the
     stored ones at cosine 1.00000.
   - **Clusters (`src/14_esm_cluster.py`)**: spherical k-means on the GPU
     (embeddings centred, scaled to length 1, i.e. cosine), fitted on a
     random 4M proteins, 30 rounds, then every protein put in its nearest
     cluster. k = 5,000 / 20,000 / 50,000, with **20,000 the main one**
     (close to Pfam's 28k families), fixed before any results. 4.5 min in
     total; in the last round 0.84 / 0.43 / 0.17% of proteins still
     changed cluster. Median 1,639 / 415 / 166 unique proteins per
     cluster. Output: `data/esm/<model>/clusters_k*.npz`,
     `data/esm_k*_matrix.npz` (same layout as `pfam_matrix.npz`).
     The clustering sees no labels; it does see test-fold proteins, like
     a protein-family database built from all genomes.
   - Sanity vs Pfam (300 random genomes, 1.22M proteins, 86% with a Pfam
     hit): cluster purity 57 / 77 / 85% (share of proteins whose best Pfam
     family is their cluster's most common one; shuffled Pfam 2.3 / 3.6 /
     6.0%). A Pfam family spreads over a median of 3 clusters. So ESM
     clusters are roughly Pfam families split finer, plus clusters for
     the 14% of proteins with no Pfam hit.
   - **Results: ESM clusters ≈ Pfam** (09 `--features esm_k*`, then
     `src/15_compare_esm.py` → `results/compare_esm_amr.csv`). Logreg,
     mean MCC over the 8 drugs: genus split 0.36 / 0.37 / 0.40 (k = 5k /
     20k / 50k) vs Pfam 0.36 and best taxonomy 0.39; family split 0.26 /
     0.26 / 0.27 vs Pfam 0.25 and taxonomy 0.32. The same two drugs beat
     taxonomy as with Pfam: ampicillin, genus split (k = 20k 0.46 vs
     0.35, 5/5 folds) and chloramphenicol, family split (0.39 vs 0.23,
     4/5). No new drug.
7. Splits (random / held-out genus / held-out family), written once.
   **Done (2026-11-23): `src/08_splits.py` → `results/splits_amr.csv`.**
   5 folds per scheme, assigned per strain (shared by every drug and the
   pooled models); grouped folds balanced greedily, fixed seed.
   - Taxonomy had to be cleaned first, or the family split leaks. BacDive
     records placement per strain: after reclassifications 14 genera (126
     strains) sat in two families (e.g. *Bradyrhizobium* in
     Bradyrhizobiaceae and Nitrobacteraceae), and 10 of them straddled
     family folds. Phyla mixed pre- and post-2021 names (26 names → 19
     phyla). Fix (`clean_ranks()`): synonyms unified, then every genus gets
     one placement — the most common fully assigned one across all of
     BacDive. *Aliarcobacter* has none anywhere and is set by hand (LPSN);
     5 genera only partly placed get their own group at the missing ranks.
     The script asserts no genus spans two folds in either grouped split.
   - Known residual: families/orders renamed between genera (not within a
     genus) still count as different groups, so the family split is
     slightly easier than its name says. A genome-based taxonomy (GTDB)
     would fix this if it matters.
8. Models: per drug and pooling ladder; MCC + balanced accuracy, never plain
   accuracy. The random-vs-held-out gap is the first real result.
   **First baseline done (2026-11-23): `src/09_baseline_pfam.py` →
   `results/baseline_pfam_amr.csv`**, per drug only (pooling not yet).
   Settings fixed in advance, no tuning: all genomes kept (score-0
   sensitivity run still to do); features = Pfam presence for the 15,252
   families in ≥1% of genomes; L2 logistic regression (C=0.1) and random
   forest (500 trees), both class-balanced. Reference model "taxonomy"
   uses no genome: majority label of the closest training relatives, from
   genus up through family, order, class, phylum.
   - Random splits flatter everything: taxonomy alone reaches MCC
     0.24–0.54, Pfam 0.32–0.57.
   - **With a fair taxonomy reference, Pfam mostly ties.** On held-out
     families taxonomy still gets MCC 0.12–0.38 from order/class/phylum
     alone (Gram-type-level knowledge). An earlier version that stopped at
     family made Pfam look far better (taxonomy ≈ 0); that comparison was
     unfair and is superseded.
   - Pfam beats taxonomy consistently (≥4 of 5 folds) only for
     **chloramphenicol** (logreg, family split: +0.24 MCC, 5/5 folds) and
     **ampicillin** (+0.05–0.11, 4–5/5 folds, both grouped splits). The
     other six drugs tie within fold noise (fold SD ±0.1–0.2).
   - So far the AMR signal Pfam captures beyond relatedness is drug-specific;
     the known-gene baseline (step 5) is the next test.
   - **Two follow-up checks (2026-11-23)**, per-fold MCC now saved in
     `results/baseline_pfam_amr[_noscore0]_folds.csv`:
     - Pfam + one-hot taxonomy (`logreg+tax`, `forest+tax`) changes MCC by
       only ~±0.02 versus Pfam alone. Pfam presence/absence already encodes
       lineage (which ~2,800 families a genome has is a taxonomic
       fingerprint), so "Pfam ≈ taxonomy" means the models largely use
       Pfam *as* taxonomy.
     - Excluding score-0 genomes (`--exclude-score-zero`, 121 labels,
       2.6%) moves results by ≤ ~0.05, within noise: poor assemblies are
       not what limits the models. Keeping all genomes stays the default.
     - Robust across both: chloramphenicol (logreg, family split +0.23,
       5/5 folds) and ampicillin (+0.05–0.15, 4/5). Both are drugs where
       resistance is often one specific acquired gene (CAT,
       beta-lactamases), which points to the known-gene baseline next.
   - **Pooled: multi-task neural network (2026-11-24),
     `src/16_multitask_nn.py`** (esm env, GPU, ~1 min per run). One network
     for all 8 drugs: features as in 09 → 256 hidden units → 8 outputs;
     loss only on drugs a strain was tested on, classes balanced per
     drug; AdamW; stops on a held-out 15% of training groups that copies
     the outer split (genera for genus, families for family); 5 seeds
     averaged. Settings fixed before running. 2,244 strains, 5,370
     labels; 782 strains have ≥ 2 drugs.
     - It overfits fast: the best epoch is a median of 3 (range 1–8),
       with 5M weights against ~1,500 training strains. A 10× lower
       learning rate (`--lr 1e-4`, chosen from the epoch count, not from
       scores) gives the same results.
     - Control (`--single`): the same network trained one drug at a time.
     - Mean MCC over the 8 drugs, genus / family split:

       | | Pfam | ESM k=20k |
       |---|---|---|
       | best taxonomy | 0.39 / 0.32 | 0.39 / 0.32 |
       | logreg | 0.36 / 0.25 | 0.37 / 0.26 |
       | network, one drug | 0.38 / 0.26 | 0.39 / 0.25 |
       | network, all drugs | 0.40 / 0.30 | 0.38 / 0.30 |

     - Sharing across drugs helps on the family split only (+0.04 Pfam,
       +0.05 ESM over single-drug; wins 24–25 of 40 drug-folds, so
       moderate evidence). On the genus split, the network's small edge
       over logreg comes from being a network averaged over seeds, not
       from sharing.
     - **Still nothing beats taxonomy on average.** Chloramphenicol stays
       the one robust win (family split, multi-task Pfam 0.41 vs 0.23).
       Ampicillin's genus-split win is logreg only (multi-task 0.35).
     - Conclusion so far: with ~2,500 genomes, better features (ESM) and
       better models (multi-task) change little; the limit is data and
       how closely resistance follows lineage.
   - **More antibiotics as extra outputs (2026-11-24,
     `16 --all-drugs 30`)**: every antibiotic with ≥ 30 labels in
     `dataset_antibiotic_pooled.parquet` is its own output. That gives 63
     drugs, 12,574 labels and 2,461 strains (244 of them have none of the
     8 drugs), still scored on the 8 drugs and the same folds. All labels
     of a test strain stay out of training. The 8 drugs' labels were
     checked to be identical in both tables. Drug classes were not used
     to group drugs: `drug_class` is filled only for the 8 drugs, and 35%
     of strains tested on ≥ 2 aminoglycosides (187 of 538) disagree
     between them.
   - Six candidates for one final model, picked by a rule fixed in
     advance: best mean MCC over the 8 drugs on the family split.
     Pfam+ESM averages the two networks' out-of-fold probabilities
     (`data/oof_*.parquet`; the 8-drug reruns reproduced the committed
     scores exactly).

     | | family | genus | random |
     |---|---|---|---|
     | Pfam 8-drug | 0.303 | 0.395 | 0.433 |
     | **Pfam 63-drug** | **0.317** | 0.378 | 0.433 |
     | ESM 8-drug | 0.301 | 0.382 | 0.438 |
     | ESM 63-drug | 0.297 | 0.388 | 0.448 |
     | Pfam+ESM 8-drug | 0.312 | 0.403 | 0.431 |
     | Pfam+ESM 63-drug | 0.310 | 0.394 | 0.447 |
     | best taxonomy | 0.324 | 0.392 | 0.453 |

     Pfam 63-drug wins by the rule, but all six are within ~0.02 (it
     beats Pfam 8-drug in only 22 of 40 drug-folds and is slightly worse
     on the genus split). So the extra drugs and the ESM average make no
     real difference. Pfam alone also keeps prediction simple (no GPU).
   - **Final model + predictor (2026-11-24).** `src/17_train_final.py`
     (esm env) trains Pfam 63-drug on all strains (5 seeds; stopping
     hold-out by genus) and saves `data/models/amr_pfam.npz`: weights,
     feature list, the per-drug test MCC, and the 2,488 reference genomes
     for nearest relatives. `src/predict.py <genome.fna[.gz]>` (g2p env,
     ~50 s) runs Prodigal plus a Pfam scan restricted to the model's
     15,252 families (GA cutoffs are bit scores, so the calls match the
     full scan). It runs the network in numpy and prints, for the 8
     drugs only: P(resistant), the lab results of the 10 closest training
     genomes (Jaccard on Pfam), and the tested MCC on unseen genus /
     family.
     - Checks: on 3 genomes the predictor's features equal the training
       table (0 differences); every run first checks its numpy maths
       against the network's saved outputs (to 1e-4).
     - *Aeromonas media* GCA_045014805, which is in the training data:
       7/8 drugs match the lab (erythromycin wrong). No fair test on an
       outside genome yet; the honest accuracy is the fold MCC (family
       split: chloramphenicol 0.43 down to tetracycline/streptomycin
       0.21).
     - Windows: run 17 via `conda run -n esm` (numpy maths needs the env
       activated). The 17 self-check is done in torch, because numpy
       matmul next to torch hits the duplicate-OpenMP crash.
     - Output (CJ's request): three short tables (genome, closest
       training genomes, prediction), with calls Resistant ≥ 0.6 /
       Probably Resistant 0.5–0.6 / Probably Susceptible 0.4–0.5 /
       Susceptible ≤ 0.4, and reliability high / medium / low from the
       tested family-split MCC. The genome itself is left out of
       "relatives". Step lines with progress bars (loading Pfam ~32 s,
       scan ~13 s). Caching the Pfam subset was tried and dropped
       (pyhmmer's HMM.write hung on Windows).
     - `--esm`: `src/esm_features.py` runs in the esm env (started by
       predict.py with that env's DLL folders on PATH), embeds the
       proteins with ESM-2 650M (~30 s) and assigns 14's k = 20,000
       clusters. The ESM 63-drug network (`17 --features esm_k20000` →
       `data/models/amr_esm_k20000.npz`) is averaged with the Pfam one,
       and the tested MCC of that average is shown. Check: a training
       genome's clusters match the training table in 3,038 / 3,039 (one
       protein at a boundary; fp16 GPU batching). Pfam-only output is
       unchanged. Same calls as Pfam alone on the test genome, as the
       fold tests predicted (0.310 vs 0.317).
     - **First outside genome: *E. coli* K-12 MG1655** (GCF_000005845.2,
       not in training). Two bugs found and fixed:
       - "In training data" was decided from an identical Pfam profile,
         but K-12 relatives share every family (two training genomes at
         similarity 1.00). It now needs an exact match of the set of
         protein sequences (fingerprint per training genome, built once
         from data/proteins → `data/models/ref_fingerprints.npz`).
       - Relatives were the 10 closest genomes, mostly untested on the
         drug ("0R 0S"). They are now the 10 closest tested on each drug,
         with their mean similarity ("Sim").
     - Result: 4/8 drugs match textbook MG1655 (O/129 R, erythromycin R,
       gentamicin S, streptomycin S). Ampicillin, chloramphenicol and
       tetracycline are called R and kanamycin probably R, but MG1655 is
       susceptible. Cause: BacDive has almost no *E. coli* results for
       these drugs (ampicillin 2 strains, chloramphenicol / erythromycin
       / tetracycline 1 each, all R; none for the aminoglycosides). So
       the closest tested genomes are other Enterobacteriaceae (Sim
       ~0.72–0.78, e.g. intrinsically ampicillin-resistant genera), and
       the model follows them. Rule of thumb: Sim < ~0.8 means the
       relatives are not the same species, so the call is a guess from
       distant relatives.
     - `--all`: every antibiotic the network predicts (63), most reliable
       first, with training-label count. Tested MCC for all 63 comes from
       `16 --all-drugs 30 --score-all` (same training, scoring extended;
       the 8 drugs' scores identical). Family-split MCC across the 63
       ranges from −0.20 to 0.60; 15 are below 0.1, shown as reliability
       "none". 17 retrained reproduces the old weights exactly (new arrays
       only added). With few labels (< 100) the tested MCC itself is
       uncertain.
9. **Interpretation (2026-11-24): what the Pfam model actually uses.**
   `src/18_interpret.py` → `results/interpret_pfam_amr.csv`,
   `results/log_interpret.txt`. This is the stage-9 step planned on
   2026-11-22 (name the gene behind a prediction). **Prokka/Bakta turned
   out not to be needed:** AMRFinderPlus (10) already stores a
   `gene_symbol` per protein, so Pfam families are joined to gene names
   through `protein_id` (`data/pfam_on_amr.tsv`: 163 families sit on an
   AMR protein, across the 1,760 genomes carrying one). Family names come
   from the Pfam HMM headers (`data/pfam_names.tsv`).
   - Logreg (09 settings) fitted on all strains of a drug, in-sample on
     purpose: this asks what the model weights, not how well it does.
   - **For every one of the 8 drugs, 0 of the top 8 families sit on any
     known resistance protein.** The top features are metabolic or
     unknown-function families (chloramphenicol: DUF7133, MC_hydratase,
     TrmB, Trp_halogenase; ampicillin: Pro_racemase, DUF2938, DUF2867).
   - The mechanism families rank low and barely separate R from S:
     Beta-lactamase2 (bla, blaTEM, blaZ) is #2,597 of 15,252 and sits in
     87% of resistant **and** 87% of sensitive strains; CPT
     (chloramphenicol phosphotransferase) #1,879, 14% vs 10%; DHFR_1 for
     O/129 #15,218 with a *negative* weight (87% R vs 93% S). Erythromycin
     is the one partial exception: Esterase #117 (91% vs 82%) and
     UDPGT/mgt #251 (35% vs 18%).
   - **So the chloramphenicol and ampicillin wins over taxonomy are real
     (the fold MCCs stand) but do not come from the classic enzymes.** The
     earlier mechanistic reading ("the genome wins where one enzyme causes
     resistance") is not supported by our own data; the slide saying so was
     corrected.
   - Why: a Pfam family is broad. PF13354 "Beta-lactamase2" covers
     housekeeping relatives as well as resistance alleles, so presence of
     the family cannot separate them. Same ceiling as the known-gene
     baseline (step 5), and the reason finer ESM clusters were worth
     trying — at k = 20,000 they did not break it either.
   - Caveat: L2 at C=0.1 spreads weight over correlated families, so a rank
     on its own is weak evidence. The prevalence columns (in R vs in S) are
     model-free and carry the conclusion.
10. **Distance-based splits (2026-12-01), the PI's suggestion.** He argued
   the family split is still too close: both the genome model and the
   taxonomy baseline may exploit relatedness, and a test set far from all
   training genomes (but coherent in itself) might show the genome model
   ahead.
   - Quick check first (`src/19_distance_check.py`, no retraining): each
     existing out-of-fold prediction tagged with the Pfam-content
     similarity of its nearest training genome. The splits overlap heavily
     in distance (family split median nearest similarity 0.64, 10% of its
     test strains ≥ 0.71; genus 0.69; random 0.75), so per-split averages
     mix near and far strains. The network's lead over the best taxonomy
     reference grew with distance (−0.03 to +0.11 MCC by bin). Not driven
     by assembly quality (r = 0.0 with genome score); mildly by genome size
     (r = 0.36).
   - Full version. **Distance** (`src/20_gtdb_distance.py`): GTDB release
     232 (Apr 2026) bac120/ar53 trees + taxonomy (12 MB, MD5s checked, in
     `data/gtdb/`). Our genomes matched by assembly number (GCA/GCF and
     version ignored) → GTDB species → its representative leaf; patristic
     distance between leaves (same species = 0; bacteria vs archaea = ∞).
     2,410 of 2,488 placed (78 left out). Distances follow the ranks:
     median same genus 0.06, family 0.16, order 0.33, class 0.64,
     phylum 1.09, different phylum 1.52.
   - **Splits** (`src/21_gtdb_splits.py` → `results/splits_gtdb.csv`):
     single-linkage clusters at threshold t, whole clusters dealt into 5
     folds, so every test genome is more than t from every training genome
     (asserted per fold). t = 0.05 / 0.15 / 0.25 / 0.40, fixed from cluster
     sizes alone: above 0.40 the largest cluster exceeds a third of the
     genomes, and at 1.0 98% chain into one, so a guaranteed phylum-level
     separation is impossible in this data. No drug-fold lacks either class.
   - Network on these folds: `16 --splits-file results/splits_gtdb.csv`
     (inner hold-out groups by the matching cluster). The default path was
     re-run first and reproduced the committed scores exactly.
   - **Evaluation** (`src/22_gtdb_eval.py`, chart `src/23_gtdb_chart.py` →
     `results/gtdb_eval_chart.html`). Mean MCC over 8 drugs, 95% cluster
     bootstrap (1,000 resamples):

     | | t > 0.05 | t > 0.15 | t > 0.25 | t > 0.40 |
     |---|---|---|---|---|
     | Pfam network | 0.40 | 0.36 | 0.35 | 0.30 |
     | best taxonomy (of 3, picked after scoring) | 0.38 | 0.32 | 0.29 | 0.26 |
     | GTDB-tree nearest-relatives (k=10) | 0.31 | 0.21 | 0.22 | 0.16 |
     | Pfam logreg | 0.37 | 0.31 | 0.26 | 0.22 |
     | **network − best taxonomy** | +0.02 [−0.01, +0.05] | **+0.04 [+0.00, +0.08]** | **+0.05 [+0.01, +0.09]** | +0.04 [−0.00, +0.09] |

   - **The PI was partly right.** With guaranteed distance, the network
     beats the strict taxonomy bar by +0.04–0.05 from family-level distance
     outward, intervals at or above zero — which the BacDive family split
     (0.317 vs 0.324) did not show. Same drugs as before plus erythromycin:
     chloramphenicol +0.12 to +0.29, ampicillin +0.05 to +0.13,
     erythromycin +0.04 to +0.15; streptomycin loses (−0.02 to −0.12).
     Erythromycin is also the one drug whose top features included
     resistance families (step 9).
   - **But taxonomy does not collapse** (still 0.26 at t > 0.40), the gap
     does not keep widening past ~0.25, and by distance to the nearest
     training genome the advantage vanishes beyond ~0.6 (≈ class level):
     there every model scores ~0.16–0.24.
   - **Pfam logreg = taxonomy logreg at every threshold** (0.37/0.31/0.26/
     0.22 both): the linear Pfam model learns nothing beyond taxonomy even
     at distance. The gain is the multi-task network's.
   - **ESM-2 and Pfam + ESM-2 (2026-12-02).** Same network on ESM-2
     k=20,000 clusters (`16 --features esm_k20000 --splits-file ...`), and
     the average of the two networks' probabilities (what `predict.py --esm`
     does):

     | | t > 0.05 | t > 0.15 | t > 0.25 | t > 0.40 |
     |---|---|---|---|---|
     | ESM-2 network | 0.40 | 0.36 | 0.29 | 0.24 |
     | Pfam + ESM-2 | 0.41 | 0.37 | 0.32 | 0.28 |
     | Pfam + ESM-2 − best taxonomy | +0.03 [+0.00, +0.05] | +0.05 [+0.01, +0.09] | +0.03 [−0.03, +0.08] | +0.03 [−0.01, +0.07] |

     ESM-2 matches Pfam up to family-level distance, then falls back to the
     taxonomy line (−0.02 at t > 0.40). Averaging helps by 0.01 when test
     genomes are close and costs 0.02–0.03 when they are far, so for distant
     genomes **Pfam alone is the better choice**; `--esm` in the predictor
     is not worth it there.
   - Caveats: the network was chosen earlier as the final model on these
     same strains (mild selection effect); the bootstrap resamples clusters
     within fixed folds, so it misses fold-assignment and training noise;
     with 80 clusters at t > 0.40 the intervals are wide; 78 unplaced
     genomes are excluded, so numbers are not directly comparable with the
     rank-based splits.

11. **Attention network on ESM-2 (2026-12-02): reading every protein.**
   The k-means step in 14 throws away which protein is which and how
   strongly it resembles anything. An attention network (gated attention
   multiple-instance learning, Ilse et al. 2018) instead reads every
   protein of a genome and learns, per drug, how much weight each one gets.
   - `24_esm_pca.py`: 1,280 → 256 numbers per protein by PCA (fitted on 1M
     proteins, no labels; keeps 93.3% of the variance, reconstruction
     cosine 0.996), so all 9.36M proteins fit on the GPU (4.8 GB).
   - `25_attention_mil.py`: protein → 128 hidden → one attention head per
     drug (63, multi-task as in 16) → weighted average of proteins →
     P(resistant). Same labels, strains, splits and folds as 16 on the
     GTDB splits; 5 seeds per fold averaged; group hold-out for early
     stopping. Settings were fixed before seeing results, except that one
     timing fold's test score was printed while checking speed. 100
     networks in 1.6 h (GPU throttled to ~50% with `gpu_throttle.py`, max
     73 °C, 2 heat pauses). `--final` trains 5 seeds on all strains and
     saves the 20 most-attended proteins per genome per drug.
   - Result (22, mean MCC over the 8 drugs):

     | | t > 0.05 | t > 0.15 | t > 0.25 | t > 0.40 |
     |---|---|---|---|---|
     | Attention network | 0.38 | 0.32 | 0.28 | 0.25 |
     | Best taxonomy reference | 0.38 | 0.32 | 0.29 | 0.26 |
     | Attention − best taxonomy | −0.00 [−0.03, +0.03] | +0.00 [−0.05, +0.05] | −0.01 [−0.07, +0.05] | −0.01 [−0.05, +0.04] |
     | Pfam network (for reference) | 0.40 | 0.36 | 0.35 | 0.30 |

     **The attention network ties taxonomy at every distance and is below
     the Pfam network** (and below the simpler ESM-2 clusters network up to
     family distance). Reading every protein did not help.
   - What it attends to (`26_attention_interpret.py`, in-sample on the
     `--final` models): **never known resistance genes.** For every drug
     the most-attended protein / top 5 / top 20 is an AMRFinderPlus AMR
     gene in ≤ 0.8% of genomes, at or below chance; a gene of the drug's
     own class is in the top 5 for 0% of the resistant carriers. Instead
     the top proteins are outer-membrane systems (TonB-dependent receptors,
     SusD/RagB: the Bacteroidetes nutrient-uptake machinery), flagellar
     parts and transposases. Some of this follows the label through
     lineage: in gentamicin-resistant genomes SusD/TonB proteins are in the
     top 5 2–6× more often than in susceptible ones (Bacteroidetes, often
     intrinsically aminoglycoside-resistant), and RND efflux pumps are
     favoured in chloramphenicol-resistant genomes (0.20–0.24 vs 0.09–0.14).
     The same genome shares 43% of its top-5 proteins across drugs. So the
     network mostly recognises *what kind of bacterium* a genome is, which
     is why it scores like taxonomy. Same conclusion as step 9 for Pfam.
   - Caveats: attention weight ≠ mechanism; the interpretation is
     in-sample; one fixed setting was tried (no tuning), so a better-tuned
     attention model may do better, though nothing here suggests a large
     gain; PCA to 256 numbers loses 7% of the variance.

12. **Is 0.40 MCC the models' limit or the data's? (2026-12-02)** Five
   unrelated models all land at 0.38-0.41, so CJ asked which one it is.
   `27_label_ceiling.py` measures it without training anything.
   - **The labels are not the limit.** Two genomes with nearly the same
     gene content (Pfam Jaccard < 0.02, 111 pairs) carry different labels
     only 2.7% of the time; two strains of the same GTDB species disagree
     1.6% over the 7 real antibiotics (368 pairs; 12% including O/129,
     whose 317 same-species pairs disagree 24% - it is a vibriostatic
     agent, not a clinical antibiotic). Reading that 1.6-2.7% as pure
     measurement error implies about 1-4% noise per label and a ceiling
     of **MCC 0.92-1.00** for a perfect model. Nothing like 0.40.
   - **Disagreement rises steeply with distance**, to chance by the time
     genomes are far apart:

     | Pfam Jaccard distance | pairs | labels disagree |
     |---|---|---|
     | < 0.02 | 111 | 2.7% |
     | 0.05-0.1 | 311 | 14.5% |
     | 0.1-0.2 | 2,773 | 20.4% |
     | 0.2-0.35 | 47,357 | 30.1% |
     | > 0.5 | 1,623,126 | 47.6% (chance is 45%) |

   - **Almost all of that agreement is genus-level.** Shuffling labels
     among the strains of each genus and recomputing moves the near bins
     by 1-2 points at most (2.7% -> 4.1%, 12.1% -> 14.9%), and the far
     bins not at all. So in this dataset resistance behaves like a
     property of the genus, which is the same conclusion steps 9 and 11
     reached from the feature side.
   - **Our models score like a genus lookup table.** Leave-one-out
     majority vote within a group, pooled over the 8 drugs, over the
     strains that have a same-group neighbour [95% bootstrap over groups]:

     | group | strains | groups | MCC |
     |---|---|---|---|
     | order | 5,116 | 57 | 0.48 [0.39, 0.55] |
     | family | 4,778 | 133 | 0.46 [0.39, 0.52] |
     | genus | 3,412 | 267 | 0.49 [0.41, 0.55] |
     | **GTDB species** | **372** | **102** | **0.70 [0.56, 0.82]** |

     (Pooling across drugs inflates MCC by about 0.09 against the
     per-drug mean we report elsewhere, so genus ~ 0.40 and species
     ~ 0.58 on the per-drug scale.) Knowing the genus is worth about what
     our best model scores. **Knowing the species is worth much more -
     but only 5% of strains have another labelled strain of the same
     species.**
   - **So the binding constraint is sampling density, not labels and not
     architecture.** ~550 strains per drug spread over 300+ genera leaves
     roughly two strains per genus, and almost never two of a species.
     The signal that exists below genus is real but we have too few
     neighbours to learn it. Consistent with 22's distance table: test
     genomes with a training genome within 0.15 score 0.41-0.45, those
     beyond 0.6 score 0.15-0.24.
   - Expected payoff, in order: (a) more labelled strains in species we
     already have, which is the only change that moves the binding
     constraint; (b) point-mutation features (gyrA, parC, rpsL, rrs, 23S)
     - the one mechanism class our presence/absence features cannot see
     at all; (c) model-side tuning, worth maybe 0.01-0.02.
   - Caveats: the near-distance bins rest on few pairs (111 and 40);
     the species-level 0.70 rests on 372 strains in 102 species and swings
     from -0.06 to 1.00 per drug; near-identical genomes often come from
     one study, so their labels may agree partly for that reason; the
     lookup ladder is leave-one-out but in-sample in every other respect,
     so it is an upper bound on what a lookup table of that resolution
     delivers, not an achievable out-of-fold score.

13. **Hunting the missing genomes (2026-12-02).** Step 12 said the
   binding constraint is sampling density, and the obvious lever is the
   3,626 labelled strains BacDive links no genome to (only 9% type
   strains, against 86% of the ones we model). `28_find_missing_genomes.py`
   went after them. The PI suggested this on 2026-11-22.
   - **Method that works: exact identifier matching against GTDB
     metadata.** BacDive records name a strain's culture-collection
     deposits (DSM 21000, ATCC 49717, CIP 103668), and GTDB's
     `bac120_metadata.tsv.gz` carries `ncbi_strain_identifiers` for all
     901,341 genomes it has placed. Both sides are reduced to normalised
     deposit codes, plus (species, strain designation) pairs, and
     intersected, requiring the genus to agree.
   - **Two methods that do NOT work**, recorded so nobody repeats them:
     NCBI `assembly` esearch for "<organism> AND <collection number>"
     found 2/45 on a control of strains that certainly have genomes - the
     assembly index does not carry collection numbers. NCBI `biosample`
     esearch finds the strain (43/45 on the same control) but a BioSample
     is not a genome: none of the target hits had an assembly linked.
     **Any method here needs a positive control before its rate means
     anything** - the first two both looked like real answers.
   - **Recall, measured** (`28 --control`, the same matching run on the
     2,235 modelled strains that have a deposit code and certainly do
     have a genome): **84%**, and 1,435 of those matches landed on the
     very accession BacDive had independently chosen.
   - **Result: 86 of 3,626** (41 by deposit code, 45 by designation), 51
     of them in a species we already have, adding 147 labels. Correcting
     for 84% recall, about 100 of the 3,626 have a genome anywhere.
     **So BacDive's "no genome" is essentially accurate: these strains
     have never been sequenced.** CIP (Institut Pasteur) alone is 1,154
     of the 2,363 strains with a deposit code and yielded almost nothing.
   - **This lever is nearly empty.** It adds ~4% more strains, not the
     2-3x that would move the species-level density the ceiling check
     pointed at. Getting that density needs either new sequencing or a
     different phenotype source (BV-BRC / NCBI Pathogen Detection, deep
     in ~10 clinical species, which trades our 300+ genus breadth away).
   - Caveats: the 11 matches where BacDive's species and NCBI's disagree
     are deposit-code matches and look like genuine reclassifications
     (*Agrobacterium radiobacter*/*tumefaciens*), but they are worth a
     look before use; designation matching requires the species to agree
     and a 4+ character alphanumeric token, which spot-checked clean
     (*Vibrio cholerae* N16961, *E. coli* HB101) but is weaker evidence
     than a deposit code; GTDB holds only genomes that pass its quality
     filters, so a very poor assembly of one of these strains would be
     invisible here.

14. **Does the number of ESM-2 clusters matter? (2026-12-02)** Step 10
   left a guess on the table: ESM-2 fades faster than Pfam at distance
   because k-means clusters at k=20,000 are fine enough to be
   lineage-specific, so *fewer, coarser* clusters should hold up better.
   CJ asked for the test. Same network, same GTDB splits, k = 5,000 /
   20,000 / 50,000 (mean MCC over the 8 drugs):

   | | t > 0.05 | t > 0.15 | t > 0.25 | t > 0.40 | lost |
   |---|---|---|---|---|---|
   | ESM-2 k=5,000 | 0.407 | 0.363 | 0.305 | 0.260 | 0.146 |
   | ESM-2 k=20,000 | 0.401 | 0.363 | 0.294 | 0.237 | 0.165 |
   | ESM-2 k=50,000 | 0.388 | 0.338 | 0.297 | 0.250 | 0.137 |
   | Pfam network | 0.397 | 0.360 | 0.346 | 0.299 | 0.098 |

   **The guess is not supported.** k=5,000 does edge k=20,000 at the
   furthest split (0.260 vs 0.237), which is the predicted direction, but
   k=50,000 beats k=20,000 too, which the hypothesis cannot explain, and
   every gap is ~0.02 against bootstrap intervals of ~±0.10 at t > 0.40
   (step 10). So: **k does not matter in the range we can test.** What is
   consistent is the fade itself - every ESM-2 clustering loses 0.14-0.17
   from the closest split to the furthest, against 0.10 for Pfam. ESM-2
   cluster occupancy is more lineage-bound than Pfam domain content at
   any granularity we tried, and changing k does not fix it.
   - Caveat: one run per k (5 seeds averaged per fold inside 16, but no
     bootstrap here), so only the ~0.1 fade differences are meaningful,
     not the ~0.02 ones between k values.

15. **Point mutations (2026-12-02): the mechanism we were blind to.**
   Everything so far reads gene *presence*. A large part of intrinsic
   resistance is one amino acid changed in a gene every organism has, so
   Pfam counts and ESM-2 clusters cannot see it by construction. This was
   the one feature class step 12 said was worth trying.
   - `29_point_mutations.py` takes the best-scoring protein per genome in
     a target Pfam family, aligns all 2,488 of them plus the E. coli K-12
     reference to that family's HMM with `hmmalign`, and reads the residue
     in the column holding the reference position. HMM match states give a
     coordinate system that is comparable across every genus.
   - **Positions must be verified, not assumed.** Literature numbering is
     sometimes on the mature chain and sometimes from Met1, so the script
     picks one offset per protein by checking which reproduces the
     expected wild-type residue, and skips any position it cannot confirm.
     That caught real errors in the positions I had written down: all
     three folA positions and two of three rplV positions were simply
     wrong and were dropped. Confirmed: rpsL K43/K88, rpsJ V57, rplD
     K63/G66, rplV A88. (rpsL K43/K88 sit next to other lysines, so the
     +/-1 mature-chain ambiguity cannot be resolved by residue identity
     alone - worth a check against a known resistant isolate.)
   - **The classic substitution is there, and it is lineage.** For
     streptomycin, 16% of resistant strains carry R at rpsL 88 against 3%
     of susceptible - that is the textbook K88R. But shuffling labels
     among the strains of each genus reproduces the excess exactly
     (22.6% real vs 22.6% shuffled, p = 1.00). Within a genus, resistant
     and susceptible strains do not differ at that residue. The same holds
     for every other confirmed position; rpsJ V57 even runs backwards
     (27% variant in resistant vs 40% in susceptible).
   - **As features they do not help** (`30_mutation_eval.py` writes
     data/pfammut_matrix.npz, the Pfam matrix with 22 one-hot mutation
     columns; same network, same GTDB splits):

     | | t > 0.05 | t > 0.15 | t > 0.25 | t > 0.40 |
     |---|---|---|---|---|
     | Pfam | 0.397 | 0.360 | 0.346 | 0.299 |
     | Pfam + mutations | 0.402 | 0.359 | 0.317 | 0.293 |

     Nothing outside noise, on the three drugs the positions act on as
     well as overall.
   - **Why this matters more than another null result.** It closes the
     last "we just aren't looking at the right thing" explanation. The
     models are not missing resistance because they cannot see point
     mutations; the mutations are here, they are visible, and they carry
     no information about resistance beyond the genus the strain belongs
     to. That is the same answer as steps 9, 11, 12 and 14 from a fifth
     direction.
   - Caveats: six positions in five proteins is a small set, chosen for
     drugs we score - fluoroquinolone QRDR and rifampicin rpoB, where
     point mutations dominate, are not among our 8 drugs; rRNA targets
     (16S/23S, which matter for aminoglycosides and macrolides) are not
     reachable from Prodigal protein calls at all and would need rRNA
     prediction from the genome DNA; and 22 one-hot columns beside 28,027
     Pfam columns is a weak way to give a network a feature, so the null
     is about the information, not the architecture.

16. **The extended dataset (2026-12-02): the density prediction, tested
    and confirmed.** Step 13 found genomes for 86 of the 3,626 strains
    BacDive links none to. This folds them in and asks whether more data
    helps, which is the one lever step 12 said was real.
    - `31_extend_dataset.py` builds an `*_ext` copy of every table the
      models need, so nothing committed is overwritten: manifest, both
      label tables, the taxonomy table for 21, the Pfam matrix (via 07),
      the GTDB distances (via 20) and the splits (via 21).
    - **2 of the 85 downloaded genomes were already in the dataset under
      a different BacDive strain** (GCA_007988745 under 13050 as well as
      174334; GCA_011684035 under 13581 as well as 24476). One accession
      cannot carry two strains here: the Pfam matrix is keyed by genome,
      so the two strains would be identical feature rows, and 21's merge
      on accession duplicates both - which is how it surfaced, as
      `Index contains duplicate entries` from 16's pivot. 31 now drops
      any new genome already used, and any two new strains sharing one.
      83 kept.
    - Scale of the change: 2,410 -> 2,493 strains on the splits (+3.4%),
      5,269 -> 5,413 scored test predictions (+2.7%), 144 more labels on
      the 8 drugs.
    - Result (`32_compare_extended.py`, same network, each dataset on its
      own GTDB splits, so the test genomes are not identical):

      | split | current | extended | diff |
      |---|---|---|---|
      | t > 0.05 | 0.397 | 0.389 | -0.008 |
      | t > 0.15 | 0.360 | 0.374 | +0.014 |
      | t > 0.25 | 0.346 | 0.356 | +0.010 |
      | t > 0.40 | 0.299 | 0.289 | -0.010 |

      Mean +0.001 with the sign flipping between splits: fold noise, no
      gain. Per drug the same, +0.020 (chloramphenicol) to -0.013
      (0129, erythromycin).
    - **Why, measured rather than asserted.** Step 12's binding quantity
      is per-drug species coverage: the share of labelled strains that
      have a same-species neighbour *labelled for the same drug*. It went
      from **5.3% to 5.7%**. 48 of the 83 new strains landed in a species
      we already had; the other 35 founded new singletons. So the lever
      moved 0.4 points and MCC moved 0.001. That is the ceiling analysis
      making a quantitative prediction and the prediction holding, which
      is stronger evidence for the diagnosis than another null model
      would have been.
    - What it would take: coverage is 1.2% (streptomycin) to 17.6%
      (0129). Getting the low drugs to where 0129 already is needs
      thousands of non-type strains, not eighty-three - and step 13
      established that for these particular strains they do not exist.
      The remaining routes are other label sources (clinical AMR
      collections with many strains per species) or other phenotypes
      (the metabolite arm, parked).

17. **rRNA mutations (2026-12-02): the last structural blind spot, closed.**
    Prodigal calls only protein-coding genes, so 16S and 23S rRNA never
    entered the feature matrix - yet the rRNA *is* the binding site for
    five of the eight scored drugs. This is not "we tested it and found
    nothing"; until now we could not see it at all. src/33 extracts the
    genes, src/34 tests them.
    - Method (the RNA counterpart of step 15). Profile HMMs built with
      pyhmmer from the Rfam bacterial seed alignments (RF00177 SSU,
      M=1533; RF02541 LSU, M=2925), then `nhmmer` against each genome's
      contigs. Model positions are the coordinate system shared by all
      2,573 genomes; the literature positions, which are stated in E. coli
      numbering, are pinned to it through MG1655.
    - **The control that made it trustworthy.** nhmmer's hit does not begin
      at the gene's first base, and a wrong offset would silently shift
      every position in every genome. Standard notation encodes the
      wild-type (A1408G means 1408 is A), so the offset was chosen as the
      one confirming the most wild-type bases, required to be unique:
      16S offset 3 confirmed 10/11 against a runner-up of 6; 23S offset 1
      confirmed 8/8 against a runner-up of 4. **18 of 19 positions kept.**
      16S 523 was dropped - my literature base was wrong (expected T, found
      A), as 5 of 11 were in step 15.
    - Four universally conserved bases (G530, A1492, A1493, A2451) rode
      along as anchors. **100% conserved: 2,188/2,188 and 1,895/1,895
      genomes, zero failures.** The extraction and the coordinate bridge
      hold across 300+ genera, not just in E. coli.
    - Coverage, which caps everything: full-length 16S in 2,190 (85.1%),
      23S in 1,898 (73.8%), both in 1,803 (70.1%). Median 1 copy, range
      1-15, mean 2.92. rRNA operons are repeats and assemblers collapse or
      break them, so ~30% of genomes lose at least one gene and per-copy
      heterogeneity is mostly invisible (copies disagreed in only 9
      genomes, which is a floor, not the truth).
    - **The textbook alleles are really there**: A2058G (erythromycin) in
      24 genomes, A1408G (kanamycin/gentamicin) in 10, C912T
      (streptomycin) in 33. And the raw enrichments are large - at 16S
      1409, 47.9% of kanamycin-resistant strains carry a non-E.coli base
      against 16.3% of susceptible; at 2058, 10.4% against 2.6%.
    - **And all of it is genus.** The allele is constant within a genus in
      258-263 of 264 multi-strain genera, so permuting labels inside a
      genus cannot change the 2x2 table at all: null == observed and
      p == 1.00 *by arithmetic*. That is not a weak test - read beside the
      new `mixed_genera` column (0 or 1 everywhere) it is the strongest
      available statement that these alleles are genus-level constants and
      carry nothing a genus label does not already carry. src/34's
      docstring now says to read that column before the p-value.
    - 16S 1409 and 1491 vary together in ~19% of genomes. They are a
      base pair (C1409-G1491); a compensatory pair swap is RNA structure,
      not resistance. It is also a good sign the extraction is faithful.
    - As features (5 columns reaching MIN_SEEN: 912T, 1409A, 1491T, 2058G,
      2611T), on the same network and splits:

      | split | Pfam | Pfam + rRNA | diff |
      |---|---|---|---|
      | t > 0.05 | 0.397 | 0.399 | +0.002 |
      | t > 0.15 | 0.360 | 0.354 | -0.007 |
      | t > 0.25 | 0.346 | 0.330 | -0.016 |
      | t > 0.40 | 0.299 | 0.323 | +0.024 |

      Mean +0.001, sign flipping. **The internal control is the giveaway:**
      ampicillin (+0.024) and tetracycline (+0.021) gained the most, and
      neither drug has an rRNA target, while chloramphenicol, which does,
      lost 0.041. Movement is noise, not mechanism.
    - Note back on step 15: the protein mutations were NOT this degenerate
      (4-18 of 300 genera varied), so that shuffle had real if weak power.
      rRNA is the extreme case. Both land on the same statement - these
      are genus-level properties - but by different routes.
    - Why the null was expected, and still worth having: rRNA resistance
      alleles are costly and fix under sustained clinical drug pressure,
      which type strains in a culture collection never experienced. The
      value is that "you never looked at rRNA" is no longer an open
      question. Five of the eight drugs have now had their actual binding
      site read directly, and the answer is the same as steps 9, 11, 12,
      14, 15 and 16 from a sixth direction.

## Environment

- miniforge + mamba, env `g2p`, Python 3.11; recreate with
  `mamba env create -f environment.yml` (works on macOS and Windows; the
  Windows env resolves to pandas 3.x and reproduces the macOS outputs)
- Local GPU: RTX 3090, 24 GB — enough for ESM-2 650M inference (fp16) and
  probably 3B inference. Cache embeddings to disk; they are deterministic.
- Compute is not the bottleneck. Data availability is.
- scikit-learn 1.9 added for the baselines (Mac: `mamba env update -f
  environment.yml`). On Windows, run scipy/sklearn code in an activated env
  (or `conda run -n g2p`); calling `envs\g2p\python.exe` directly crashes
  with `0xc06d007f` because the wrong DLLs load.
