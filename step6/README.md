# Step 6: training bge-m3 on a free GPU

How to run step 6's fine-tuning (plan and rules: `docs/STEP6.md`) on a free Kaggle or
Colab GPU. Nothing is trained on the laptop and nothing here costs money.

- `step6/train_step6.ipynb`: the notebook. It clones this repo at a pinned commit,
  installs the pinned packages, reads an optional `HF_TOKEN` secret and runs the script.
- `scripts/train_step6.py`: all the logic (mining, training, validation, saving).
- `step6/data/`: the training data (`docs/STEP6-DATA.md`), read through
  `compliance_mapper/training_pairs.py`.

The script reads `step6/data` only. It never reads DEV or TEST cases (`splits/`).

## Before the first run (once)

1. **The commit.** The lead pushes a commit that contains `step6/data/`,
   `scripts/train_step6.py` and `compliance_mapper/training_pairs.py` to
   `https://github.com/rautelaKamal/compliance-mapper` and writes its full 40-character
   hash into `REPO_COMMIT` in the notebook's first code cell. The notebook refuses to run
   while `REPO_COMMIT` is still the placeholder.
2. **Data check on the laptop** (no torch, a few seconds; checks the data hashes against
   `step6/data/manifest.json`, the validation and exclusion rules, and builds every topic
   corpus): `uv run --no-sync python -m scripts.train_step6 --stage check`
3. **Kaggle:** an account with a verified phone number (Settings > Phone verification).
   Without it the GPU and Internet switches stay greyed out (see "Free limits").
4. **The private Hub repo and a write token** (required for the declared run: the
   private Hub repo is the durable copy, `docs/STEP6.md` "Storage"). The repo is the
   owner's existing private `kamalsky1/compliance-mapper-bge-m3-ft` (the notebook's
   `HUB_REPO`); the script never creates a repo. The write token is fine-grained and
   scoped to that repo only, stored as a notebook secret named `HF_TOKEN`. The script
   refuses to upload unless the repo is private. Without a token, the weights only go to
   the notebook's output zips.

## Run on Kaggle (recommended)

1. kaggle.com > Code > New Notebook > File > Import Notebook > upload
   `step6/train_step6.ipynb` (or paste its GitHub URL).
2. Right panel > Settings: **Accelerator: GPU T4 x2** (the script uses one of the two
   T4s), **Internet: on**.
3. Add-ons > Secrets > add `HF_TOKEN` (the WRITE token), and tick it for this notebook.
   Keep the notebook private (Kaggle's default). The run checks that the Hub repo exists
   and is private before any GPU work (write access shows only at the first upload: a
   failed upload is logged, the seed's zip kept, and training goes on).
4. First cell: set `REPO_COMMIT` (if the lead has not), keep `STAGE = "smoke"`, and
   **Run All**. The smoke run takes a few minutes; it ends with "done" and lists
   `step6-out/smoke/`. Look at its log line "peak GPU memory": if the run stopped with
   `CUDA out of memory`, set `MINI_BATCH_SIZE = 4` (same loss, less memory; see "GPU
   memory") and repeat.
5. Set `STAGE = "all"`, then **Save Version > Save & Run All (Commit)**. This runs in the
   background: the browser can be closed, and the 20-minute editor idle timeout does not
   apply. A commit must finish within 12 hours; this job needs a few (see "Time").
6. When the version has finished: open it > **Output** tab and download the small JSON
   files (`grid.json`, `hard_negatives.json`, the three `step6-seed-N-manifest.json`) for
   the run log. The weights are fetched from the private Hub repo on the laptop, one seed
   at a time, with their hashes checked: `uv run --no-sync python -m
   scripts.fetch_step6_model --seed 1` (read token `HF_TOKEN` in the repo's `.env`). Once all three seeds
   are verified that way, delete the notebook version's output (it holds the weight
   zips too), so the Hub repo stays the only durable copy (`docs/STEP6.md`, "Storage").
   If the Hub push failed for a seed (the log says so), download that seed's zip from
   the Output tab instead and tell the lead before deleting anything.

## Pushing a finished run (no training)

If a training version finished but its log says a seed was "not pushed" (Kaggle Version 1,
2026-12-06: the `HF_TOKEN` secret was not read), the weights are only in that version's
Output. `step6/push_step6.ipynb` uploads them without retraining:

1. Kaggle > Create > New Notebook > File > Import Notebook > `step6/push_step6.ipynb`.
   Keep it private. `REPO_COMMIT` and `HUB_REPO` are already set.
2. Right panel: **Add Input** > Your Work (Notebooks) > the training notebook >
   **Version 1** (its Output is mounted under `/kaggle/input/`). Settings: Accelerator
   **None** (no GPU needed), **Internet: on**.
3. Add-ons > Secrets > attach `HF_TOKEN` (the write token) to THIS notebook.
4. **Run All** in the editor (no Save Version needed). The second cell lists the zips it
   found; the third prints `HF_TOKEN: read` or the reason it could not be read and stops.
5. The last cell prints one line per seed: `uploaded; every file matches the manifest and
   the Hub's record`, or `already on the Hub ...; skipped`, or `NOT uploaded: ...` with the
   reason (nothing is uploaded for that seed). Each seed's zip is checked against its
   manifest (every file's SHA-256, the seed, not a smoke run, the committed training data)
   BEFORE the upload, and the Hub's own record of every file (LFS SHA-256 or git blob id)
   is checked AFTER it.
6. Tell the lead. On the laptop, `scripts.fetch_step6_model` downloads each seed with the
   read token and checks the hashes once more; then the training version's Output can be
   deleted.

### What happened on 2026-12-06 (owner's notes)

- **Kaggle secrets did not work**, in the training run or the push notebook:
  `UserSecretsClient().get_secret("HF_TOKEN")` raised `BackendError` "No user secrets
  exist for kernel id ... and label HF_TOKEN", although the secret's label was exactly
  `HF_TOKEN` and it was ticked for the notebook. Workaround used for the push: the owner
  edited the push notebook's secret cell in the interactive session to read the token
  with `getpass.getpass()` instead (typed in, never printed or saved in the notebook).
  A committed (Save Version) run cannot prompt, so a training run on Kaggle needs a
  working secret or `--no-hub` plus a separate push.
- **A fine-grained, repo-scoped write token was refused for the upload**: the Hub
  answered 403 on `.../xet-write-token` (the upload goes through the Hub's Xet storage,
  which that token was not allowed to use). A temporary classic write token worked; the
  owner deleted it after the upload. The read token in `.env` (fine-grained, scoped to the
  repo) is enough for `scripts.fetch_step6_model`.

## Run on Colab (fallback)

1. colab.research.google.com > File > Upload notebook > `step6/train_step6.ipynb`.
2. Runtime > Change runtime type > a **GPU** (the free one). The script refuses a GPU its
   torch build cannot run on and records the GPU's name.
3. Optional: the key icon (Secrets) > add `HF_TOKEN` and switch on notebook access.
4. First cell: `REPO_COMMIT`, `STAGE = "smoke"`, Runtime > Run all. Then `STAGE = "all"`,
   Run all again.
5. **Keep the tab open and active** until the last cell prints the output list: free
   Colab ends idle sessions and can end any session early, and the VM's disk (with the
   models) is gone when it ends. Download at once (Files panel > `/content/step6-out` >
   Download, or `from google.colab import files; files.download("<path>")`), or rely on
   the Hub push. To keep outputs across a disconnect, mount Google Drive and point
   `OUTPUT_DIR` at a Drive folder (3 zips of about 1.1 GB each).

## Stages

`--stage` of `scripts/train_step6.py` (the notebook's `STAGE`):

| stage | what it does |
|---|---|
| `check` | data checks only, no torch (laptop) |
| `smoke` | the whole pipeline on the 64 train pairs with the longest positive topic texts (worst-case memory), 16 validation sections, one grid point; no Hub push; outputs under `step6-out/smoke/` |
| `mine` | base model (fp16): validation recall@10 of the base model, then one hard negative per train pair -> `hard_negatives.json` |
| `grid` | the 6 grid runs (seed 1) -> `grid.json`; the pick is exported as seed 1 |
| `seeds` | seeds 2 and 3 with the pick's settings, each exported |
| `all` | `mine`, `grid`, `seeds` in one process |

Every GPU stage first checks: the data hashes, the pinned package versions, exactly one
visible GPU, and a GPU the installed torch build supports.

## What is trained (as implemented)

| setting | value |
|---|---|
| base model | `BAAI/bge-m3` at revision `5617a9f61b028005a4858fdac845db406aefb181`, only the files sentence-transformers reads (the list in `compliance_mapper/eval_gate.py`) |
| loss | `MaskedCachedMNRL` = `CachedMultipleNegativesRankingLoss` (scale 20, sentence-transformers' default; cosine similarity; in-batch negatives plus one hard negative per pair) with false negatives masked (below) |
| batch / mini-batch | 32 / 8 (the cached loss computes the batch in pieces; the loss does not depend on the piece size) |
| batch sampler | sentence-transformers' `BatchSamplers.NO_DUPLICATES` (no text twice in a batch), full batches of 32 |
| dataset columns | `anchor`, `positive`, `negative`, and `label` = the row's number (only the masked loss reads it) |
| max sequence length | 512 |
| optimizer | AdamW (`adamw_torch_fused`: one fused CUDA kernel, same update as `torch.optim.AdamW`), betas 0.9 / 0.999, epsilon 1e-8, weight decay 0, gradient clipping at norm 1.0 |
| schedule | linear, warmup 10% of all steps (`warmup_steps=0.1`: in transformers 5 a float below 1 is a ratio; `warmup_ratio` no longer exists) |
| precision | fp16 mixed precision (fp32 master weights); T4s have no bf16 |
| prompts / instructions | none (as at evaluation) |
| grid | epochs {1, 2, 3} x learning rate {1e-5, 2e-5}, seed 1; selection: highest validation recall@10, tie -> fewer epochs, then lower learning rate |
| seeds | 1 = the grid's pick (adoption candidate); 2 and 3 = the same settings, spread only, never picked |
| seeding | `transformers.set_seed` (Python, numpy, torch, CUDA) and the trainer's `seed` and `data_seed` (the batch sampler's shuffle uses `seed`) |
| retrain on train + val | no |
| saved | fp16 safetensors, sentence-transformers folder, no model card (it would copy training examples) |

**Hard negatives** (stage `mine`, base model in fp16, before any training): for each
train pair, every topic of `corpus_for(topics, <the pair's standard>,
validation_standards)` is ranked by cosine similarity to the anchor (ties by `cre_id`).
The negative is the highest-ranked topic in the top 50 that is neither a gold topic of
the section nor a direct parent or child of one; if every top-50 topic is one of those,
the highest-ranked non-gold topic ("fell back", counted). The positive and the negative
texts both come from that same corpus. `hard_negatives.json` holds ids only, no text.

**Validation metric (dense only).** The model being evaluated (fp16, the weights that are
saved) embeds each validation section's text and every topic text of
`corpus_for(topics, None, validation_standards)`; topics are ranked by cosine similarity
(ties by `cre_id`); recall@10 = the share of the section's `gold_cre_ids` in the top 10
(`compliance_mapper.metrics.recall_at_k`), averaged over validation sections. No
full-text search, no RRF. The base model is scored the same way, for reference.

**False negatives are masked in the loss** (lead, before training). Positive texts are
built per anchor standard, so one topic has different texts for anchors of different
standards, and `NO_DUPLICATES` (which compares texts) cannot see that another row's topic
is one of this row's gold topics: without a mask, that topic would be pushed away from
the anchor as a negative. So for each anchor, every in-batch candidate (the other rows'
positives and every row's hard negative) whose topic is a gold topic of the anchor's
section gets the score -inf: it adds nothing to the softmax and gets no gradient. The
anchor's own positive is never masked; its own hard negative would be only if it were
gold, which mining already prevents. Scale, similarity and mini-batch size are unchanged.
How: `false_negative_mask` (a pure function of the batch's row numbers and each row's
positive, hard-negative and gold topic ids) gives the mask, and `MaskedCachedMNRL`
overrides `calculate_loss`, the one method of sentence-transformers 6.3.0's cached loss
that builds the anchor-vs-candidate scores. Gradient caching calls it once per batch, and
that one call gives both the loss and the embedding gradients that the second pass
replays, so the mask reaches both. The override is the parent's code for its default
settings plus the mask; a local test checks it equals the parent exactly when nothing is
masked. Per epoch, each run records the masked candidates, the anchors with at least one
masked candidate, the batches run, and the rows trained and not trained
(`this_run.masking` / `grid[].masking` in the manifest). Rows can go untrained because
`NO_DUPLICATES` may need a batch or two more than the `ceil(rows / 32)` it announces,
and the trainer runs only the announced number per epoch.

## Time and GPU memory (estimates, not measurements)

These are rough calculations; the manifest records the measured time
(`train_seconds`) and peak memory (`peak_gpu_memory_gib`) of every run.

- **Time: about 1.5 to 3 hours on one T4**, all stages. Training is at most 18 epochs
  (grid 1+1+2+2+3+3, seeds up to 3+3), one row per train pair (the count is in
  `docs/STEP6-DATA.md`; roughly a thousand), with topic texts of up to 2,000 characters
  (about 500 tokens), so about 1M tokens per epoch. With the cached loss
  each token costs about 8 x 0.3 GFLOP (a no-gradient pass, a gradient pass and the
  backward pass through about 0.3B non-embedding parameters): about 2.4 PFLOP per epoch,
  2 to 4 minutes at 10 to 20 effective TFLOPS. Loading the model, validation, saving
  (about 1.1 GB per model), zipping and pushing add a few minutes per run. The smoke
  run takes a few minutes.
- **GPU memory: about 13 to 14 GiB peak expected at mini-batch 8, on a T4 with about
  15 GiB.** fp32 weights + gradients + AdamW state for 568M parameters is 16 bytes each,
  about 8.5 GiB; a mini-batch of 8 texts of 512 tokens through 24 layers keeps about
  4 GiB of activations for the backward pass; plus the CUDA context. This is tight. The
  smoke run trains on the longest topic texts to measure the worst case. If it runs out
  of memory, use `MINI_BATCH_SIZE = 4`: the cached loss gives the same loss (GradCache is
  exact), only slower; the value is recorded in the manifest (`recipe.mini_batch_size`).
- **Disk:** output folder about 3.3 GB (3 zips); scratch (`/tmp/step6-work`) up to about
  3.5 GB (at most two grid models at a time, then the three seed folders); the Hugging
  Face cache about 2.3 GB for the base model.

## Outputs

In the output folder (`/kaggle/working/step6-out` or `/content/step6-out`):

| file | what |
|---|---|
| `hard_negatives.json` | per train pair: standard, section id, positive, negative, its rank, fell back; the fallback count; the base model's validation recall@10; data hashes and counts |
| `grid.json` | every grid run (written after each run) and the pick |
| `step6-seed-N.zip` | `seed-N/model/` (the sentence-transformers folder, fp16 safetensors) and `seed-N/manifest.json` |
| `step6-seed-N-manifest.json` | a copy of that manifest, to read without unzipping |
| `smoke/...` | the same files for the smoke run (`"smoke": true`) |

With `HF_TOKEN`, each `seed-N/` folder is also uploaded to the private Hub repo as
`seed-N/` (`--hub-repo` or `HUB_REPO`; default the owner's existing repo).

**Manifest fields** (`seed-N/manifest.json`): `created_by`, `created_at_utc`, `smoke`,
`seed`, `role` (seed 1 = adoption candidate, 2 and 3 = spread only), `base_model` (id and
revision), `saved_dtype` (`float16`), `this_run` (epochs, learning rate, seed, validation
recall@10, mean training loss, the logged losses, steps, training seconds, peak GPU
memory, the masking counts per epoch), `model_files_sha256` (every file of `seed-N/model/`; the
weights are `model.safetensors`), `recipe` (every setting above, including the
validation metric's exact definition), `data` (SHA-256 of `pairs.jsonl` and
`topics.jsonl`, checked against `step6/data/manifest.json` before anything runs; pair,
section and topic counts; validation standards), `hard_negatives` (pairs, fallback
count, top n), `base_model_val_recall_at_10`, `grid` (every grid run's record),
`selected_config`, `environment` (Python, torch, transformers, sentence-transformers,
datasets, accelerate, huggingface-hub, tokenizers, safetensors and numpy versions, GPU
name, memory and compute capability, CUDA version, platform), `repo` (the commit the
script ran from, and whether the checkout had local changes), `hub_repo`.

**On the laptop** (`docs/STEP6.md`: one model at a time under `data/models/`): unzip, check
every file against `model_files_sha256`, and load `seed-N/model` with
sentence-transformers. The saved `config.json` says `"dtype": "float16"` (transformers'
`save_pretrained` writes the model's dtype there), and transformers 5 loads a model in
the dtype its config names unless told otherwise (`dtype="auto"` is the default). On
Apple MPS fp16 is what is wanted; on CPU pass `model_kwargs={"dtype": torch.float32}`
explicitly, or the model would run in fp16 on the CPU.

## Pinned versions, and why

| package | version | why |
|---|---|---|
| sentence-transformers | 6.3.0 | the version in `uv.lock`, so the laptop loads exactly what was saved |
| transformers | 5.24.1 | the version in `uv.lock` (and `pyproject.toml`) |
| datasets | 5.0.1 | needed by the trainer (`sentence-transformers[train]`: datasets >= 2.16). 5.0.1 is what Colab's GPU runtime already has (`googlecolab/backend-info`, `pip-freeze.gpu.txt`, checked 2026-12-05), and its requirements fit the pins (huggingface-hub >= 0.25 and < 2.0; transformers needs >= 1.31). The newest, 5.2.0, needs pyarrow >= 24, which would replace the runtime's pyarrow 23.0.1 for nothing we use |
| accelerate | 1.16.0 | needed by the trainer (sentence-transformers[train]: >= 1.3.0; transformers: >= 1.1.0). The newest release, published before transformers 5.24.1, and the version Colab's GPU runtime already has; needs torch >= 2.6 |
| torch | the platform's | not reinstalled (a CUDA build is several GB); its version is recorded. transformers 5.24.1 needs torch >= 2.6; Colab's GPU runtime has 2.14.1+cu130 |

No `pip install -e .`: the repo's `pyproject.toml` asks for Python >= 3.12 and < 3.13,
and both platforms run Python 3.13, so pip would refuse. `python -m scripts.train_step6`
run from the repo root imports the repo's code directly; everything it imports from
`compliance_mapper` uses the standard library and numpy only.

## Free limits (checked 2026-12-05)

**Kaggle** (official pages):

- GPU: "NVIDIA T4x2 ... has two GPUs with 16 GB of memory each". The P100 "will be
  retired from Kaggle on September 15, 2026" and P100 notebooks are switched to T4x2
  ([announcement](https://www.kaggle.com/product-announcements/735239)). The notebooks
  docs page still lists the P100 ([docs](https://www.kaggle.com/docs/notebooks)); this
  torch build (CUDA 13) could not run on it anyway.
- Weekly quota: "The quota resets weekly and is 30 hours or sometimes higher depending on
  demand and resources" ([efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)).
- Session: "12 hours execution time for CPU and GPU notebook sessions"; "In order to save
  successfully, the entire Notebook must execute within 12 hours"; T4 x2 machines have
  "4 CPU cores" and "29 Gigabytes of RAM"; "20 Gigabytes of auto-saved disk space
  (/kaggle/working)" plus scratch disk that is not saved ([docs](https://www.kaggle.com/docs/notebooks)).
- Idle timeout: the two official pages differ: "20 minutes of idle time for your
  interactive session" ([docs](https://www.kaggle.com/docs/notebooks)) and "Interactive
  sessions remain active until they reach the 60 minute idle timeout limit"
  ([efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)). A committed
  run ("Save & Run All") is not interactive.
- Verification: phone verification "is already in place for other parts of our
  platform, including notebooks" ([announcement](https://www.kaggle.com/discussions/product-announcements/558078));
  that it is what unlocks the GPU and Internet switches is from user reports in Kaggle's
  forums, not from an official page. None of these pages mentions a card or payment.
- Software: Kaggle's image is built on Colab's runtime image of 2026-10-27, with Python
  3.13 ([Kaggle/docker-python](https://github.com/Kaggle/docker-python), `Dockerfile.tmpl`).

**Google Colab, free tier** ([FAQ](https://research.google.com/colaboratory/faq.html)):

- Limits are not published: "Colab does not publish these limits, in part because they
  can vary over time"; resources "are not guaranteed and not unlimited".
- Session: "notebooks can run for at most 12 hours, depending on availability and your
  usage patterns"; idle runtimes time out, and idle timeouts "vary over time".
- GPU: "The types of GPUs and TPUs that are available in Colab vary over time"; the FAQ
  does not name the free GPU. (It is commonly reported to be a T4 with 16 GB; not stated
  by Google.)
- Verification: the FAQ mentions no card and no phone verification (a Google account is
  needed).
- Software: Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1, accelerate 1.16.0,
  datasets 5.0.1 ([googlecolab/backend-info](https://github.com/googlecolab/backend-info):
  `os-info.txt`, `pip-freeze.gpu.txt`; the repo notes it may lag production by a day or two).

**Recommendation: Kaggle.** Its weekly quota and 12-hour limit are published and far above
this job's estimate; "Save & Run All" runs in the background, so idle timeouts and a
closed laptop do not matter; and the outputs are saved with the notebook version (20 GB
limit, this job writes about 3.3 GB). Its T4 is the same GPU as Colab's usual free one.
Colab's free limits are unpublished and can end a session early, which loses the VM's
disk; use it only if Kaggle is unavailable, keep the tab active, and use the Hub push.

## If something goes wrong

- `REPO_COMMIT is still a placeholder`: fill in the 40-character commit.
- `SHA-256 ... but the data manifest says ...`: `step6/data` at that commit does not match
  its own manifest; rebuild the data (`scripts/build_training_pairs.py`), do not train.
- `pinned versions ... but found ...`: the pip cell did not run or failed; run it again.
- `N GPUs visible`: the run cell sets `CUDA_VISIBLE_DEVICES=0`; run the script through it.
- `this torch build cannot run on ...`: choose a T4.
- `CUDA out of memory`: `MINI_BATCH_SIZE = 4` (above).
- `refusing to upload: Hub repo ... is not private`: make that repo private on the Hub.
- `RepositoryNotFoundError` or 401/403 at the start: the token cannot read the repo, or
  the repo name is wrong (the script never creates it).
