# Training recipes and limits

This page collects the concrete training recipes used for the demos, the measured
numbers behind them, and what has repeatedly failed. It complements the README,
which keeps only the short version.

Where the training text comes from — corpus size limits, dataset catalogues for
English and Chinese, and the scripts that turn them into `--corpus` input — is
covered in [CORPUS_GUIDE.md](CORPUS_GUIDE.md).

## Story-writing recipe that works

Full TinyStories validation split (22 MB), byte-level BPE, block 128, batch 8:

```bash
cargo run -p mini-llm-cli -- train 20000 --bpe --vocab 512 \
  --hidden 128 --layers 3 --heads 8 --kv-heads 4 --block 128 \
  --batch 8 --lr 0.003 --early-stop 3 \
  --corpus datasets/tinystories-valid.txt \
  --output checkpoints/demo-bpe-h128.bin
```

Sample with a repetition penalty, otherwise greedy decoding loops:

```bash
cargo run -p mini-llm-cli -- generate "Once upon a time" 200 0.7 \
  --repetition-penalty 1.1 --seed 2 --checkpoint checkpoints/demo-bpe-h128.bin
```

Measured on this machine:

| configuration | params | best validation | steps | wall time |
| --- | --- | --- | --- | --- |
| hidden 64 / 2 layers, BPE | 190k | 2.566 | 1,400 | 19 min |
| hidden 128 / 3 layers, BPE | 874k | **2.396** | 1,200 | 49 min |
| hidden 128 / 3 layers, lr 1e-3 | 874k | 2.707 | 1,400 | 19 min |
| 40k steps without early stop | 190k | 6.7 (overfit) | 40,000 | 48 min |

Example output from the 874k model:

```text
Once upon a time, a big truck in the cat named Sally. She had a big rock.
The dog saw Bob was bravely and sorry to his house. The bird said, "Thank you,
Tim! Can you help me pack your ball more giant?"
```

## What does not help

- **Lowering the learning rate to 1e-3** makes the same model worse (2.707 vs
  2.396) and still early-stops around the same step.
- **Training longer without early stopping** overfits: validation loss reached its
  minimum around step 5,000 and then climbed from 3.1 back to 6.7 by step 40,000.
- **More steps at the current schedule** do not move the plateau; longer warmup or
  a lower peak rate is untested and may not help either.
- **Scaling up** (`hidden 192 / 4 layers`) costs roughly 3–5× the compute of the
  874k model (multi-hour runs) with diminishing expected returns.

## Known limitations

- Grammar slips (`was bravely and sorry`), invented words (`guitart`), and greedy
  repetition remain.
- Validation loss is **not comparable across tokenizers**: char-level 1.30 versus
  BPE 2.37 says nothing without converting to bits per character.
- All numbers come from the 22 MB TinyStories validation split; other domains may
  behave differently.
- The CLI still uses `--batch`/`--lr` defaults tuned for small models; larger runs
  need deliberate values (see the table above).
