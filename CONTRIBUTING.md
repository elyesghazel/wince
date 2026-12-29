# Contributing

## Set up

```sh
git clone https://github.com/elyesghazel/wince && cd wince
uv sync --extra mcp
uv run pytest
uv run ruff check && uv run ruff format --check
```

No GPU is needed for anything but training. The research scripts in `training/` keep their own style and are not
linted.

## Teach wince a new fault

The main way to contribute. Open a "new fault" issue first if you are unsure it can be made on purpose.

1. Add the name to `FAULTS` in `training/faults.py`. The package keeps working: it takes its fault list from the model it
   ships.
2. In `training/faults.py`, write one function that breaks good audio this way (see `harsh_eq`).
3. Write its harmless twin (see `harmless_eq`): the same processing, without it being a fault. Without the twin the
   model learns "was edited" and not the fault.
4. Wire both into `make()` and set the labels only where the fault can be heard. Use `IGNORE` for borderline frames.
5. Give it a weight in `WEIGHT` in `training/train.py`. If the fault lasts only a moment, such as a click, give it a high
   weight, add it to `MOMENTS` in `src/wince/ear.py` (all other faults are averaged over a second), and allow it some
   slack in `hit()` in `training/evaluate.py`.
6. Add a test in `tests/test_faults.py` on a signal you can compute by hand: the function breaks it, the twin does
   not.

**No GPU? Open the pull request now.** Someone else can train it. With a GPU:

7. Train from zero (`--start` needs an unchanged fault list), then run `evaluate.py`. It has to print PASS: 8 of 10 broken
   clips caught per fault, at most 1 in 20 good clips flagged.
8. Add a sentence for it to `MESSAGES` in `src/wince/ear.py` and run `export.py`. List the fault in `README.md`,
   `skills/wince/SKILL.md` and the `listen` docstring in `src/wince/mcp.py`.
9. Put the output of `evaluate.py` into the pull request and attach the `ear.pt`, or link to it.

## Train it yourself

Data goes into `$WINCE_DATA/dl` (default `~/work/wince/dl`):

| file | from |
|---|---|
| `fma_metadata.zip` | https://os.unil.cloud.switch.ch/fma/fma_metadata.zip ([FMA](https://github.com/mdeff/fma)) |
| `train_clean_100.tar.gz`, `dev_clean.tar.gz`, `test_clean.tar.gz` | https://www.openslr.org/141/ (LibriTTS-R, clean voices) |
| `dev-other.tar.gz`, `test-other.tar.gz` | https://www.openslr.org/60/ (LibriTTS, rougher recordings) |
| `thorsten-de_v02.tgz` | https://www.openslr.org/95/ (Thorsten-Voice, German) |

`prep.py` fetches the songs itself: only the freely licensed ones, 7 GB out of 93. All in all that is about 23 GB of
downloads and 26 GB of prepared audio. `prep.py` also needs `ffmpeg` on the PATH.

Licence rule: train only on audio whose licence lets you redistribute the weights: CC BY, CC0 or public domain.
No NC, no ND. `prep.py` filters FMA this way and uses share-alike songs for testing only.

```sh
training/run.sh prep.py speech music
training/run.sh train.py --name mine
training/run.sh evaluate.py mine        # also writes limits.json next to the weights
training/run.sh export.py ~/work/wince/runs/mine/ear.pt ~/work/wince/runs/mine/limits.json
```

One RTX 3060 uses about 6 GB of its memory and runs 3 training steps per second, so the default 20,000 steps take two hours.
The shipped model had three such runs: 16,000 steps from zero, then 12,000 and 13,000 more on more varied audio.
The loader starts 13 worker processes.

### Continue from the shipped model

Download `ear.pt` from the release page into the repository folder, then:

```sh
training/run.sh train.py --start ear.pt --name mine
```

To use your own audio, put it into the files `prep.py` produces (`speech()` and `music()` show the fields):
`speech.i16` and `music.i16` are 24 kHz mono int16 samples back to back, `speech.json` and `music.json` list each
clip with `at`, `n` and `split` (train, val, test), plus `speaker` for speech and `beats` and `steady` for music.
The licence rule applies to it too if you share the weights.

### Make a release

For maintainers. Add `--weights` to the `export.py` call above and it also writes `dist/ear.pt`, which is not kept in the
repository. Set the version in `src/wince/__init__.py`, then:

```sh
gh release create v0.1.0 dist/ear.pt --generate-notes
```

The tag starts the `release` workflow, which tests, builds and publishes to PyPI.

## Report a wrong answer

Use the "wrong answer" issue form: a link to the clip, what wince said, what you hear and at what time. A missed
fault and a false alarm are both useful. Only send audio you own or may share, and cut it to the part that matters.
