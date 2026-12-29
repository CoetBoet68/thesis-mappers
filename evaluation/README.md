# API mapping

## Test the models with fresh predictions

With Git and Python 3.12 installed, start in an empty directory on macOS or Linux. Run each line in the same terminal.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-mappers.git
cd thesis-mappers
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-inference.txt
python -B evaluation/inference.py --out fresh
```

The [inference dependencies](requirements-inference.txt) include the packages used to repeat the calculations. The runner downloads the [model files](https://github.com/CoetBoet68/thesis-mappers/releases/tag/thesis-v2) and verifies the [SHA-256 digests](checkpoints.json) before loading them. Use `--download-only` instead of `--out fresh` to prepare the cache. Add `--offline` to a later run to require cached weights. The default cache is `~/.cache/it-assistant/thesis-v2/`. Use a new output directory each time.

This runs the [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) project checkpoint with and without the trained low-rank update. See the [Apache 2.0 licence](LICENSE-Apache-2.0.txt). Allow about 1 GB for model files. The absolute running time depends on CPU speed. It is normal for the unadapted control to take several minutes.

By default the mapper uses the study's recorded classifier labels as input. It generates every mapper prediction anew. For fresh classifier inputs too, run the BERT test in the adjacent repository first and use this command **in place of** the last command above.

```sh
python -B evaluation/inference.py --intent ../thesis-bert/fresh/intent.jsonl --out fresh
```

The test decodes the 900 requests with three classifier outputs, the expected intent and no intent, and repeats the deployed condition without the adapter. Identical prompts within a condition share one decode. See `fresh/mapper.jsonl`, `fresh/control.jsonl`, `fresh/differences.json` and `fresh/results/mapping.csv`. The deployed condition gave 815 correct endpoints, 544 complete matches and 993 correct fields.

Differences from the reference run are reported after generation. The stored predictions are never substituted for new model outputs. Hardware and library differences can change predictions. Report the new counts and retain the output directory.

## Repeat the calculations on the saved outputs

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v2`, start at the third command in the repository root.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-mappers.git
cd thesis-mappers
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-test.txt
python -B evaluation/reproduce.py
```

[The dependency list](requirements-test.txt) applies to these checks only. After installation the check runs locally on the saved observations. No other repository, provider account, model download or running service is required. The script verifies [the checksums](SHA256SUMS) before scoring. A successful run ends with `All checks passed.` This means the calculations agree with the recorded results. Individual methods may still miss a performance target.

## Check the results

Table 25 compares [initial predictions](initial/service.jsonl) with [864 labelled requests](initial/holdout.jsonl). The separate 48 stress cases do not enter that table. The script also checks the [power estimates](power/inputs/power.csv).

For Table 28, [the scorer](holdout/score.py) processes the [mapper output](holdout/predictions/mapper.jsonl), including control conditions. It checks the resulting files against the recorded counts. The offline binding code uses the parser in this revision and a copy of the [meeting plan](holdout/meeting_plan.py) from thesis-fe at `123ac845a2e267f441380bb71b93ed199ad82878`.

Filter [mapping.csv](holdout/results/mapping.csv) to `condition = deployed`. The 900 rows give 815 correct endpoints and 544 exact matches. Divide the sum of `fields` by the sum of `total_fields`. There were 993 correct fields out of 1,500 (66.20%). This missed the original target of above 75%. The target was revised to above 60% after the tests. The observed counts are unchanged.
