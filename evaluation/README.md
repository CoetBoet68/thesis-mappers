# API mapping

## Repeat the calculations

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v1`, start at the third command in the repository root.

```sh
git clone -b thesis-v1 https://github.com/CoetBoet68/thesis-mappers.git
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
