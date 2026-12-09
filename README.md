# laminar-benchmark

This repository holds the fold-level scores of the Laminar benchmark and the code that rebuilds, from those
scores, Table 1, the figure of Elo and mean rank, the per-task tests and the combined seven-task test of the
paper ([arXiv:2612.12003](https://arxiv.org/abs/2612.12003)). The model itself is in [laminar](https://github.com/gerstung-lab/laminar). It reproduces the paper's tables from the paper's records. Scoring a method of your own under the same
protocol is not part of this release and comes with the next one.

The benchmark has seven tasks: cell type, gene imputation, pathology region, region composition, breast niche,
WHO grade and methylation subclass. It covers four cohorts: HEST-1k (13 organs, 59 sections), lung fibrosis
(20 sections), breast cancer (4 sections) and a meningioma tissue microarray (11 slides). The benchmark has
fifteen methods. BANKSY has no gene imputation score, as in the paper, so it has scores on six tasks.

The repository does not contain pretraining code, ablation runs or comparator code, and it does not compute a
score from embeddings.

## Install

```
pip install git+https://github.com/gerstung-lab/laminar-benchmark
```

With uv, `uv add git+https://github.com/gerstung-lab/laminar-benchmark` adds it to a project and
`uv pip install git+https://github.com/gerstung-lab/laminar-benchmark` installs it into an environment.
`uvx --from git+https://github.com/gerstung-lab/laminar-benchmark laminar-benchmark rebuild --out out` runs the rebuild once
without installing anything.

The code needs numpy, pandas, scipy and matplotlib. The records of the public cohorts are installed with the
package.

## Records

`records/fold_scores.csv` (shipped inside the package as `laminar_benchmark/records/fold_scores.csv`) has one row
per method, task and held-out fold, with the columns `method`, `task`, `fold_seed`, `fold` and `score`. The score
is the mean over the three probe initializations. The cohorts
behind this file are public. A pair of methods is paired on the key (`fold_seed`, `fold`).

The meningioma tissue microarray is not public. Its fold scores for WHO grade and methylation subclass are
kept in a separate file, `fold_scores_meningioma_tma.csv`, with the same columns and no section, slide or donor
identifier. That file is not part of the package and may be absent from a given copy of the repository.

## Rebuild the tables and the figure

```
laminar-benchmark rebuild --out out
```

The command reads the records shipped with the package. To read another folder, for example one that also holds
the file of the meningioma tissue microarray, pass `--records FOLDER`.

The command writes `table1.csv` and `table1.md`, `per_task_tests.csv`, `combined_test.csv`,
`elo_rank_figure.png`, `comparison.csv` and `comparison_report.txt`. The comparison compares each rebuilt number
with the number printed in the paper at the printed precision. The report gives three counts: the numbers rebuilt
from the records and compared, the numbers carried over from the printed values, and the numbers not compared.
It lists each difference with both values. The column `status` of `comparison.csv` marks every number. The
command returns a non-zero exit code when a rebuilt number differs from the printed one. The option `--boot` sets
the number of bootstrap refits of the Elo fit (default 2,000) and `--flips` the number of sign flips of the
combined test (default 100,000).

## What can be reproduced

Everything that rests on the public cohorts can be rebuilt by anyone from `records/fold_scores.csv`: the
medians and standard deviations of cell type, gene imputation, pathology region, region composition and breast
niche, and the paired tests on those tasks.

WHO grade and methylation subclass rest on the meningioma tissue microarray, which is not public. When the
file `fold_scores_meningioma_tma.csv` is absent, the code takes the medians and standard deviations of
these two columns from the values printed in the paper (`src/laminar_benchmark/data/printed_values.csv`). The
Elo ratings, the mean ranks that include these columns, the tests on these two tasks and the combined
seven-task test need those fold scores, so without the file the tables show the printed values for them. The
`status` column of `comparison.csv` marks each number as rebuilt, carried over from the printed values, or not
compared.

## Development

In a clone of the repository:

```
uv sync --extra dev
uv run pytest
```

The tests include the comparison with the printed values on the records in the repository. To run the full
comparison, set `LAMINAR_BENCHMARK_RECORDS` to a folder that holds both record files.

## Citation

If you use these records or this code, please cite the preprint:

> Heidari, E., Tinati, M., Jin, D., Balazadeh-Meresht, V., Calafato, D., Stegle, O. and Gerstung, M. Laminar: Querying Biology at Any Scale with Tissue Embedding Fields. [arXiv:2612.12003](https://arxiv.org/abs/2612.12003) (2026).

## License

Copyright 2026 German Cancer Research Center (DKFZ). The code and the records are released under the Apache License 2.0
(see `LICENSE` and `NOTICE`).

Laminar is intended for research use and not for medical purposes. It is not a medical device, and its outputs are not a basis for diagnosis or treatment decisions.

Correspondence: Elyas Heidari, Oliver Stegle and Moritz Gerstung.
