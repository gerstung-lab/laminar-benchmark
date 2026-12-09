# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-09

First public release.

### Added

- `records/fold_scores.csv`: the fold-level scores of fifteen methods on the tasks of the public cohorts (cell type,
  gene imputation, pathology region, region composition, breast niche). The file is installed with the package.
- `laminar-benchmark rebuild`: rebuilds Table 1, the figure of Elo and mean rank, the per-task tests and the combined
  seven-task test, and writes a comparison with the values printed in the paper (three counts and one row per number).
- Without the file for the meningioma tissue microarray, which is not public, the tables use the printed values for
  WHO grade, methylation subclass, the Elo ratings and the combined test.

[1.0.0]: https://github.com/gerstung-lab/laminar-benchmark/releases/tag/v1.0.0
