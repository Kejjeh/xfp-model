# Product principles

What xfp-model is for now, and how to choose when two good options conflict. `README.md` has the model, `data/research/EVAL_PROVENANCE_AUDIT.md` (findings D1 to D11) has the evidence.

Lines marked **(inferred)** are conclusions, not something the repo states. Owner: correct or delete them.

## What it is

Two things that share a repository:

1. **A frozen record.** The V11 model of starting pitchers' fantasy points, its inputs, its audit and its tests. Live model work moved to another repository on 2026-12-06.
2. **A published site.** Six pages in `docs/` that the owner used to run one fantasy baseball team in 2026. A job outside this repository writes them. The last data is from early September 2026.

## Principles

1. **Frozen means frozen.** Predictions, bundles and experiment logs do not change. Scripts that would replace them refuse to run without a flag that only the owner asks for.
2. **A number is labelled with what it is.** The 2026 figures (r 0.511, average miss 3.393) are contemporaneous: the starts that are scored were also inputs. Never call them a forward test. The 0.614 is archived and used a leaky feature.
3. **No future data in the past.** New evaluation uses the point-in-time mode. The old mode exists only to reproduce old numbers.
4. **Say what cannot be done.** V11 cannot be retrained here, because two inputs are not in the repository. Do not approximate it quietly.
5. **An old page reads as old.** Every page shows its date. Do not restamp one. **(inferred)**
6. **Failed ideas stay written down.** V9, V10 and V12 are documented as negative results.
7. **It costs nothing to run.** Static pages and committed files, no server and no key. **(inferred)**

## The owner's calls

- Retraining, a new model version, or a change to how inputs are blended.
- Relabelling a headline number.
- Whether the frozen pages stay up, are marked as archived, or come down. **(inferred)**

## Out of scope

- New features for the model or the site. Those belong where the live code is.
- Hand edits to generated files or to `docs/`.
- Serving anyone other than the owner. It is a personal, non-commercial project.
