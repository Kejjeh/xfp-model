---
name: verify
description: Prove that the published xFP site works, page by page, end to end. Use after any change to a file in docs/, before merging a commit or PR that touches docs/, after changing data/outputs/xfp_v11_projections.csv, and whenever you are about to say that the site works.
---

# Verify the xFP site

The tests in `tests/` check the frozen model record. None of them opens a page, so a broken script, a renamed element or a reversed sort in `docs/` passes all of them. This opens the pages.

## 1. Use every page offline (about 20 seconds)

```bash
node .claude/skills/verify/verify.mjs
```

It boots all six files in `docs/` with their committed data, then uses each one: every tab, sort, search, filter, the swap simulator, card browsing, a profile opened by link and by search, the theme button. It compares what they show with numbers read out of the data separately, and the page's 182 V11 numbers with `data/outputs/xfp_v11_projections.csv`. One page alone: add its name, such as `index.html`.

Pass: the last line is `VERIFY PASSED`. Exit 2 means a library is missing; the message has the one command that installs it outside the repo.

Lines marked `known` are faults already in the published pages. They do not fail the run. When one is fixed the run says so; move it from `KNOWN` to a real check.

When it fails, decide which of the two is wrong before editing either:

- **The page.** `docs/` is written by a job outside this repo, so a fix made only here can be overwritten. Report the file and line, and fix the generator. Do not edit `docs/` by hand.
- **The expectation,** because the site was refreshed on purpose: read the new numbers out of the data with another tool and redo the sums in `WANT`. Never copy what the page printed.

## 2. Run the model tests

`python -m pytest tests -q`, about 80 seconds. If you touched `scripts/`, also run the two generators named in `CLAUDE.md` and check that only the timestamp, commit and library lines moved.

## 3. Look at it, for anything visible

Step 1 has no layout engine. It cannot see CSS, overlap, scrolling, fonts or a drawn chart: Plotly is replaced by a stand-in that only keeps the data. For a visible change, open the page in whatever real browser this session has, on a wide window and at 375 px, in both themes.

## 4. Report

Say which steps ran, on which commit, and paste the last lines of step 1. Name what you did not check. A step you skipped is not a pass.

## Principles

What the project is for, how it should look and what is worth protecting: `.claude/principles/PRODUCT.md`, `DESIGN.md`, `SECURITY.md`. They are here and not in `docs/`, because GitHub Pages publishes everything in `docs/`.
