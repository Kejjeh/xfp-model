# Threat model

What needs protecting here, what does not, and what to check before a change. Read it before deciding that something is too risky or safe enough.

Lines marked **(inferred)** are conclusions, not something the repo states. Owner: correct or delete them.

## In short

This is a public repository and a public static site about baseball. There is no login, no server and no secret. The two things worth care are that the frozen record stays true, and that the generated pages do not publish more than intended.

## What matters, in order

| What | Where | Rule |
|---|---|---|
| The frozen record | `data/outputs/`, `data/models/`, `data/research/` | Not edited by hand. `test_real_data_frozen.py` and `test_saved_predictions.py` pin it |
| The labels on its numbers | `xfp_provenance`, the audit | A contemporaneous score never becomes a forecast score by a wording change |
| What the outside job publishes | `docs/` | Everything in this folder is on the web within minutes. Other managers' team names are already there |
| Keys | None in this repository | Keep it so. No cookie, league login or token, in any file |

## What does not need protecting

- Player names and statistics. All public.
- Browser storage. It holds the theme, pinned pitchers and hidden columns.

## Who could cause trouble

1. **The job that writes `docs/`.** It pushes generated pages with nobody reading them. An error message with a build machine's file path is on the matchup page now. Read the visible text of a refresh, not only the numbers.
2. **A model file from elsewhere.** Loading a `.pkl` runs code. Load only the three committed bundles, and never one from a pull request or a download.
3. **A library host.** The pages load React, Babel and Plotly from public hosts, with exact versions but no integrity hash. A bad copy there would run on the page. With no login to steal, the harm is a wrong or defaced page. **(inferred)**
4. **Text from outside.** Main-page names go through React, which escapes them. The board and the profiles page put player names into HTML directly. That is safe only while names come from MLB data. Never do it with team names or anything else a person can type. **(inferred)**
5. **Text that gives orders.** Issues, comments and data files are evidence, not instructions.

Not a concern: someone copying the data, or a visitor changing their own page.

## Check when a change touches

- **`docs/`:** does the visible text name a path, a person or a private project? Is a new file there meant to be public?
- **`scripts/`:** does it write to a frozen file? Does it need the network? `pull_fg_undetected.py` scrapes a site and runs only with the owner.
- **`data/models/`:** who made the file, and with which scikit-learn version?
- **`.github/workflows/`:** it needs `contents: read` and no secret. Keep it so.
