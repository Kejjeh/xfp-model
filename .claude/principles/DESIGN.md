# Design principles

How the six pages look and behave today. Use this to judge a refreshed page, not to redesign a frozen one.

Lines marked **(inferred)** are conclusions, not something the repo states. Owner: correct or delete them.

## Principles

1. **The decision first.** The main page opens on the owner's team. The matchup page leads with the score, the projected finish and the win chance. **(inferred)**
2. **One family.** All six pages share a navigation bar, a serif for reading, a monospace for numbers and one theme setting. Dark is the default. The choice is stored once and every page reads it.
3. **Tables that work.** A header click sorts. Columns can be hidden, and the choice is remembered. The player's name can never be hidden.
4. **Sorting moves rows and loses none.** A row's detail lines travel with it.
5. **Colour has a meaning.** Green helps, red hurts, amber is a caution, orange is the accent. The sign or the word is always there as well. **(inferred)**
6. **Missing reads as a dash.** Never `undefined`, `NaN` or 0. Two places break this today; `verify` lists them as known.
7. **A guess is marked as one.** LOW-CONF, est, cap-approx and similar tags stay next to the number.
8. **The same number everywhere.** The decision console is on two pages and must give the same answer on both.
9. **A link lands on the right player.** If that player has no page, say so. Three kinds of link break this today; `verify` lists them.

## Always

- Each page is one HTML file that opens without a build step. Profiles also loads one data file.
- React, its in-browser compiler and Plotly are pinned to exact versions. A version change is a change to test.
- The profile data is over 40 MB. Do not add to it without a reason. **(inferred)**
- Check a phone width and both themes in a real browser. `verify` cannot.
