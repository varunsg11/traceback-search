# Design

Describes the demo page as built (`src/tbsearch/static/index.html`). Product facts are in `PRODUCT.md`.

## World
A git commit graph. Results hang off a vertical trunk in rank order; each result is a horizontal lane with three
stops: the issue, the pull request that closed it, the release tag. Dense ruled rows, no cards. Light ground,
because the page is watched over a compressed Zoom share in lit rooms.

## Color (CSS custom properties on `:root`)
| Token | Value | Meaning |
|---|---|---|
| `--ground` / `--panel` | `#f6f8fa` / `#ffffff` | page, and the surfaces that hold content |
| `--ink` / `--ink-2` | `#0f1728` / `#48546a` | text, secondary text |
| `--rule` / `--trunk` | `#d5dce6` / `#9aa6b8` | hairlines, the rank trunk |
| `--query` | `#5136c9` | the query, the primary action, frames shared with the query |
| `--shipped` | `#116b32` | fix is in a release |
| `--merged` | `#8a5a00` | fix merged, in no release yet |
| `--unknown` | `#5b6676` | no linked PR, or release unknown |
| `--danger` | `#a4262c` | exception names, errors |

Color always carries one of these meanings. A row sets `--lane` from its fix status and everything on the lane
inherits it.

## Type
System sans (`Segoe UI Variable Text` first) for all UI; monospace (`Cascadia Code` first) only for code: frames,
exception names, issue ids, version tags. 16px base, sizes 13–20px, weights 400 / 650 / 700. Tabular numerals.
No web fonts, so the page works offline.

## Components
- **Rail and node:** 2px lines, 12px round nodes. Filled = used or shared; hollow = ignored; a red diamond ends a
  stack at its exception. Dashed line = the path stops in something unknown or unreleased.
- **Tag:** version label with a pointed left edge (`clip-path`), tinted with the lane color.
- **Ranker switch:** five joined buttons; the selected one is ink-filled. Rankers the index lacks are disabled and say why.
- **Meters:** 54px bars for the three traceback-similarity components, each with its number beside it.
- **Disclosure:** the frame list of a result opens in place; the top result opens by default.

## Motion
One moment: when the ranker changes, rows slide to their new rank (FLIP, 520ms, ease-out) and new rows enter from
the right. Off under `prefers-reduced-motion`.

## Layout
Two columns from 960px: query (sticky, 360–480px) and ranking (content capped at 1080px). One column below that,
with lanes stacked vertically. The numbers section sits under both.
