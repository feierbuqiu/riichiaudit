# Recounts

Many numbers of the tile-reading paper were counted a second time by the programs in `src/riichiaudit/recounts/`,
written separately from the first ones; Appendix F of the paper states which. `results/` holds their output on the data
of the paper (human games on Mahjong Soul, which are not redistributed). The same programs run on game logs that you
supply.

## From game logs to the counts

```bash
pip install -e ".[recounts,logs]"
python -m riichiaudit.recounts.tables --logs LOGS --out DIR   # LOGS: a folder or a zip of mjai logs, one file per game
python -m riichiaudit.recounts.tsumogiri_run --base DIR       # and the other counts in the same way
```

`tables` turns complete logs in mjai format, with the tiles of all four players visible, into the record tables that the
counts read. A thousand games take about ten seconds with four processes of less than half a gigabyte each. Public logs
of this form are, for example, the daily packs of the RiichiLab ladder (<https://riichi.dev>), which are games between
AI players. Several collections are kept apart by a name: `--logs a.zip b.zip --source a b`. Three-player games, logs
with hidden tiles and logs that contradict themselves are left out and reported.

On 159,498 hands of the paper's own data, `tables` gives the same rows and values as the tables behind the paper, with
one difference: in 11 hands that were abandoned because all four players had declared riichi, the log omits the fourth
declaration, and `tables` adds it.

## The counts

```bash
python -m riichiaudit.recounts.tsumogiri_run --base DIR       # open hands: tenpai rate by run of drawn discards (D1)
python -m riichiaudit.recounts.tenpai_after_riichi --base DIR # after a riichi: tenpai rate by discard and turn (D7)
python -m riichiaudit.recounts.eight_questions --base DIR     # wall content, deal-in cost, claims, release, passed tiles
python -m riichiaudit.recounts.supplement --base DIR          # likely hands behind open melds, passed tiles, early release
python -m riichiaudit.recounts.supplement2 --base DIR         # two waiting tiles at once, claiming into tenpai
python -m riichiaudit.recounts.tsumogiri_riichi --base DIR    # riichi on the drawn tile
python -m riichiaudit.recounts.clue_ratios --base DIR         # seven clues, two-sided and gukei waits
python -m riichiaudit.recounts.block_ratios --base DIR        # early discards and the wait patterns still held
python -m riichiaudit.recounts.wall_draws --base DIR          # draws after claims against equal chances (Appendix A.3)
```

Each of these takes

* `--parts N`: the number of part files used from each half of the collection (for `wall_draws` from all of it). `0`
  stands for all. The default is the number behind the stored results; no part file is used twice, so that a small
  collection is simply used up. A run with fewer than the default is a trial run and is written to `NAME_trial.json`;
* `--procs N`: the number of processes, and `--out FOLDER`: the folder for the result (default: the current one).

`tsumogiri_run`, `tenpai_after_riichi`, `eight_questions`, `supplement`, `clue_ratios` and `wall_draws` also take
`--exclude FILE` (game ids to leave out, one per line). The counts need only `pip install -e ".[recounts]"` (pyarrow
and duckdb).

A list in a result holds, unless its name states the order,

| Result | Order of the numbers |
|---|---|
| `tsumogiri_run` | tenpai rate in %, number of discards, half-width of the 99% interval; cells with fewer than 300 discards are left out |
| `tenpai_after_riichi` | tenpai rate in %, number of discards, half-width of the 99% interval |
| `eight_questions` | number of cases, rate in % |
| `clue_ratios` | ratio, 99% interval from and to, waiting tiles with the clue, all tiles with the clue |
| `block_ratios` | ratio, 99% interval from and to, patterns held with the clue |

`null` stands for a value that too few cases leave undefined. The tile with which a riichi is declared is left out of
`tenpai_after_riichi`, `tenpai_lookup` and question 7 of `eight_questions`, because the declaration itself shows that the
hand is tenpai; `tenpai_lookup` adds the same numbers with these tiles.

## Other recounts

| Command (`python -m riichiaudit.recounts.…`) | Quantity | Input |
|---|---|---|
| `clue_sides` | the number of clues that move only two-sided waits, only gukei waits, or both | `results/clue_multipliers.json` (included) |
| `block_share --kind riichi --jade POSITIONS ROWS --throne POSITIONS ROWS` (or `--kind open`) | the share of our reading model's information reached by the wait-pattern counting model and by simpler versions of it, with 99% intervals (Section 4.1 and Figure 6 of the tile-reading paper); `open`: opponents with claimed tiles and at least seven discards | user-supplied positions and labelled rows (format in the program); the parameters are those of `../counting_model/parameters.json` |
| `worked_example` | the constructed position of Appendix H: remaining suji, danger by the rule, share in the counting model | `../counting_model/example.json` (included) |
| `tenpai_lookup --fields GLOB` | tenpai status of players without riichi, predicted from public facts | one row per discard after a riichi (columns in the program; needs `duckdb`) |
| `claim_lookup --fields GLOB` | claim probability of a discard, predicted from public facts | one row per claim chance (columns in the program; needs `duckdb`) |
| `samples --games FILE --weights FILE --moments DIR --wall FILE` | discards per player and game facing a riichi or open hand; games used to train and test the reading model | arrays of the sampled moments (format in the program) |
| `riichi_or_dama --sims DIR` | points gained by riichi over dama, by wait and value (Section 8.3 of the tile-reading paper) | records of hands simulated both ways (format in the program) |
| `rank_points --games FILE` | rank points between first and fourth place | final scores and placements of games whose last hand is settled (column `settled`) |

`results/riichi_or_dama_pxr.json` holds the comparison of Section 8.3 in which PXR completes the hands instead of
Mortal: the points gained by riichi over dama for 27 combinations of wait and value, on 61,034 hands.

`python -m riichiaudit.consistency.suit_balance --packs DIR` counts man and pin discards in public RiichiLab game packs
(result in `consistency/results/suit_balance.json`).

## Layout of the record tables

The nine counts read these tables, which `tables` writes:

```
DIR/seat_history/part-0000.parquet ...      one row per seat and hand
DIR/riichi_samples/part-0000.parquet ...    one row per accepted riichi
DIR/open_samples/part-0000.parquet ...      one row per discard of a player with open melds
DIR/kyoku_summary.parquet                   one row per hand; one row group per part (may also sit one folder up)
```

Part files with the same number hold the same games. In the data of the paper, the first half of the part files is one
room and the second half the other; with a single collection the two halves are simply two samples of it, and for
collections of unequal size `--parts 0` counts all of both. The column `source` names the room (`ms_jade` and
`ms_throne` are printed as Jade and Throne, anything else as it is), and only rows with `split == "test"` are counted;
`wall_draws` counts all rows. `tables` writes `test` in every row.

## Codes

* Tiles: 0-8 are 1-9 man, 9-17 pin, 18-26 sou, 27-33 east south west north white green red; 34-36 the red fives of man,
  pin, sou. `*_n34` columns are counts of the 34 kinds (red fives folded in), `*_mask` columns bit masks over them.
* Events are numbered within a game; discards, melds and riichi use the same numbering.

## Columns

`seat_history`: `game_id`, `source`, `split`, `kyoku_idx`, `seat`, `deal_hand_n34`, `deal_shanten`; per discard the
lists `d_event_idx`, `d_tile`, `d_tsumogiri`, `d_riichi_decl` (the tile with which a riichi is declared), and the hand
after the discard `d_hand_n34`, `d_shanten`, `d_tenpai`, `d_n_open_melds`, what came before the discard `d_pre_kind` (0
a draw, 1 the replacement tile after a quad, 2 an own chi, 3 an own pon), and the tile drawn or claimed with its event
number `d_in_tile`, `d_in_event_idx`; per meld the lists `m_event_idx`, `m_kind` (`chi`, `pon`, `daiminkan`, `kakan`,
`ankan`), `m_tiles` (four tiles, -1 when absent), `m_called_tile`, `m_called_discard_idx` (event number of the discard
that was claimed); `riichi_accepted`, `riichi_accept_event_idx`, `result_type` (`hora` or `ryukyoku`), `dealt_in`
(another player won by ron on a tile of this seat).

`riichi_samples`: `game_id`, `source`, `split`, `kyoku_idx`, `seat` (the riichi player), `is_first_riichi`,
`accept_event_idx`, `decl_tsumogiri`, `river_len` [4], `river_tile` [128] and `river_flag` [128] (32 per seat in order;
the flag adds up 1 tsumogiri, 2 riichi declaration, 4 claimed by another player, 8 discarded after an accepted riichi),
`public_seen_n34` (copies visible to everyone), `dora_markers` [5], `melds_n` [4], `hand13_n34` (the riichi hand),
`wait_mask`, `furiten` (the hand cannot win by ron), `wait_class` (`ryanmen`, `badshape` or `other`), `good_shape` (a
two-sided wait, or at least three kinds of tile).

`open_samples`: `game_id`, `source`, `split`, `kyoku_idx`, `discard_event_idx`, `seat`, `seat_wind`, `round_wind` (0
east), `is_dealer`, `after_call`, `discard_tsumogiri`, `n_open_melds`, `n_riichi_others`, `is_tenpai`, `n_markers`,
`dora_markers`, `river_len`, `river_tile`, `river_flag`, `melds` [128] (4 seats x 4 melds x 8 numbers: kind 1 chi, 2
pon, 3 claimed quad, 4 extended quad, 5 concealed quad, 0 none; then the four tiles; the last three numbers are not used
here), `public_seen_n34`, `hand_n34`, `yaku_ron_mask` (waiting tiles for which the hand has a yaku by ron, marked even
while the player is in furiten), `furiten` (the hand cannot win by ron at all at this moment; null when it is not
tenpai), `ron_pay` [34] (points of that win per tile).

`kyoku_summary`: `game_id`, `kyoku_idx`, `opening_dora` (the first indicator).

## Two irregularities of the game records

Both were found while replaying human games from Mahjong Soul. Records from other sources may have irregularities of
their own.

**The dora indicator after a quad (kan) can be missing.** In one check of Jade Room records, the new indicator was
recorded after only 13 of 356 quads. A replayer then has to invent one. Decisions after such a quad should be excluded
before any program that reads the dora is applied.

**Before 25 May 2023 the dealer's first drawn tile is not recorded.** Up to 23 May 2023 the record gives the highest of
the dealer's 14 starting tiles in that place; 24 May is mixed; from 25 May it is the real draw. For earlier games the
dealer's first draw and first discard should be excluded from any analysis of the drawn tile
(`riichiaudit.logs.river_rules` accepts such records with `dealer_first_hand_cut=True`).
