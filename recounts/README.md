# Recounts

The numbers of the tile-reading paper were counted by the first programs and counted again by the programs in
`src/riichiaudit/recounts/`, written separately. `results/` holds their output on the data of the paper (human games on
Mahjong Soul, which are not redistributed). The same programs run on user-supplied records laid out in the same columns.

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

Installation: `pip install -e ".[recounts]"` (pyarrow and duckdb). Each of these takes `--parts` (the number of part
files of each half to use, for `wall_draws` of all files together; fewer than the default is a trial run, written to a
separate file), `--procs` and `--out`; `tsumogiri_run`, `eight_questions`, `supplement` and `clue_ratios` also take
`--exclude FILE` (game ids to leave out, one per line).

## Other recounts

| Command (`python -m riichiaudit.recounts.…`) | Quantity | Input |
|---|---|---|
| `clue_sides` | the number of clues that move only two-sided waits, only gukei waits, or both | `results/clue_multipliers.json` (included) |
| `block_share --kind riichi` (or `open`) | the share of our reading model's information reached by the wait-pattern counting model and by simpler versions of it, with 99% intervals (Section 4.1 and Figure 6 of the tile-reading paper); `open`: opponents with claimed tiles and at least seven discards | user-supplied positions and labelled rows (format in the program); the parameters are those of `../counting_model/parameters.json` |
| `worked_example` | the constructed position of Appendix H: remaining suji, danger by the rule, share in the counting model | `../counting_model/example.json` (included) |
| `tenpai_lookup --fields GLOB` | tenpai status of players without riichi, predicted from public facts | one row per discard after a riichi (columns in the program; needs `duckdb`) |
| `claim_lookup --fields GLOB` | claim probability of a discard, predicted from public facts | one row per claim chance (columns in the program; needs `duckdb`) |
| `samples` | discards per player and game facing a riichi or open hand; games used to train and test the reading model | arrays of the sampled moments (format in the program) |
| `riichi_or_dama --sims DIR` | points gained by riichi over dama, by wait and value (Section 8.3 of the tile-reading paper) | records of hands simulated both ways (format in the program) |
| `rank_points --games FILE` | rank points between first and fourth place | final scores and placements of games whose last hand is settled (column `settled`) |

`results/riichi_or_dama_pxr.json` holds the comparison of Section 8.3 in which PXR completes the hands instead of Mortal:
the points gained by riichi over dama for 27 combinations of wait and value, on 61,034 hands.

`python -m riichiaudit.consistency.suit_balance --packs DIR` counts man and pin discards in public RiichiLab game packs
(result in `consistency/results/suit_balance.json`).

## Layout of the record tables

The first nine commands above read these tables:

```
DIR/seat_history/part-0000.parquet ...      one row per seat and hand
DIR/riichi_samples/part-0000.parquet ...    one row per accepted riichi
DIR/open_samples/part-0000.parquet ...      one row per discard of a player with open melds
DIR/kyoku_summary.parquet                   one row per hand; one row group per part (may also sit one folder up)
```

Part files with the same number hold the same games. The first half of the part files is one room, the second half the
other (with a single room the two halves are simply two samples of it). The column `source` names the room (`ms_jade`
and `ms_throne` are printed as Jade and Throne, anything else as it is), and only rows with `split == "test"` are
counted; `wall_draws` counts all rows.

## Codes

* Tiles: 0-8 are 1-9 man, 9-17 pin, 18-26 sou, 27-33 east south west north white green red; 34-36 the red fives of
  man, pin, sou. `*_n34` columns are counts of the 34 kinds (red fives folded in), `*_mask` columns bit masks over them.
* Events are numbered within a game; discards, melds and riichi use the same numbering.

## Columns

`seat_history`: `game_id`, `source`, `split`, `kyoku_idx`, `seat`, `deal_hand_n34`, `deal_shanten`; per discard the
lists `d_event_idx`, `d_tile`, `d_tsumogiri`, and the hand after the discard `d_hand_n34`, `d_shanten`, `d_tenpai`,
`d_n_open_melds`, the kind of draw before the discard `d_pre_kind` (0 a draw, 1 the replacement tile after a quad, 2 or
3 a claim), and the tile drawn with its event number `d_in_tile`, `d_in_event_idx`; per meld the lists `m_event_idx`,
`m_kind` (`chi`, `pon`, `daiminkan`, `kakan`, `ankan`), `m_tiles` (four tiles, -1 when absent), `m_called_tile`,
`m_called_discard_idx` (event number of the discard that was claimed); `riichi_accepted`, `riichi_accept_event_idx`,
`result_type`, `dealt_in` (this seat's last discard was won).

`riichi_samples`: `game_id`, `source`, `split`, `kyoku_idx`, `seat` (the riichi player), `is_first_riichi`,
`accept_event_idx`, `decl_tsumogiri`, `river_len` [4], `river_tile` [128] and `river_flag` [128] (32 per seat in order;
bit 0 of the flag: tsumogiri), `public_seen_n34` (copies visible to everyone), `dora_markers` [5], `melds_n` [4],
`hand13_n34` (the riichi hand), `wait_mask`, `furiten` (the hand cannot win by ron), `wait_class`, `good_shape`.

`open_samples`: `game_id`, `source`, `split`, `seat`, `seat_wind`, `round_wind` (0 east), `is_dealer`, `after_call`,
`discard_tsumogiri`, `n_open_melds`, `n_riichi_others`, `is_tenpai`, `n_markers`, `dora_markers`, `river_len`,
`river_tile`, `river_flag`, `melds` [128] (4 seats x 4 melds x 8 numbers: kind 1 chi, 2 pon, 3 claimed quad, 4
extended quad, 5 concealed quad, 0 none; then the four tiles; the last three numbers are not used here),
`public_seen_n34`, `hand_n34`, `yaku_ron_mask` (waiting tiles for which the hand has a yaku by ron, marked even while
the player is in furiten), `furiten` (the hand cannot win by ron at all at this moment), `ron_pay` [34]
(points of that win per tile).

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
