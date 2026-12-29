"""Legal game positions that differ in one thing.

``rules`` replays a complete (all tiles visible) record of a hand and reports every rule violation; ``scene`` and
``build`` make records from self-play or from a short description of the table; ``counterfactual`` changes exactly one
thing about a position (which tile was discarded, the dora, the points, ...) and proves that both versions are legal.

The five constraints a counterfactual pair has to keep:

1. the 136 tiles are conserved, with one red five per suit;
2. what the player to move has seen does not change, apart from the one thing being changed;
3. every player's history is legal;
4. the edit is minimal: one target predicate flips;
5. an independent rule engine (the ``mahjong`` library and RiichiEnv) accepts the record.
"""
