"""Testing a saying about reading discards.

``engine`` turns a rule written as data (conditions on the discards, melds and table state, and the tiles the rule
points at) into a test on one sample; ``stats`` compares the exposed tiles with matched controls, with intervals that
resample whole games; ``honest_cre`` searches for conditions under which an effect differs, on one half of the games,
and tests them on the other half; ``aipw`` estimates the effect of a decision from observational records (doubly
robust, games as the unit).
"""
