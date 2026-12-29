"""What does a chi or pon, with the discard that follows it, reveal about the hand before the claim?

``rule.classify`` decides for every tile whether a ron on it is possible at all after the claim, and if so whether the
opponent must already have been tenpai before it.  The other modules check that rule exhaustively: ``finite`` and
``verify`` on every local input with constructed counterexamples, ``converse`` by a second decomposition into ten
independent parts, and ``check_cross`` by listing every seven-tile hand for the second-chi case.  ``all_checks`` runs
them together; ``read`` answers one question from the command line:

    python -m riichiaudit.tiles.claim_inversion.read 2 46m 5m 8p 7s --seen 5m
"""
