"""One question from the command line, for example:

    python -m riichiaudit.tiles.claim_inversion.read 2 46m 5m 8p 7s --seen 5m
"""

from __future__ import annotations

import argparse

from riichiaudit.tiles.claim_inversion import crossing, rule


def used_tiles(text: str) -> list[str]:
    """The two tiles used from the hand: "46m" -> 4m and 6m, "P" -> two white dragons."""
    if len(text) == 3 and text[2] in "mps":
        return [text[0] + text[2], text[1] + text[2]]
    if len(text) == 1 and text in "ESWNPFC":
        return [text, text]
    raise ValueError("Write the two tiles used as 46m or 22p; for a pon of an honour write one letter, e.g. P")


def ask(number, used, c, d, x, seen=(), river=()) -> str:
    """What open meld ``number``, made of ``used`` and the claimed tile ``c``, and the discard ``d`` say about ``x``."""
    own = used_tiles(used)
    a, b = sorted(map(rule.tile, own))
    c, d, x = map(rule.tile, (c, d, x))
    seen, river = tuple(map(rule.tile, seen)), tuple(map(rule.tile, river))
    name = rule.TILES[x]
    result = rule.analyze(number, own, rule.TILES[c], rule.TILES[d], name)
    detail = result[name]
    needs_prior = ", ".join(result["requires_prior_tenpai"]) or "none"
    lines = [
        "This looks only at the discard right after this claim; furiten is excluded from the local shape and that "
        "discard.",
        f"If they were not tenpai before the claim, these tiles can also be excluded: {needs_prior}.",
        {
            "excluded": f"Tile counts or furiten alone already exclude a ron on {name}.",
            "only_prior": f"To win on {name} they must have been tenpai before this claim.",
            "only_new": f"To win on {name} they must not have been tenpai before this claim.",
            "either": f"If they can win on {name}, this action alone allows both: tenpai before it, or only now.",
        }[detail["local_history"]],
    ]
    if detail["called_tile_completes_before"]:
        lines.append("The claimed tile would then already have completed the hand; whether it could be won also "
                     "depends on yaku and furiten.")
    if detail["first_requires_four"]:
        four = ", ".join(detail["first_requires_four"])
        lines.append(f"If tenpai only now, the hand before the claim held four copies of each of: {four}.")
    for key, label in (("prior_tenpai_example", "Example, tenpai before the claim"),
                       ("first_tenpai_example", "Example, tenpai only now")):
        if key in detail:
            example = detail[key]
            lines += [f"{label} (no other visible tiles assumed)",
                      f"  {example['before']}, waiting on {example['previous_wait'] or 'nothing'}",
                      f"  → {example['after']}, waiting on {example['current_wait']}"]
    if number == 2 and a != b and len({crossing.component(t) for t in (a, d, x)}) == 3:
        answers = crossing.solve(a, b, c, d, x, seen if x in seen else (*seen, x), river)
        lines.append(f"With the visible tiles given, {len(answers)} hands remain that were tenpai before the chi.")
        lines += [f"  {row['after']}, waiting on {row['wait_before_and_after']} before and after" for row in answers]
        lines.append("This counts only hands tenpai before the chi; even with none left, a hand that became tenpai now "
                     "is still possible.")
    elif seen or river:
        raise ValueError("--seen and --river only apply to a chi as second meld with the chi, the discard and the tile "
                         "asked in three different suits.")
    lines.append("No playing frequencies are used: the examples show shapes, not probabilities or advice.")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("number", type=int, help="which open meld this is, 1 to 4 (no kans)")
    parser.add_argument("used", help="the two tiles used from the hand, e.g. 46m, 22m or P")
    parser.add_argument("c", help="the claimed tile")
    parser.add_argument("d", help="the discard that follows")
    parser.add_argument("x", help="the tile asked about")
    parser.add_argument("--seen", nargs="*", default=[],
                        help="other visible tiles one by one; one copy of the tile asked is assumed")
    parser.add_argument("--river", nargs="*", default=[],
                        help="earlier discards of that opponent one by one, not repeated in --seen")
    args = parser.parse_args(argv)
    try:
        print(ask(**vars(args)))
    except ValueError as problem:
        parser.error(str(problem))


if __name__ == "__main__":
    main()
