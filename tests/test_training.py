"""The training pipeline on games made by self-play in the engine (no game records).

Packing and the on-the-fly features are checked against the reader's own view of the same events; the network must not
change its answers when later events or hidden tiles change; a short run trains, pauses and resumes.
"""

import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("riichienv")
pytest.importorskip("mahjong")

from riichiaudit.benchmark.build import answer_key  # noqa: E402
from riichiaudit.consistency.rewrite import mask  # noqa: E402
from riichiaudit.reader import feed as F  # noqa: E402
from riichiaudit.reader import moments as Q  # noqa: E402
from riichiaudit.reader import pack, train, view  # noqa: E402
from riichiaudit.reader.guard import Guard  # noqa: E402
from riichiaudit.reader.net import ReaderNet, Unit, loss_fn  # noqa: E402
from selfplay import play  # noqa: E402


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("packs")
    logs = root / "logs"
    logs.mkdir()
    games = {f"selfplay-{seed}": play(seed) for seed in range(6)}
    for name, events in games.items():
        (logs / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    out = root / "packed"
    pack.pack(logs, out, room="jade", per_part=4)
    with np.load(out / "games.npz") as z:
        names, room = z["names"], z["room"]
    # roles by hand: a training game, a selection game and test games, so that each group is there
    role = np.array([0, 0, 0, 1, 1, 2], np.int8)
    np.savez(out / "games.npz", names=names, role=role, room=room)
    return out, games, [str(n) for n in names]


def to_torch(x):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in x.items()}


def test_features_equal_the_view_of_the_same_events(packed):
    out, games, names = packed
    store = F.Store(out)
    hands = [list(pack.split_hands(games[n])) for n in names]
    checked = after_claims = riichi_seen = calls_seen = ready = 0
    for h in range(store.n):
        events = hands[store.K["gid"][h]][store.K["kidx"][h]]
        rows = [i for i, e in enumerate(events) if e["type"] in ("dahai", "chi", "pon", "daiminkan", "ankan", "kakan")]
        x = to_torch(store.load(np.array([h])))
        for te in range(store.K["ne"][h]):
            e = store.K["e0"][h] + te
            if store.E["k"][e] != 0 or store.E["wall"][e] <= 0:
                continue
            me = int(store.E["s"][e])
            claimed = store.E["pre"][e] == 2                    # the discard after an own chi or pon
            stop = rows[te]
            while events[stop]["type"] not in (("chi", "pon") if claimed else ("tsumo",)):
                stop -= 1
            prefix = events[:stop + 1]
            seen = view.look(mask(prefix, me), me, view.ROOMS["jade"])
            v = view.pack([seen])
            q = F.make(x, torch.tensor([0]), torch.tensor([te]))
            for key in ("ntok", "hand", "vis", "gen", "ost", "ond", "scores", "misc"):
                got = q[key].numpy().astype(np.int64).reshape(-1)
                want = v[key].astype(np.int64).reshape(-1)
                assert np.array_equal(got, want), (h, te, key, got, want)
            assert np.array_equal(q["tok"].numpy()[0, :te].astype(np.int64), v["tok"][0, :te].astype(np.int64))
            # who would win on which tile: the packed answers against the benchmark's answer key
            truth = answer_key(prefix, me, seen)
            labels = F.mask34(q["R"])[0].numpy()
            for r in range(3):
                if seen["ost"][r]:
                    assert np.array_equal(labels[r], truth[r]), (h, te, r)
                    ready += int(truth[r].any())
            checked += 1
            after_claims += claimed
            riichi_seen += int((v["ost"][0] & 1).any())
            calls_seen += int((v["ost"][0] >> 1).any())
    assert checked > 500 and after_claims > 50 and riichi_seen > 50 and calls_seen > 100 and ready > 100


def test_packed_games_are_not_mixed_with_those_of_an_earlier_run(packed, tmp_path):
    out, games, names = packed
    logs = tmp_path / "logs"
    logs.mkdir()
    for name in names[:2]:
        (logs / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in games[name]), encoding="utf-8")
    hands, left_out = pack.pack(logs, tmp_path / "packed", per_part=1)
    assert F.Store(tmp_path / "packed").n == hands and not left_out
    with pytest.raises(FileExistsError, match="empty folder"):
        pack.pack(logs, tmp_path / "packed", per_part=2)
    (logs / f"{names[0]}.json").write_text(json.dumps(games[names[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="two logs have the name"):
        pack.pack(logs, tmp_path / "again")


def test_unusable_logs_are_left_out_and_the_others_can_be_read(packed, tmp_path):
    _, games, names = packed
    good = games[names[0]]
    three = [dict(e, scores=[35000] * 3, tehais=e["tehais"][:3]) if e["type"] == "start_kyoku" else e for e in good]
    lost = next(i for i, e in enumerate(good) if e["type"] == "tsumo")
    logs = tmp_path / "logs"
    logs.mkdir()
    for name, events in (("good", good), ("three", three), ("gap", good[:lost] + good[lost + 1:])):
        (logs / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    hands, left_out = pack.pack(logs, tmp_path / "packed", per_part=2)
    assert left_out.total() == 2 and left_out["not a four-player game"] == 1
    store = F.Store(tmp_path / "packed")
    assert store.n == hands == len(list(pack.split_hands(good)))
    with np.load(tmp_path / "packed" / "games.npz") as z:
        assert {str(z["names"][g]) for g in store.K["gid"]} == {"good"}


def test_a_hand_without_any_tenpai_can_be_packed_and_read(packed, tmp_path):
    _, games, names = packed
    events = games[names[0]]
    first = next(pack.split_hands(events))
    cut = [i for i, e in enumerate(first) if e["type"] == "dahai"][3]
    logs = tmp_path / "logs"
    logs.mkdir()
    short = [*first[:cut + 1], {"type": "end_kyoku"}]
    (logs / "short.jsonl").write_text("\n".join(json.dumps(e) for e in short), encoding="utf-8")
    pack.pack(logs, tmp_path / "packed")
    store = F.Store(tmp_path / "packed")
    assert len(store.W["w"]) == 0
    x = store.load(np.array([0]))
    assert x["live"].sum() == 4 and not x["w"].any() and x["w"].shape == x["s"].shape


def test_validation_moments_belong_to_their_games_and_settings(packed, tmp_path):
    out = packed[0]
    first = Q.validation_set(out, tmp_path, 100, seed=1)
    again = Q.validation_set(out, tmp_path, 100, seed=1)
    assert all(np.array_equal(first[k], again[k]) for k in first)
    with pytest.raises(ValueError, match="other settings"):
        Q.validation_set(out, tmp_path, 100, seed=2)


def test_validation_moments_belong_to_what_was_played_not_to_the_file_names(packed, tmp_path):
    out, games, names = packed
    (tmp_path / "logs").mkdir()
    (tmp_path / "run").mkdir()
    for name, events in zip(names, (games[n] for n in reversed(names))):        # the same names, other games
        (tmp_path / "logs" / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    pack.pack(tmp_path / "logs", tmp_path / "packed", room="jade", per_part=4)
    shutil.copyfile(out / "games.npz", tmp_path / "packed" / "games.npz")
    Q.validation_set(out, tmp_path / "run", 100)
    with pytest.raises(ValueError, match="other games"):
        Q.validation_set(tmp_path / "packed", tmp_path / "run", 100)
    shutil.copytree(out, tmp_path / "copy")
    assert Q.contents(tmp_path / "copy") == Q.contents(out) != Q.contents(tmp_path / "packed")


def batch_of(out, size=16, seed=0):
    store = F.Store(out)
    b = np.random.default_rng(seed).choice(store.n, min(size, store.n), replace=False)
    return store, b, to_torch(store.load(b))


def differences(u, v, where):
    return max(float((u[k] - v[k])[where].detach().abs().max()) for k in ("r", "w", "t", "n", "s"))


def test_answers_ignore_later_events_and_hidden_tiles(packed):
    torch.manual_seed(0)
    _, _, x = batch_of(packed[0])
    n, length = x["s"].shape
    gen = torch.Generator().manual_seed(0)
    te, ok = Q.choose(x, 4, gen)
    net = ReaderNet(32, 1, 1, 2, 64, 0.0, 1).eval()
    p, q, m = train.ask(net, x, te, ok, "cpu")
    assert int(m.sum()) > 40
    later = {k: v.clone() for k, v in x.items()}
    cutoff = torch.randint(8, 40, (n,))
    late = torch.arange(length)[None] > cutoff[:, None]
    for c, hi in (("t", 34), ("f", 4), ("s", 4)):
        random_values = torch.randint(0, hi, (n, length)).to(later[c].dtype)
        later[c] = torch.where(late & (x["k"] == 0), random_values, later[c])
    keep = m & (q["te"] <= cutoff[q["bi"]])
    p2, _, _ = train.ask(net, later, te, ok, "cpu")
    assert int(keep.sum()) > 10 and differences(p, p2, keep) < 1e-5
    shuffled = dict(q)
    for k in ("T", "W", "R", "sh", "hers"):
        shuffled[k] = q[k][torch.randperm(len(q[k]))]
    p3 = net(x, shuffled, n * 4, 4)
    assert differences(p, p3, m) == 0


def test_suit_swap_moves_questions_and_answers_together(packed):
    _, _, x = batch_of(packed[0], seed=1)
    n = len(x["s"])
    te, ok = Q.choose(x, 4, torch.Generator().manual_seed(1))
    bi = torch.arange(n)[:, None, None].expand(n, 4, 4).reshape(-1)
    m = ok.reshape(-1)
    perm = torch.tensor([[1, 2, 0]]).expand(n, 3)
    q1 = F.make(x, bi, te.reshape(-1), relative_events=False)
    q2 = F.make(F.swap(x, perm), bi, te.reshape(-1), relative_events=False)
    kinds = torch.arange(34)
    moved = torch.where(kinds < 27, perm[0][(kinds // 9).clamp(max=2)] * 9 + kinds % 9, kinds)[None].expand(len(bi), 34)

    def move(v):
        return torch.empty_like(v).scatter_(1, moved, v)

    for c in ("hand", "vis", "gen", "still"):
        assert torch.equal(move(q1[c])[m], q2[c][m]), c
    for c in ("T", "sh", "ost", "ond", "scores"):
        assert torch.equal(q1[c][m], q2[c][m]), c
    for r in range(3):
        assert torch.equal(move(F.mask34(q1["W"][:, r]))[m], F.mask34(q2["W"][:, r])[m])
    assert bool((q1["hand"] != q2["hand"])[m].any())


def test_a_few_steps_lower_the_loss(packed):
    torch.manual_seed(0)
    _, _, x = batch_of(packed[0], seed=2)
    te, ok = Q.choose(x, 4, torch.Generator().manual_seed(2))
    net = ReaderNet(32, 1, 1, 2, 64, 0.0, 1).train()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    first = None
    for _ in range(20):
        p, q, m = train.ask(net, x, te, ok, "cpu")
        loss, _ = loss_fn(p, q, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss.detach())
    assert float(loss.detach()) < 0.8 * first
    assert not [name for name, t in net.named_parameters() if t.grad is None]


def test_training_pauses_and_resumes(packed, tmp_path, capsys):
    common = ["--packs", str(packed[0]), "--run", str(tmp_path), "--name", "tiny", "--dev", "cpu", "--d", "32",
              "--enc", "1", "--dec", "1", "--h", "2", "--ff", "64", "--B", "4", "--M", "2", "--steps", "60",
              "--minutes", "10", "--every", "1000", "--quick", "1", "--validation", "400"]
    assert train.main(common + ["--until", "2020-01-01 00:00"]) == 0
    assert "TRAIN PAUSED" in capsys.readouterr().out
    assert train.main(common) == 0
    printed = capsys.readouterr().out
    assert "resuming at step 50" in printed and "TRAIN OK" in printed
    assert (tmp_path / "tiny.pt").exists() and json.loads((tmp_path / "tiny.json").read_text())["steps_done"] == 60


def test_guard_returns_to_a_snapshot_when_the_loss_jumps():
    guard = Guard(block=10, gap=20, back=20, up=0.5, most=2)
    for step in range(10, 101, 10):
        value = 1.0 if step != 90 else 5.0
        why = guard.sick(step, value)
        if why:
            assert step == 90
            break
        guard.keep(step, lambda: {"step": step})
    s, snapshot = guard.back(90)
    assert s == 60 and snapshot == {"step": 60} and guard.cap == pytest.approx(0.6)
    assert guard.sick(70, float("nan")) is not None
    assert guard.sick(80, 1.0, scale=1.0) is not None


def test_the_gradient_of_unit_written_by_hand_agrees_with_autograd():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 5, 8, requires_grad=True)
    s = (1 + torch.rand(3, 1, 1)).requires_grad_()
    w = torch.randn(2, 3, 5, 8)
    by_hand = torch.autograd.grad((Unit.apply(x, s) * w).sum(), (x, s))
    plain = torch.autograd.grad((s * x / x.norm(dim=-1, keepdim=True) * w).sum(), (x, s))
    for a, b in zip(by_hand, plain):
        assert torch.allclose(a, b, atol=1e-5)
