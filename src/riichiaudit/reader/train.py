"""Train our reading model on packed games.

    python -m riichiaudit.reader.train --packs DIR --run DIR --name reader --minutes 4320 [--init NAME] [--until TIME]

Each step takes a batch of hands, swaps the three number suits at random, draws moments (``moments.choose``) and
minimises the loss of ``net.loss_fn`` (deal-in and waiting tiles of each opponent, tenpai, and two auxiliary targets).
The weights are averaged over steps.  Every ``--every`` minutes the five validation losses are measured on the first
half of the validation set and the best average is kept in ``run/<name>.pt``; ``run/<name>_part.pt`` holds everything
needed to resume with the same command (other games, other settings or changed programs refuse to resume).  A guard
(``reader/guard.py``) returns to an earlier snapshot when training collapses.

``--init NAME`` starts from the weights of ``run/NAME.pt`` with a new optimiser; the learning rate warms up and then
follows a cosine to the end.  ``--until "2026-12-27 10:30"``, or a file ``run/PAUSE_<name>``, saves and stops ("TRAIN
PAUSED"); the same command continues on the same schedule.  ``--acc 2`` accumulates two batches per step.

The published model has --d 384 --enc 6 --dec 4 --h 8 --ff 1536 --cos 1; it needs a GPU with 12 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from riichiaudit.reader import feed as F
from riichiaudit.reader import moments as Q
from riichiaudit.reader.guard import Guard, to_cpu
from riichiaudit.reader.net import ReaderNet, loss_fn

PROGRAMS = ("feed.py", "moments.py", "net.py", "guard.py", "train.py")
LOSSES = "deal-in %.5f, waits %.5f, tenpai %.5f, tiles held %.3f, shanten %.4f"


def go(x: dict, dev) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in x.items()}


def feeder(store: F.Store, batch: int, seed: int, depth: int = 6) -> queue.Queue:
    """A background thread prepares batches: hands of similar length together, in random order."""
    out = queue.Queue(depth)

    def work():
        rng = np.random.default_rng(seed)
        while True:
            o = rng.permutation(store.n)
            buckets = np.array_split(o, max(1, store.n // (batch * 64)))
            o = np.concatenate([c[np.argsort(store.K["ne"][c], kind="stable")] for c in buckets])
            batches = [o[i:i + batch] for i in range(0, len(o) - batch + 1, batch)] or [o]
            for i in rng.permutation(len(batches)):
                out.put(store.load(batches[i]))

    threading.Thread(target=work, daemon=True).start()
    return out


def ask(net, x, te, ok, dev):
    """The network's answers to the moments ``te`` of a batch, with the questions and which of them count."""
    n, _, m = te.shape
    bi = torch.arange(n, device=dev)[:, None, None].expand(n, 4, m).reshape(-1)
    q = F.make(x, bi, te.reshape(-1), relative_events=False)
    return net(x, q, n * 4, m), q, ok.reshape(-1)


@torch.no_grad()
def validate(net, store, plan, dev, amp) -> list[float]:
    """The five losses on the validation batches."""
    net.eval()
    total = torch.zeros(5, device=dev, dtype=torch.float64)
    n = 0
    for b, t, ok, _ in plan:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            p, q, m = ask(net, go(store.load(b), dev), torch.from_numpy(t).to(dev), torch.from_numpy(ok).to(dev), dev)
        _, v = loss_fn(p, q, m)
        count = int(ok.sum())
        total += v.double() * count
        n += count
    net.train()
    return (total / n).tolist()


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packs", type=Path, required=True, help="folder written by riichiaudit.reader.pack")
    parser.add_argument("--run", type=Path, required=True, help="folder for checkpoints")
    for name, default in dict(name="reader", init="", until="", dev="cuda", frac=1.0, minutes=4320.0, d=384, enc=6,
                              dec=4, h=8, ff=1536, drop=0.1, cos=1, B=96, M=3, acc=1, lr=6e-4, warm=800, seed=2,
                              pieces=0, every=60.0, steps=0, validation=240000, quick=0).items():
        parser.add_argument("--" + name, type=type(default), default=default)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    a = arguments(argv)
    dev = torch.device(a.dev)
    amp = dev.type == "cuda"
    t0 = time.time()
    a.run.mkdir(parents=True, exist_ok=True)
    stop_at = datetime.strptime(a.until, "%Y-%m-%d %H:%M").timestamp() if a.until else None
    pause = a.run / ("PAUSE_" + a.name)
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.85)
    torch.manual_seed(a.seed)
    gen = torch.Generator(dev).manual_seed(a.seed)
    part = a.run / (a.name + "_part.pt")
    here = Path(__file__).resolve().parent
    signature = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "until"}
    signature["games"] = Q.contents(a.packs)
    signature["code"] = {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in PROGRAMS}
    first = None
    if a.init:
        source = a.run / (a.init + ".pt")
        signature["init_sha"] = hashlib.sha256(source.read_bytes()).hexdigest()
        first = torch.load(source, map_location=dev, weights_only=True)
        if any(first["args"].get(k, 0) != getattr(a, k) for k in ("d", "enc", "dec", "h", "ff", "drop", "cos")):
            raise SystemExit(f"the network settings differ from those of {source.name}: {first['args']}")
    store = F.Store(a.packs, keep=Q.fraction(a.packs, a.frac), limit=a.pieces or None)
    print("training: %d games, %d hands, %d moments (%.0f s)"
          % (len(np.unique(store.K["gid"])), store.n, store.moment.sum(), time.time() - t0), flush=True)

    def make():
        return ReaderNet(a.d, a.enc, a.dec, a.h, a.ff, a.drop, a.cos).to(dev)

    net, avg = make(), make()
    guard = Guard(**(dict(block=10, gap=20, back=40, up=3.0) if a.quick else {}))
    if first:
        net.load_state_dict(first["model"])
        print("starting from %s, step %d" % (a.init, first["step"]))
    avg.load_state_dict(net.state_dict())
    print("parameters: %.2f million" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.ndim > 1], weight_decay=0.02),
                             dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0.0)],
                            lr=a.lr, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    selection = F.Store(a.packs, keep=Q.roles(a.packs)[0] == 1)
    questions = Q.validation_set(a.packs, a.run, a.validation)
    half = {k: v[questions["half"] == 0] if k != "all_moments" else v for k, v in questions.items()}
    plan = list(Q.grid(selection, half))
    plan = plan[:a.quick] if a.quick else plan
    print("validation: %d questions, %d batches" % (sum(int(p[2].sum()) for p in plan), len(plan)), flush=True)
    step, used, best, history = 0, 0.0, None, []

    def state():
        return dict(net=net.state_dict(), avg=avg.state_dict(), opt=opt.state_dict(), sc=scaler.state_dict())

    def put(c):
        net.load_state_dict(c["net"])
        avg.load_state_dict(c["avg"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["sc"])

    def keep():
        save(part, dict(state(), gen=gen.get_state(), step=step, used=used, best=best, hist=history,
                        guard=guard.state(), sig=signature))

    def keep_best(e):
        save(a.run / (a.name + ".pt"), dict(model=avg.state_dict(), args=net.args, step=step, eval=e))

    if part.exists():
        c = torch.load(part, map_location=dev, weights_only=True)
        if c["sig"] != signature:
            raise SystemExit(f"{part.name} was written with other games, settings or programs: choose another --name")
        put(c)
        gen.set_state(c["gen"].cpu())
        step, used, best, history = c["step"], c["used"], c["best"], c["hist"]
        guard.load(c["guard"])
        guard.snaps = [(step, to_cpu(state()))]
        print("resuming at step %d after %.1f minutes" % (step, used / 60), flush=True)
    elif first:
        e = validate(avg, selection, plan, dev, amp)
        history.append([0, 0.0, e])
        best = (e[0] + e[2], 0, e)
        keep_best(e)
        print("  validation at the start: " + LOSSES % tuple(e), flush=True)

    batches = feeder(store, a.B, a.seed * 1000 + step)
    total, finite, tries = torch.zeros(5, device=dev), torch.zeros((), device=dev), 0
    mark = tick = time.time()
    paused = False
    while True:
        gone = used + time.time() - mark
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, gone / (a.minutes * 60))))
        lr = a.lr * guard.cap * min(1.0, (step + 1) / a.warm) * (0.02 + 0.98 * cosine)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.acc):
            x = go(batches.get(timeout=600), dev)
            x = F.swap(x, torch.rand((len(x["s"]), 3), device=dev, generator=gen).argsort(1))
            te, ok = Q.choose(x, a.M, gen)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                p, z, m = ask(net, x, te, ok, dev)
            loss, v = loss_fn(p, z, m)
            scaler.scale(loss / a.acc).backward()
            good = torch.isfinite(v).all()  # the scaler skips a step without finite gradients by itself
            total += torch.where(good, v, 0.0)
            finite += good
            tries += 1
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        w = min(0.9995, step / (step + 20))
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - w)
        if step % guard.block == 0:
            scale = scaler.get_scale() if amp else None
            losses = (total / finite.clamp(min=1)).tolist()
            print("step %d, %.1f minutes, losses %s, learning rate %.2e, scaler %g"
                  % (step, gone / 60, [round(k, 4) for k in losses], lr, scale or 0), flush=True)
            why = guard.sick(step, losses[0] + losses[2], scale, float(finite) / tries)
            total.zero_()
            finite.zero_()
            tries = 0
            if why:
                s, c = guard.back(step)
                put(c)
                print("  guard at step %d: %s; back to step %d, learning-rate ceiling %.2e (return %d)"
                      % (step, why, s, a.lr * guard.cap, guard.times), flush=True)
                step = s
                continue
            guard.keep(step, state)
        end = gone >= a.minutes * 60 or bool(a.steps) and step >= a.steps
        paused = not end and step % 50 == 0 and (pause.exists() or stop_at is not None and time.time() >= stop_at)
        if end or time.time() - tick > a.every * 60:
            used += time.time() - mark
            e = validate(avg, selection, plan, dev, amp)
            history.append([step, round(used / 60, 1), e])
            score = e[0] + e[2]
            print("  validation at step %d (%.1f minutes): " % (step, used / 60) + LOSSES % tuple(e), flush=True)
            if best is not None and score > best[0] + 0.02 and guard.snaps and not end:
                s, c = guard.back(step)
                put(c)
                print("  guard: validation %.3f worse than the best; back to step %d, learning-rate ceiling %.2e"
                      % (score - best[0], s, a.lr * guard.cap), flush=True)
                step = s
                tick = mark = time.time()
                continue
            if best is None or score < best[0]:
                best = (score, step, e)
                keep_best(e)
            keep()
            tick = mark = time.time()
        elif paused:
            used += time.time() - mark
            mark = time.time()
            keep()
        if end or paused:
            break
    if paused:
        print("stopped at step %d after %.1f of %.0f minutes" % (step, used / 60, a.minutes))
        print("TRAIN PAUSED")
        return 0
    summary = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    summary.update(steps_done=step, best_step=best[1], best=best[2], history=history,
                   games=int(len(np.unique(store.K["gid"]))), hands=int(store.n), moments=int(store.moment.sum()),
                   guard=guard.state())
    (a.run / (a.name + ".json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("best at step %d: %s" % (best[1], best[2]))
    print("TRAIN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
