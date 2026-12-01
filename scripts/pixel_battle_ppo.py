"""Fine-tune the E4 pixel PPO policy (CNN) to FIGHT, from pixels only, on battle checkpoints of some games, and keep
other checkpoints (other games, other consoles) as a held-out test.

Transfer learning + deep RL: the network starts from E4 (trained to explore on Rojo -> Cristal -> Esmeralda -> Platino
-> Negro) and is fine-tuned with PPO on a pixel-only battle reward:
    +3 x drop of the TOP HP gauge (the opponent's in every generation)
    -1.5 x drop of the BOTTOM gauge (the player's)
    +2 when the top gauge reaches empty (the opponent faints)
    -0.002 per step (time)
The RAM is never read here (the T3 referee scores the evaluation afterwards).

    .venv/Scripts/python.exe scripts/pixel_battle_ppo.py --minutes 60 --envs 10
    .venv/Scripts/python.exe scripts/pixel_battle_dashboard.py     # live view (curves + what worker 0 sees)

Train checkpoints: rojo_A rojo_B cristal_A cristal_B firered_A firered_B. Held out: emerald_A platino_A negro_B.
Outputs in artifacts/pixel/battle_ppo/: metrics.jsonl (one row per update), live.png (worker 0's screen),
policy_uXXXX.pt snapshots and final.pt.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_CPS = ("rojo_A", "rojo_B", "cristal_A", "cristal_B", "firered_A", "firered_B")
HELD_OUT = ("emerald_A", "platino_A", "negro_B")
OUT = ROOT / "artifacts" / "pixel" / "battle_ppo"
INIT = ROOT / "artifacts" / "ares_u" / "e4" / "finetune" / "seed0" / "stage4_negro" / "final.pt"
EP_STEPS = 256
ACTIONS = ("NOOP", "UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT")


def worker(rank: int, seed: int, conn: Any, train_cps: tuple[str, ...] = TRAIN_CPS, out: Path = OUT) -> None:
    from ares_u.nav.env import FramePreprocessor
    from ares_u.pixel.agent import perceive
    from scripts.pixel_t3 import start

    rng = np.random.default_rng(seed * 1000 + rank)
    pre = FramePreprocessor(84, 84)
    env: Any = None
    stack: list[Any] = []
    foe = own = None
    steps = 0
    ep_ret = ep_dmg = 0.0
    ep_wins = 0

    def gray(rgb: Any) -> Any:
        if rgb.shape[0] > 300:
            rgb = rgb[:192]
        packed = (rgb[..., 0].astype(np.uint32) | (rgb[..., 1].astype(np.uint32) << 8)
                  | (rgb[..., 2].astype(np.uint32) << 16))
        return pre(packed)

    def reset() -> Any:
        nonlocal env, stack, foe, own, steps, ep_ret, ep_dmg, ep_wins
        if env is not None:
            try:
                env.close()
            except PermissionError:
                pass
        cp = train_cps[int(rng.integers(len(train_cps)))]
        env, _ = start(cp, int(rng.integers(1 << 30)))
        env.wait(int(rng.integers(0, 30)))  # desynchronise the workers
        g = gray(env.observe())
        stack = [g] * 4
        foe = own = None
        steps, ep_ret, ep_dmg, ep_wins = 0, 0.0, 0.0, 0
        return np.stack(stack)

    obs = reset()
    conn.send(obs)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        a = int(msg)
        name = ACTIONS[a]
        if name == "NOOP":
            env.wait(24)
        else:
            env.press(frozenset({name}), 6, 18)
        rgb = env.observe()
        bars = perceive(rgb).bars
        r = 0.0
        if len(bars) >= 2:
            f, o = bars[0], bars[-1]
            if foe is not None and f < foe - 0.02:
                r += 3.0 * (foe - f)
                ep_dmg += foe - f
                if f <= 0.02:
                    r += 2.0
                    ep_wins += 1
            if own is not None and o < own - 0.02:
                r -= 3.0 * (own - o)
                if o <= 0.02:
                    r -= 2.0
            foe, own = f, o
        stack = stack[1:] + [gray(rgb)]
        steps += 1
        ep_ret += r
        done = steps >= EP_STEPS
        info: dict[str, Any] = {}
        if done:
            info = {"ret": ep_ret, "dmg": ep_dmg, "wins": ep_wins, "final_obs": np.stack(stack)}
            if rank == 0:
                try:
                    from PIL import Image

                    Image.fromarray(rgb).save(out / "live_tmp.png")
                    (out / "live_tmp.png").replace(out / "live.png")
                except OSError:
                    pass
            nxt = reset()
        else:
            nxt = np.stack(stack)
            if rank == 0 and steps % 16 == 0:
                try:
                    from PIL import Image

                    Image.fromarray(rgb).save(out / "live_tmp.png")
                    (out / "live_tmp.png").replace(out / "live.png")
                except OSError:
                    pass
        conn.send((nxt, r, done, info))


def main(argv: list[str] | None = None) -> int:
    global OUT
    import torch

    import copy

    from ares_u.nav.env import NavConfig
    from ares_u.nav.train import load_policy, make_optimizer, resolve_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto = DirectML GPU if available, else cpu")
    ap.add_argument("--init", default=str(INIT))
    ap.add_argument("--train-cps", nargs="+", default=list(TRAIN_CPS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    actor = load_policy(Path(args.init), NavConfig("emerald")).eval()  # plays on the CPU next to the emulators
    model = copy.deepcopy(actor).to(device).train()  # learns on the GPU (DirectML) when available
    opt = make_optimizer(list(model.parameters()), args.lr)
    print(f"learner device: {device}", flush=True)

    def logp_ent(logits: Any, actions: Any) -> tuple[Any, Any]:
        lp = torch.log_softmax(logits, dim=-1)
        return lp.gather(1, actions[:, None])[:, 0], -(lp.exp() * lp).sum(-1)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for rank in range(args.envs):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker, args=(rank, args.seed, b, tuple(args.train_cps), OUT), daemon=True)
        p.start()
        pipes.append(a)
        procs.append(p)
    obs = np.stack([c.recv() for c in pipes])
    (OUT / "config.json").write_text(json.dumps({**vars(args), "train": args.train_cps,
                                                 "held_out": HELD_OUT, "ep_steps": EP_STEPS}), encoding="utf-8")
    metrics = OUT / "metrics.jsonl"
    metrics.write_text("", encoding="utf-8")
    t0, update, total = time.time(), 0, 0
    gamma, lam, clip = 0.99, 0.95, 0.2  # defined before the rollout (used by the truncation bootstrap)
    recent: list[dict[str, float]] = []
    while time.time() - t0 < args.minutes * 60:
        T, N = args.rollout, args.envs
        b_obs = np.zeros((T, N, 4, 84, 84), dtype=np.uint8)
        b_act = np.zeros((T, N), dtype=np.int64)
        b_logp = np.zeros((T, N), dtype=np.float32)
        b_val = np.zeros((T + 1, N), dtype=np.float32)
        b_rew = np.zeros((T, N), dtype=np.float32)
        b_done = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            x = torch.from_numpy(obs).float().div_(255.0)
            with torch.no_grad():
                logits, values = actor(x)
                act = torch.multinomial(torch.softmax(logits, -1), 1)[:, 0]
                lp, _ = logp_ent(logits, act)
            b_obs[t], b_act[t] = obs, act.numpy()
            b_logp[t], b_val[t] = lp.numpy(), values[:, 0].numpy()
            for c, a in zip(pipes, act.tolist()):
                c.send(a)
            outs = [c.recv() for c in pipes]
            obs = np.stack([o[0] for o in outs])
            b_rew[t] = [o[1] for o in outs]
            b_done[t] = [float(o[2]) for o in outs]
            for i, o in enumerate(outs):
                if o[3]:
                    # the step limit is a truncation, not the end of the game: bootstrap V(final observation)
                    with torch.no_grad():
                        vfin = actor(torch.from_numpy(o[3]["final_obs"][None]).float().div_(255.0))[1][0, 0].item()
                    b_rew[t, i] += gamma * vfin
                    recent.append({k: v for k, v in o[3].items() if k != "final_obs"})
        with torch.no_grad():
            b_val[T] = actor(torch.from_numpy(obs).float().div_(255.0))[1][:, 0].numpy()
        adv = np.zeros((T, N), dtype=np.float32)
        last = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + gamma * b_val[t + 1] * nonterm - b_val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + b_val[:T]
        flat = lambda a: a.reshape((T * N,) + a.shape[2:])  # noqa: E731
        f_obs, f_act, f_logp, f_adv, f_ret = flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        idx = np.arange(T * N)
        for _ in range(3):
            np.random.shuffle(idx)
            for s in range(0, T * N, 256):
                mb = idx[s:s + 256]
                x = torch.from_numpy(f_obs[mb]).to(device).float().div_(255.0)
                logits, values = model(x)
                logp, ent = logp_ent(logits, torch.from_numpy(f_act[mb]).to(device))
                ratio = torch.exp(logp - torch.from_numpy(f_logp[mb]).to(device))
                a_t = torch.from_numpy(f_adv[mb]).to(device)
                pg = -torch.min(ratio * a_t, torch.clamp(ratio, 1 - clip, 1 + clip) * a_t).mean()
                vl = 0.5 * ((values[:, 0] - torch.from_numpy(f_ret[mb]).to(device)) ** 2).mean()
                loss = pg + vl - 0.01 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        actor.load_state_dict({k: v.detach().to("cpu") for k, v in model.state_dict().items()})
        update += 1
        total += T * N
        eps = recent[-40:]
        row = {"update": update, "steps": total, "minutes": round((time.time() - t0) / 60, 2),
               "reward_per_step": float(b_rew.mean()), "episodes": len(recent),
               "ep_return": float(np.mean([e["ret"] for e in eps])) if eps else None,
               "ep_damage": float(np.mean([e["dmg"] for e in eps])) if eps else None,
               "ep_wins": float(np.mean([e["wins"] for e in eps])) if eps else None,
               "a_share": float((b_act == 5).mean())}
        with metrics.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if update % 10 == 0:
            torch.save({"model": actor.state_dict()}, OUT / f"policy_u{update:04d}.pt")
    torch.save({"model": actor.state_dict()}, OUT / "final.pt")
    for c in pipes:
        c.send(None)
    for p in procs:
        p.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
