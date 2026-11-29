"""Run manifests: what is needed to reproduce a pixel-agent run bit for bit, and a verifier.

A manifest is JSON::

    {"version": 1, "game": "platino", "rom_sha256": "...", "backend": "desmume", "seed": 0,
     "agent_version": "pixel-agent-0.1", "start": "power_on",
     "log": [["p", 8, 8, 8], ["w", 60], ...],
     "checkpoints": [{"frame": 600, "frame_hash": "<sha1 of the observation>"}, ...]}

``verify(manifest)`` checks the ROM digest, replays the log from power-on in a fresh ``PixelEnv`` and
compares every checkpoint hash. Checkpoints must lie on log-entry boundaries (that is where an agent
can observe), which ``checkpoint(env)`` guarantees when called between actions.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ares_u.gal.games import game
from ares_u.pixel.env import LogEntry, PixelEnv, rom_sha256

MANIFEST_VERSION = 1


def checkpoint(env: PixelEnv) -> dict[str, Any]:
    """``{"frame", "frame_hash"}`` of the env right now (call between actions)."""
    return {"frame": env.frame_count, "frame_hash": env.frame_hash()}


def new_manifest(game_key: str, rom_digest: str, log: Iterable[Sequence[Any]], *, seed: int = 0,
                 agent_version: str = "", backend: str = "", checkpoints: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Pure constructor (no ROM access): every field of the manifest spelled out."""
    return {"version": MANIFEST_VERSION, "game": game_key, "rom_sha256": rom_digest, "backend": backend,
            "seed": int(seed), "agent_version": agent_version, "start": "power_on",
            "log": [list(entry) for entry in log],
            "checkpoints": [{"frame": int(c["frame"]), "frame_hash": str(c["frame_hash"])} for c in checkpoints]}


def manifest_from_env(env: PixelEnv, agent_version: str, checkpoints: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Manifest of a run that started at ``power_on`` (``ValueError`` if a savestate was loaded since)."""
    if not env.replayable:
        raise ValueError("this run loaded a savestate: its log does not define it; replay a log from power_on instead")
    cps = list(checkpoints) or [checkpoint(env)]
    return new_manifest(env.game_key, rom_sha256(env.spec), env.log, seed=env.seed, agent_version=agent_version,
                        backend=env.backend, checkpoints=cps)


def checkpoints_for(game_key: str, log: Sequence[Sequence[Any]], every: int, *, backend: str | None = None) -> list[dict[str, Any]]:
    """Replay ``log`` and take a checkpoint at the first entry boundary at or after every ``every`` frames
    (plus the final one): turns a bare log into a verifiable manifest body."""
    out: list[dict[str, Any]] = []
    env = PixelEnv(game_key, nds_backend=backend)
    try:
        next_at = every
        for index, entry in enumerate(log):
            env.apply(entry)
            if env.frame_count >= next_at or index == len(log) - 1:
                out.append(checkpoint(env))
                next_at = env.frame_count + every
    finally:
        env.close()
    return out


def save_manifest(manifest: Mapping[str, Any], path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    return target


def load_manifest(path: Path | str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported manifest version {data.get('version')!r}")
    data["log"] = [tuple(entry) for entry in data["log"]]
    return data


def mismatches(manifest: Mapping[str, Any]) -> list[str]:
    """Human-readable reasons why the manifest does not reproduce (empty list = verified)."""
    if manifest.get("start") != "power_on":
        return [f"start {manifest.get('start')!r} is not replayable from power_on"]
    log: list[LogEntry] = [tuple(entry) for entry in manifest["log"]]
    if any(entry[0] == "L" for entry in log):
        return ["log contains a savestate load"]
    key = str(manifest["game"])
    digest = rom_sha256(game(key))
    if digest != manifest["rom_sha256"]:
        return [f"ROM sha256 differs: manifest {manifest['rom_sha256'][:12]}, local {digest[:12]}"]
    expected = {int(c["frame"]): str(c["frame_hash"]) for c in manifest["checkpoints"]}
    env = PixelEnv(key, nds_backend=str(manifest.get("backend") or "") or None, seed=int(manifest.get("seed", 0)))
    try:
        seen = env.run_to(log, expected)
    finally:
        env.close()
    problems = []
    for frame, want in sorted(expected.items()):
        got = seen.get(frame)
        if got is None:
            problems.append(f"frame {frame}: never reached on an entry boundary")
        elif got != want:
            problems.append(f"frame {frame}: hash {got[:12]} != {want[:12]}")
    return problems


def verify(manifest: Mapping[str, Any]) -> bool:
    """Replay the manifest from power-on and compare every checkpoint hash."""
    return not mismatches(manifest)
