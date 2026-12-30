"""State-based ACT-style policy for the SO-101 pick-and-place (a frozen learned policy that
emits action chunks, as in the Day 1 architecture).

* Demonstrations come from the scripted expert on the healthy simulated arm.
* Observation (state, not images): joint positions and velocities, gripper-site position,
  cube position and yaw, drop target. This replaces ACT's cameras with privileged state, so
  it tests SHAPE under a learned chunking policy without a rendering domain gap.
* Output: the next K joint targets relative to the current joint positions, predicted by a
  small transformer from one observation token plus K learned query tokens, trained with L1
  loss (as in ACT). At run time a chunk is predicted every N_EXEC ticks.

  python scripts/act_policy.py collect --episodes 600
  python scripts/act_policy.py train --steps 8000
  # health-conditioned variant: demos recorded with SHAPE in the loop on degraded arms
  python scripts/act_policy.py collect-shape --episodes 600
  python scripts/act_policy.py train --steps 8000 --data results/act/demos_shape.npz \
      --out models/act_state/act_state_health.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_task import (BASE_XY, CUBE_REST_Z, DEFAULT_TARGET, HOME, DLSIK, Robot, ScriptedExpert,  # noqa: E402
                        build_model, sample_cube_xy)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "external/so101-policy-lab/public/models/so101/SO101.xml"
DATA = ROOT / "results/act/demos.npz"
CKPT = ROOT / "models/act_state/act_state.pkl"
K, N_EXEC, TICK_STEPS = 20, 10, 7
WIDE_X, WIDE_Y = (0.50, 0.55), (-0.45, -0.17)


def layout(task, ep):
    """Cube xy, drop xy and IK mode, matching shape_benchmark.task_layout for standard/wide."""
    if task == "standard":
        return sample_cube_xy(ep), DEFAULT_TARGET[:2], False
    g = np.random.default_rng(500 + ep)
    cube = (g.uniform(*WIDE_X), g.uniform(*WIDE_Y))
    return cube, (g.uniform(*WIDE_X), -0.42 if cube[1] > -0.31 else -0.19), True


def observation(d, r, drop_xy, capability=None):
    """State observation; with capability (SHAPE's per-joint health, 6 values) appended for a
    health-conditioned policy."""
    q, v = d.qpos[r.qid], d.qvel[r.vid]
    c, s = r.cube_pos(d), r.site_pos(d)
    yaw = r.cube_yaw(d)
    parts = [q, v, s, c, [np.sin(4 * yaw), np.cos(4 * yaw)], np.asarray(drop_xy, float)]
    if capability is not None:
        parts.append(np.asarray(capability, float))
    return np.concatenate(parts).astype(np.float32)


def _collect_one(args):
    ep, task = args
    m = build_model(DEFAULT_MODEL)
    d = mujoco.MjData(m)
    r = Robot(m)
    cube, drop, yaw_free = layout(task, ep)
    m.body_pos[r.target][:2] = drop
    d.qpos[r.qid] = HOME
    d.ctrl[r.act] = HOME
    r.place_cube(d, *cube)
    mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    ex = ScriptedExpert(r, DLSIK(m, r), d, TICK_STEPS * m.opt.timestep, yaw_free=yaw_free)
    obs, acts = [], []
    for _ in ex.episode(drop):
        o = observation(d, r, drop)
        a = ex.command()
        obs.append(o)
        acts.append(a.astype(np.float32))
        d.ctrl[r.act] = a
        for _ in range(TICK_STEPS):
            mujoco.mj_step(m, d)
    return np.array(obs), np.array(acts), bool(ex.metrics["success"])


SHAPE_DEMO_CONDITIONS = ["clean", "pan_force", "pan_fricdamp", "lift_force", "lift_fricdamp", "elbow_force",
                         "elbow_fricdamp", "wflex_force", "wflex_fricdamp", "wroll_force", "wroll_fricdamp",
                         "lift+elbow_force", "pan+lift_fricdamp", "elbow+wflex_combined", "global_wear", "combined"]


def _collect_shape_one(args):
    """Expert + SHAPE (aware mode) on a degraded arm; records obs + SHAPE health + executed command."""
    ep, task, cond, config = args
    from shape_benchmark import run_episode
    rec = []

    def hook(m, d, r, raw, cmd, status, monitor, fault_on, t, allowance=None):
        drop = d.xpos[r.target][:2].copy()
        # observation BEFORE this tick's physics is what the policy would have seen; the hook
        # runs after physics, so store the post-tick obs and shift by one when building pairs
        rec.append((observation(d, r, drop, monitor.capability), cmd.astype(np.float32)))

    res = run_episode((str(DEFAULT_MODEL), config, cond, "aware", ep, False, {"on_tick": hook}, task))
    if not res["success"] or res["aborted_by_fallback"] or len(rec) < 3:
        return None
    obs = np.array([o for o, _ in rec[:-1]])
    acts = np.array([a for _, a in rec[1:]])
    return obs, acts


def collect_shape(episodes, workers, config):
    rng = np.random.default_rng(7)
    jobs = [(20000 + e, ("standard", "wide")[e % 2], SHAPE_DEMO_CONDITIONS[rng.integers(len(SHAPE_DEMO_CONDITIONS))], config)
            for e in range(episodes)]
    with ProcessPoolExecutor(workers) as pool:
        eps = [x for x in pool.map(_collect_shape_one, jobs, chunksize=2) if x is not None]
    O, Y = [], []
    for obs, acts in eps:
        pad = np.concatenate([acts, np.repeat(acts[-1:], K, 0)])
        for t in range(len(obs)):
            O.append(obs[t])
            Y.append(pad[t:t + K] - obs[t][:6])
    out = DATA.with_name("demos_shape.npz")
    np.savez_compressed(out, obs=np.array(O, np.float32), act=np.array(Y, np.float32))
    print(f"kept {len(eps)}/{len(jobs)} SHAPE-in-the-loop demos -> {len(O)} samples -> {out}")


def collect(episodes, workers):
    jobs = [(e + 10000, t) for e in range(episodes) for t in ("standard", "wide")][:episodes]
    with ProcessPoolExecutor(workers) as pool:
        eps = [x for x in pool.map(_collect_one, jobs, chunksize=4) if x[2]]   # successful demos only
    O, Y = [], []
    for obs, acts, _ in eps:
        T = len(obs)
        pad = np.concatenate([acts, np.repeat(acts[-1:], K, 0)])               # hold the last action
        for t in range(T):
            O.append(obs[t])
            Y.append(pad[t:t + K] - obs[t][:6])                                  # relative to current q
    O, Y = np.array(O, np.float32), np.array(Y, np.float32)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, obs=O, act=Y)
    print(f"kept {len(eps)}/{len(jobs)} successful demos -> {len(O)} samples -> {DATA}")


# ---------------------------------------------------------------- model (JAX / Flax)
def _model(d=96, layers=3):
    import flax.linen as nn
    import jax.numpy as jnp

    class Block(nn.Module):
        d: int

        @nn.compact
        def __call__(self, x):
            h = nn.LayerNorm()(x)
            x = x + nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=self.d)(h, h)
            h = nn.LayerNorm()(x)
            return x + nn.Dense(self.d)(nn.gelu(nn.Dense(4 * self.d)(h)))

    class ChunkTransformer(nn.Module):
        d: int = 128
        layers: int = 4

        @nn.compact
        def __call__(self, obs):                         # obs (B, obs_dim), normalised
            tok = nn.Dense(self.d)(obs)[:, None, :]      # observation token
            q = self.param("queries", nn.initializers.normal(0.02), (K, self.d))
            x = jnp.concatenate([tok, jnp.broadcast_to(q, (obs.shape[0], K, self.d)) + tok], axis=1)
            for _ in range(self.layers):
                x = Block(self.d)(x)
            return nn.Dense(6)(nn.LayerNorm()(x[:, 1:]))  # (B, K, 6), normalised actions

    return ChunkTransformer(d=d, layers=layers)


def train(steps, batch, lr, seed=0, d=96, layers=3, data=None, out=None):
    import jax
    import jax.numpy as jnp
    import optax

    if data is None:
        z = np.load(DATA)
        O, Y = z["obs"], z["act"]
    else:   # health-conditioned: healthy demos (capability = 1) + SHAPE-in-the-loop degraded demos
        z0, z1 = np.load(DATA), np.load(data)
        O0 = np.concatenate([z0["obs"], np.ones((len(z0["obs"]), 6), np.float32)], axis=1)
        O, Y = np.concatenate([O0, z1["obs"]]), np.concatenate([z0["act"], z1["act"]])
    stats = {"o_mu": O.mean(0), "o_sd": O.std(0) + 1e-3, "a_mu": Y.mean((0, 1)), "a_sd": Y.std((0, 1)) + 1e-3}
    On = (O - stats["o_mu"]) / stats["o_sd"]
    Yn = (Y - stats["a_mu"]) / stats["a_sd"]
    n_val = len(On) // 20
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(On))
    va, tr = idx[:n_val], idx[n_val:]
    model = _model(d, layers)
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, On.shape[1])))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, 500, steps, lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    state = opt.init(params)

    @jax.jit
    def step(params, state, o, y):
        def loss_fn(p):
            return jnp.mean(jnp.abs(model.apply(p, o) - y))
        loss, g = jax.value_and_grad(loss_fn)(params)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, loss

    val_loss = jax.jit(lambda p, o, y: jnp.mean(jnp.abs(model.apply(p, o) - y)))
    t0 = time.time()
    for i in range(1, steps + 1):
        b = rng.choice(tr, batch)
        params, state, loss = step(params, state, On[b], Yn[b])
        if i % 2000 == 0 or i == steps:
            vl = float(np.mean([val_loss(params, On[va[j:j + 2048]], Yn[va[j:j + 2048]]) for j in range(0, len(va), 2048)]))
            print(f"step {i:6d} train L1 {float(loss):.4f} val L1 {vl:.4f} ({time.time() - t0:.0f} s)", flush=True)
    out = Path(out) if out else CKPT
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"params": jax.device_get(params), "stats": stats, "K": K, "N_EXEC": N_EXEC, "d": d, "layers": layers,
                     "conditioned": data is not None}, f)
    print(f"saved {out}")


class ActPolicy:
    """Frozen policy: obs -> chunk (K, 6) of absolute joint targets."""

    def __init__(self, path=CKPT):
        import jax
        with open(path, "rb") as f:
            ck = pickle.load(f)
        self.params, self.s = ck["params"], ck["stats"]
        self.conditioned = ck.get("conditioned", False)
        self.model = _model(ck.get("d", 96), ck.get("layers", 3))
        self._f = jax.jit(lambda p, o: self.model.apply(p, o))

    def chunk(self, obs):
        on = ((obs - self.s["o_mu"]) / self.s["o_sd"])[None]
        rel = np.asarray(self._f(self.params, on))[0] * self.s["a_sd"] + self.s["a_mu"]
        return rel + obs[:6]


class ActExpert:
    """Drop-in replacement for ScriptedExpert inside shape_benchmark.run_episode.

    episode() yields once per policy tick for a fixed horizon; command() returns the current
    chunk element. The current chunk (and its remaining future) is exposed as `pending_chunk`
    so the predictive filter can check it before execution.
    """

    def __init__(self, policy: ActPolicy, robot, data, drop_xy, horizon_s=14.0, dt=0.035, n_exec=N_EXEC):
        self.p, self.r, self.d, self.drop = policy, robot, data, np.asarray(drop_xy, float)
        self.n_ticks = int(horizon_s / dt)
        self.n_exec = n_exec
        self.chunk_i = 0
        self.pending_chunk = None
        self.log, self.metrics, self.strategy, self.health = [], None, {}, None
        self.cube_z0 = None
        self.max_cube_z = 0.0
        self.chunks_requested = 0
        self.exec_len = n_exec       # ticks to execute from the current chunk (the predictive filter may stretch it)
        self.new_chunk = False

    def replan(self):
        cap = None
        if self.p.conditioned:
            cap = np.ones(6) if self.health is None else self.health()
        self.pending_chunk = self.p.chunk(observation(self.d, self.r, self.drop, cap))
        self.chunk_i = 0
        self.exec_len = self.n_exec
        self.chunks_requested += 1
        self.new_chunk = True

    def command(self):
        return self.pending_chunk[min(self.chunk_i, len(self.pending_chunk) - 1)].astype(float)

    def episode(self, drop_xy=None):
        self.cube_z0 = self.r.cube_pos(self.d)[2]
        for t in range(self.n_ticks):
            if self.pending_chunk is None or self.chunk_i >= self.exec_len:
                self.replan()
            yield
            self.chunk_i += 1
            self.max_cube_z = max(self.max_cube_z, self.r.cube_pos(self.d)[2])
        fc = self.r.cube_pos(self.d)
        lifted = self.max_cube_z > self.cube_z0 + 0.03
        placed = bool(np.hypot(*(fc[:2] - self.drop)) < 0.06 and fc[2] < self.cube_z0 + 0.02)
        sane = bool(np.all(np.isfinite(self.d.qpos[self.r.qid])))
        self.metrics = dict(both_jaws=lifted, lifted=bool(lifted), held=bool(lifted), placed=placed, qpos_sane=sane,
                            success=bool(lifted and placed and sane),
                            place_error_m=float(np.hypot(*(fc[:2] - self.drop))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--episodes", type=int, default=600); c.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("train"); t.add_argument("--steps", type=int, default=8000); t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--data", type=Path, help="extra SHAPE-in-the-loop demos -> health-conditioned policy")
    t.add_argument("--out", type=Path)
    cs = sub.add_parser("collect-shape"); cs.add_argument("--episodes", type=int, default=600)
    cs.add_argument("--workers", type=int, default=2)
    cs.add_argument("--config", default=str(ROOT / "configs/safety_limits_calibrated.yaml"))
    a = p.parse_args()
    if a.cmd == "collect":
        collect(a.episodes, a.workers)
    elif a.cmd == "train":
        train(a.steps, a.batch, a.lr, data=a.data, out=a.out)
    elif a.cmd == "collect-shape":
        collect_shape(a.episodes, a.workers, a.config)


if __name__ == "__main__":
    main()
