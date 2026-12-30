"""LLM supervisor for SHAPE: event-triggered reasoning over hardware health.

The LLM never sits in the control loop (the gate decides every 35 ms in ~0.1 ms; an LLM takes
seconds). SHAPE calls it on events (a new joint alarm, a large health drop, a hot joint, a failed
grasp, a predicted end of life, a safe stop) with a compact JSON brief. The model answers with one
action from a fixed menu. SHAPE validates the action and applies it only after the model's real
response time, converted to simulation ticks; meanwhile the gate keeps the arm safe. The model can
only make things more conservative or pick a pre-approved strategy; it can never raise a limit.

Backends
  OpenAICompatible  any chat-completions endpoint: Kimi K3, Qwen4-Max, or a local Qwen4 server
                    (e.g. llama.cpp / vLLM). Configure with env vars:
                      SHAPE_LLM_BASE_URL   e.g. https://api.moonshot.ai/v1  or  http://localhost:8080/v1
                      SHAPE_LLM_API_KEY    (not needed for a local server)
                      SHAPE_LLM_MODEL      e.g. kimi-k3, qwen4-max, qwen4-35b-a3b
  RuleBased         deterministic reasoner with the same menu: the baseline, the fallback when the
                    endpoint fails or times out, and what the offline benchmark uses.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

JOINT_NAMES = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
CHANNEL_MEANING = {"effort": "motor cannot deliver commanded torque (torque loss / weak motor)",
                   "passive": "extra viscous damping (lubrication / bearing drag)",
                   "torque": "extra resistance incl. Coulomb friction (bearing wear / binding)"}
SAFE_DROPS = {"near_left": (0.50, -0.20), "near_right": (0.50, -0.40)}   # pre-approved, low-reach drop spots

ACTIONS = {
    "continue": "No change.",
    "set_speed_scale": "Lower the overall speed limit. args: {\"scale\": 0.25..1.0}. Can only lower.",
    "grasp_strategy": "Switch the grasp. args: {\"name\": \"preshape\"} closes the jaws to just wider than "
                      "the cube before descending (helps a slow or weak gripper; hurts a healthy one) or "
                      "{\"name\": \"standard\"}.",
    "cooldown": "Hold still to let hot servos cool. args: {\"seconds\": 1..30}.",
    "relocate_drop": "Place the cube at a pre-approved spot nearer the base (less reach, less shoulder "
                     "torque). args: {\"spot\": \"near_left\" | \"near_right\"}. Counts as a modified task.",
    "safe_stop": "Stop and hold; a human must intervene. args: {\"reason\": str}.",
    "report": "Maintenance note for the operator, no effect on control. args: {\"text\": str}.",
}

SYSTEM_PROMPT = (
    "You are the supervisory reasoner of SHAPE, a safety layer on an SO-101 robot arm doing "
    "pick-and-place. A deterministic gate already enforces joint speed and torque limits from live "
    "health estimates; you cannot loosen them. You are called when something changes. Read the brief, "
    "decide what the arm should do next, and reply with ONLY a JSON object: "
    "{\"action\": <one of the allowed actions>, \"args\": {...}, \"reason\": \"<one sentence>\", "
    "\"report\": \"<optional short maintenance note>\"}. Prefer the least disruptive action that keeps "
    "the arm safe and the task likely to succeed. Allowed actions:\n"
    + "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items())
)


@dataclass
class Decision:
    action: str
    args: dict
    reason: str = ""
    report: str = ""
    valid: bool = True
    error: str = ""
    latency_s: float = 0.0
    backend: str = ""
    raw: str = ""


def validate(obj) -> Decision:
    """Schema and range checks. Anything else is rejected and treated as 'continue'."""
    if not isinstance(obj, dict) or obj.get("action") not in ACTIONS:
        return Decision("continue", {}, valid=False, error=f"unknown or missing action: {obj!r:.120}")
    a, args = obj["action"], obj.get("args") or {}
    if not isinstance(args, dict):
        return Decision("continue", {}, valid=False, error="args is not an object")
    try:
        if a == "set_speed_scale":
            s = float(args["scale"])
            if not 0.25 <= s <= 1.0:
                raise ValueError(f"scale {s} outside 0.25..1.0")
            args = {"scale": s}
        elif a == "grasp_strategy":
            if args.get("name") not in ("preshape", "standard"):
                raise ValueError(f"unknown grasp {args.get('name')!r}")
        elif a == "cooldown":
            sec = float(args["seconds"])
            if not 1.0 <= sec <= 30.0:
                raise ValueError(f"cooldown {sec}s outside 1..30")
            args = {"seconds": sec}
        elif a == "relocate_drop":
            if args.get("spot") not in SAFE_DROPS:
                raise ValueError(f"spot {args.get('spot')!r} is not pre-approved")
    except (KeyError, TypeError, ValueError) as e:
        return Decision("continue", {}, valid=False, error=str(e))
    return Decision(a, args, str(obj.get("reason", ""))[:300], str(obj.get("report", ""))[:500])


def parse_reply(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class OpenAICompatible:
    name = "llm"

    def __init__(self, base_url=None, api_key=None, model=None, timeout_s=30.0):
        self.base_url = (base_url or os.environ.get("SHAPE_LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("SHAPE_LLM_API_KEY", "")
        self.model = model or os.environ.get("SHAPE_LLM_MODEL", "")
        self.timeout_s = timeout_s
        if not self.base_url or not self.model:
            raise RuntimeError("set SHAPE_LLM_BASE_URL and SHAPE_LLM_MODEL (and SHAPE_LLM_API_KEY for hosted APIs)")
        self.name = f"llm:{self.model}"

    def decide(self, brief: dict) -> Decision:
        body = {"model": self.model, "temperature": 0.0, "max_tokens": 400,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": json.dumps(brief)}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
        dec = validate(parse_reply(text))
        dec.latency_s, dec.backend, dec.raw = time.monotonic() - t0, self.name, text[:2000]
        return dec


class RuleBased:
    """Deterministic reasoner over the same brief and menu (baseline / fallback)."""
    name = "rules"

    def decide(self, brief: dict) -> Decision:
        joints = brief["joints"]
        grip = joints["grip"]
        hot = [n for n, j in joints.items() if j.get("temp_c") is not None and j["temp_c"] >= brief["limits"]["temp_derate_c"]]
        arm_caps = {n: j["health"] for n, j in joints.items() if n != "grip"}
        weakest = min(arm_caps, key=arm_caps.get)
        ev = brief["event"]
        if ev == "safe_stop":
            return Decision("report", {"text": "stopped"}, "safe stop already engaged",
                            report=f"Safe stop: {brief.get('detail', '')}. Inspect {weakest}.")
        if grip["alarm"] and grip["health"] < 0.9 and brief["task"].get("grasp_strategy") != "preshape":
            return Decision("grasp_strategy", {"name": "preshape"},
                            "gripper is degraded; pre-shape so the slow jaw only travels a few mm",
                            report=f"Gripper health {grip['health']:.2f} ({grip['fault_type']}). Service the gripper servo.")
        if hot and brief["task"]["phase"] in ("between_tasks", "grasping"):
            # cool while not holding the cube (holding it keeps the gripper at stall current)
            return Decision("cooldown", {"seconds": 15.0}, f"{', '.join(hot)} above derating temperature; cool before the next grasp",
                            report=f"{', '.join(hot)} running hot; check airflow / duty cycle.")
        if brief.get("rul_cycles") is not None and brief["rul_cycles"] < 5:
            return Decision("report", {"text": "end of life soon"}, "wear trend predicts end of life",
                            report=f"{brief.get('rul_joint')} predicted to reach end of life in ~{brief['rul_cycles']:.0f} cycles.")
        if arm_caps[weakest] <= 0.3 and joints[weakest]["fault_type"] == "torque loss" and weakest in ("lift", "elbow") \
                and not brief["task"].get("drop_relocated") and brief["task"]["phase"] == "grasping":
            return Decision("relocate_drop", {"spot": "near_left" if brief["task"]["drop_xy"][1] > -0.3 else "near_right"},
                            f"{weakest} has very little torque left; shorten the reach",
                            report=f"{weakest} torque capability {arm_caps[weakest]:.2f}: replace servo.")
        return Decision("continue", {}, "gate is handling it")


class Supervisor:
    """Builds briefs, calls a backend, applies decisions after their latency (in sim ticks)."""

    def __init__(self, backend, tick_s=0.035, temp_derate=50.0, min_interval_s=1.0, fallback=None):
        self.backend = backend
        self.fallback = fallback or RuleBased()
        self.tick_s, self.temp_derate, self.min_interval_s = tick_s, temp_derate, min_interval_s
        self.pending: list[tuple[int, Decision]] = []
        self.log: list[dict] = []
        self.last_call_t = -1e9
        self.seen_alarm = np.zeros(6, bool)
        self.last_health = np.ones(6)
        self.hot_flagged = np.zeros(6, bool)
        self.state = {"speed_scale": 1.0, "grasp_strategy": "standard", "drop_relocated": False, "stop_reported": False}

    def events(self, t, monitor, temp, regrasps, phase):
        ev = []
        new_alarm = monitor.alarm & ~self.seen_alarm
        if new_alarm.any():
            ev.append(("new_alarm", ",".join(JOINT_NAMES[j] for j in np.flatnonzero(new_alarm))))
        self.seen_alarm |= monitor.alarm
        drop = (self.last_health - monitor.capability) > 0.25
        if drop.any():
            ev.append(("health_drop", ",".join(JOINT_NAMES[j] for j in np.flatnonzero(drop))))
            self.last_health = np.minimum(self.last_health, monitor.capability)
        hot = np.zeros(6, bool) if temp is None else (np.asarray(temp, float) >= self.temp_derate) & ~self.hot_flagged
        if hot.any():
            ev.append(("hot_joint", ",".join(JOINT_NAMES[j] for j in np.flatnonzero(hot))))
            self.hot_flagged |= hot
        if regrasps:
            ev.append(("grasp_failed", f"{regrasps} failed grasp(s)"))
        if monitor.fallback and not self.state.get("stop_reported"):
            ev.append(("safe_stop", str(monitor.fallback_reason)))
            self.state["stop_reported"] = True
        return ev

    def brief(self, event, detail, t, monitor, temp, task):
        joints = {}
        for j, n in enumerate(JOINT_NAMES):
            ratios = {k: float(np.asarray(v)[j]) for k, v in monitor.ratio.items() if k in CHANNEL_MEANING}
            dom = max(ratios, key=ratios.get) if ratios else "effort"
            ftype = {"effort": "torque loss", "passive": "damping", "torque": "friction"}[dom] if monitor.alarm[j] else "none"
            joints[n] = {"health": round(float(monitor.capability[j]), 3), "alarm": bool(monitor.alarm[j]),
                         "fault_type": ftype, "fault_evidence": CHANNEL_MEANING.get(dom) if monitor.alarm[j] else None,
                         "temp_c": None if temp is None else round(float(temp[j]), 1)}
        return {"event": event, "detail": detail, "t_s": round(t, 2), "joints": joints, "task": task,
                "limits": {"temp_derate_c": self.temp_derate, "temp_cutoff_c": 70.0},
                "current_settings": dict(self.state), "rul_cycles": task.get("rul_cycles"), "rul_joint": task.get("rul_joint")}

    def step(self, tick, t, monitor, temp, task, regrasps=0):
        """Call on every tick; returns decisions whose latency has elapsed (to apply now)."""
        due = [d for (k, d) in self.pending if k <= tick]
        self.pending = [(k, d) for (k, d) in self.pending if k > tick]
        evs = self.events(t, monitor, temp, regrasps, task.get("phase"))
        if evs and t - self.last_call_t >= self.min_interval_s:
            self.last_call_t = t
            event, detail = evs[0][0], "; ".join(f"{e}: {x}" for e, x in evs)
            b = self.brief(event, detail, t, monitor, temp, {**task, **self.state})
            t0 = time.monotonic()
            try:
                dec = self.backend.decide(b)
            except Exception as e:          # endpoint down / timeout / bad JSON: fall back, keep going
                dec = self.fallback.decide(b)
                dec.error = f"backend failed ({type(e).__name__}: {e}); used {self.fallback.name}"
                dec.backend = self.fallback.name
            dec.latency_s = dec.latency_s or (time.monotonic() - t0)
            dec.backend = dec.backend or getattr(self.backend, "name", "?")
            apply_at = tick + max(1, int(np.ceil(dec.latency_s / self.tick_s)))
            self.pending.append((apply_at, dec))
            self.log.append({"t_s": round(t, 2), "event": event, "detail": detail, "action": dec.action, "args": dec.args,
                             "valid": dec.valid, "error": dec.error, "reason": dec.reason, "report": dec.report,
                             "latency_s": round(dec.latency_s, 3), "backend": dec.backend, "apply_tick": apply_at})
        for d in due:
            if d.action == "set_speed_scale":
                self.state["speed_scale"] = min(self.state["speed_scale"], d.args["scale"])
            elif d.action == "grasp_strategy":
                self.state["grasp_strategy"] = d.args["name"]
            elif d.action == "relocate_drop":
                self.state["drop_relocated"] = True
        return due
