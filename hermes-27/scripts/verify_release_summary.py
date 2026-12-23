#!/usr/bin/env python3
"""Fail-closed HERMES-27 RELEASE_GATE aggregator.

No server or GPU is touched: validates structured evidence from independent
scripts. Exit 0 means the scoped canary gate has enough fresh evidence, not
that the engine is production-proven. Missing evidence always returns 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any


EXPECTED = {
    "static": {
        "label": "hermes27-static-v1",
        "checks": ("source-invariants", "real-gguf-semantic-preflight",
                   "CLI-invalid-arguments"),
    },
    "deploy": {
        "label": "hermes27-deploy-cpu-v1",
        "checks": ("scratch-build-current-GGUF-parser", "source-gguf-chat-template",
                   "source-tokenizer-Jinja-Unicode", "deployed-gguf-dump-parity"),
    },
    "online": {
        "label": "hermes27-online-v1",
        "checks": ("health", "error-paths", "security", "unicode-and-sse",
                   "stream-cancellation", "concurrency-N1", "concurrency-N2",
                   "concurrency-N4", "concurrency-N8", "steady-vram",
                   "contexts-129-1024-8192"),
    },
    "queue": {
        "label": "hermes27-online-v1",
        "checks": ("queue-backpressure",),
    },
    "llama_tokens": {
        "label": "hermes27-independent-llama-token-v1",
        "checks": ("same-checkpoint-llama-greedy",),
    },
    "eos": {
        "label": "hermes27-eos-v1",
        "checks": ("EOS-and-early-stop",),
    },
    "prefill": {
        "label": "hermes27-prefill-decode-v1",
        "checks": ("prefill-vs-decode-four-prompts",
                   "seeded-prefill-state-and-continuation"),
    },
}

_VRAM_CAP_MIB = 15360
_VRAM_GROWTH_CAP_MIB = 128
_ONLINE_NS = (1, 2, 4, 8)


def _vram_pair(values: Any, source: str) -> tuple[str, str, tuple | None]:
    if values is None:
        return "BLOCKED", f"{source} GPU readings absent", None
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return "FAIL", f"{source} must contain exactly two GPU readings", None
    for gpu, value in enumerate(values):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                value < 0 or value > _VRAM_CAP_MIB or not math.isfinite(value)):
            return "FAIL", f"{source} GPU{gpu} reading invalid or outside 0..{_VRAM_CAP_MIB} MiB", None
    return "PASS", "", tuple(values)


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _memory_growth(metrics0: Any, smi0: Any, metrics: Any, smi: Any,
                   tolerance: Any, cycle: int) -> tuple[str, str]:
    if type(tolerance) is not int or not 0 <= tolerance <= _VRAM_GROWTH_CAP_MIB:
        return "FAIL", f"memory growth tolerance must be an integer in 0..{_VRAM_GROWTH_CAP_MIB} MiB"
    pairs = []
    for source, before, after in (("metrics", metrics0, metrics), ("nvidia-smi", smi0, smi)):
        state, message, before = _vram_pair(before, f"warm baseline {source}")
        if state != "PASS":
            return state, message
        state, message, after = _vram_pair(after, f"cycle {cycle} {source}")
        if state != "PASS":
            return state, message
        pairs.append((source, before, after))
    for source, before, after in pairs:
        for gpu in range(2):
            growth = after[gpu] - before[gpu]
            if growth > tolerance:
                return "FAIL", (f"cycle {cycle} GPU{gpu} {source} growth {growth} MiB "
                                 f"> {tolerance} MiB")
    return "PASS", ""


def _online_memory_detail(detail: Any) -> tuple[str, str]:
    if detail is None:
        return "BLOCKED", "online VRAM detail missing; recapture"
    if not isinstance(detail, dict):
        return "FAIL", "online VRAM detail must be an object"
    required = {"warm_baseline_metrics_mib", "warm_baseline_smi_mib",
                "checkpoints", "growth_tolerance_mib"}
    if required - detail.keys():
        return "BLOCKED", "online VRAM detail incomplete; recapture"
    metrics0 = detail["warm_baseline_metrics_mib"]
    smi0 = detail["warm_baseline_smi_mib"]
    state, message, _ = _vram_pair(metrics0, "warm baseline metrics")
    if state != "PASS":
        return state, message
    state, message, _ = _vram_pair(smi0, "warm baseline nvidia-smi")
    if state != "PASS":
        return state, message
    tolerance = detail["growth_tolerance_mib"]
    if type(tolerance) is not int or not 0 <= tolerance <= _VRAM_GROWTH_CAP_MIB:
        return "FAIL", f"memory growth tolerance must be an integer in 0..{_VRAM_GROWTH_CAP_MIB} MiB"
    checkpoints = detail["checkpoints"]
    if not isinstance(checkpoints, list):
        return "FAIL", "online VRAM checkpoints must be a list"
    if len(checkpoints) < 2:
        return "BLOCKED", "require at least two consecutive idle VRAM cycles"
    for index, checkpoint in enumerate(checkpoints, 1):
        if not isinstance(checkpoint, dict):
            return "FAIL", f"VRAM checkpoint {index} must be an object"
        if {"cycle", "metrics_mib", "smi_mib"} - checkpoint.keys():
            return "BLOCKED", f"VRAM checkpoint {index} incomplete; recapture"
        if type(checkpoint["cycle"]) is not int or checkpoint["cycle"] != index:
            return "FAIL", "VRAM cycles must be numbered contiguously from 1"
        state, message = _memory_growth(metrics0, smi0,
                                        checkpoint["metrics_mib"], checkpoint["smi_mib"],
                                        tolerance, index)
        if state != "PASS":
            return state, message
    return "PASS", f"{len(checkpoints)} consecutive idle cycles; all GPU readings <= {_VRAM_CAP_MIB} MiB"


def _online_detail(name: str, detail: Any) -> tuple[str, str]:
    if name == "steady-vram":
        return _online_memory_detail(detail)
    expected_n = next((n for n in _ONLINE_NS if name == f"concurrency-N{n}"), None)
    if expected_n is None:
        return "PASS", ""
    if detail is None:
        return "BLOCKED", f"{name} detail missing; recapture"
    if not isinstance(detail, dict):
        return "FAIL", f"{name} detail must be an object"
    required = {"N", "repeats", "requests", "p50_latency_seconds",
                "p95_latency_seconds", "deterministic_text_isolation"}
    if required - detail.keys():
        return "BLOCKED", f"{name} detail incomplete; recapture"
    for field in ("N", "repeats", "requests"):
        if type(detail[field]) is not int:
            return "FAIL", f"{name} {field} must be an integer"
    if detail["N"] != expected_n:
        return "FAIL", f"{name} reports N={detail['N']}"
    if detail["repeats"] < 1:
        return "FAIL", f"{name} repeats must be positive"
    if detail["repeats"] < 2:
        return "BLOCKED", f"{name} requires at least two repeats"
    expected_requests = expected_n * detail["repeats"]
    if detail["requests"] < expected_requests:
        return "BLOCKED", f"{name} completed {detail['requests']}/{expected_requests} concurrent requests"
    if detail["requests"] != expected_requests:
        return "FAIL", f"{name} request count does not equal N*repeats"
    if detail["deterministic_text_isolation"] is not True:
        return "FAIL", f"{name} deterministic text/token/finish-reason comparison did not pass"
    latencies = []
    for field in ("p50_latency_seconds", "p95_latency_seconds"):
        value = detail[field]
        if not _finite_number(value) or value < 0:
            return "FAIL", f"{name} {field} must be finite and non-negative"
        latencies.append(value)
    if latencies[1] < latencies[0]:
        return "FAIL", f"{name} p95 latency is below p50"
    return "PASS", f"N={expected_n}, repeats={detail['repeats']}, requests={expected_requests}, deterministic"


def _online_details(report: dict[str, Any]) -> tuple[str, str]:
    metadata = report.get("metadata")
    if metadata is None:
        return "BLOCKED", "online run metadata missing; recapture"
    if not isinstance(metadata, dict):
        return "FAIL", "online run metadata must be an object"
    required = {"gpu_exclusive_approved", "concurrency", "repeats"}
    if required - metadata.keys():
        return "BLOCKED", "online run metadata incomplete; recapture"
    if metadata["gpu_exclusive_approved"] is not True:
        return "BLOCKED", "online report lacks GPU-exclusive authorization seal"
    concurrency = metadata["concurrency"]
    if (not isinstance(concurrency, list) or
            any(type(n) is not int for n in concurrency) or list(concurrency) != list(_ONLINE_NS)):
        return "FAIL", "online metadata must record concurrency N=1,2,4,8"
    if type(metadata["repeats"]) is not int or metadata["repeats"] < 1:
        return "FAIL", "online metadata repeats must be a positive integer"
    if metadata["repeats"] < 2:
        return "BLOCKED", "online metadata requires at least two repeats"
    checks = {check["name"]: check for check in report["checks"]}
    for name in ("concurrency-N1", "concurrency-N2", "concurrency-N4",
                 "concurrency-N8", "steady-vram"):
        state, message = _online_detail(name, checks[name].get("detail"))
        if state != "PASS":
            return state, message
        if name.startswith("concurrency-N") and checks[name]["detail"]["repeats"] != metadata["repeats"]:
            return "FAIL", f"{name} repeat count differs from online run metadata"
    return "PASS", "required concurrency repetitions and idle VRAM evidence verified"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(4 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def evidence(path: Path, expected: dict[str, Any], max_age_sec: int
             ) -> tuple[str, str, dict[str, Any] | None]:
    if not path.is_file():
        return "BLOCKED", f"missing evidence: {path}", None
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(item, dict) or item.get("schema") != "h27.reliability.v1":
            return "FAIL", "unknown/invalid reliability evidence schema", None
        if item.get("label") != expected["label"]:
            return "FAIL", f"wrong test family: {item.get('label')!r}", None
        stamp = item.get("created_utc")
        if not isinstance(stamp, str) or not stamp.endswith("Z"):
            return "FAIL", "missing UTC creation timestamp", None
        # time.mktime uses local time; the report timestamp is always UTC.
        import calendar
        age = time.time() - calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))
        if not math.isfinite(age) or age < -60 or age > max_age_sec:
            return "BLOCKED", f"stale/future report age={age:.0f}s", None
        checks = item.get("checks")
        if not isinstance(checks, list) or not checks:
            return "FAIL", "no checks in report", None
        if any(not isinstance(check, dict) for check in checks):
            return "FAIL", "malformed reliability check entry", None
        names = [check.get("name") for check in checks if isinstance(check, dict)]
        if len(set(names)) != len(names):
            return "FAIL", "duplicate check names", None
        by_name = {check["name"]: check for check in checks if isinstance(check, dict)}
        for name in expected["checks"]:
            if name not in by_name:
                return "BLOCKED", f"mandatory check absent: {name}", None
            check = by_name[name]
            if check.get("status") != "PASS" or check.get("mandatory") is not True:
                status = check.get("status")
                return ("FAIL" if status == "FAIL" else "BLOCKED",
                        f"{name} {status}: {check.get('detail')}", None)
        if (item.get("status") != "PASS_SCOPED_GATES_ONLY" or
                type(item.get("exit_code")) is not int or item["exit_code"] != 0):
            return "BLOCKED", f"original report did not PASS: {item.get('status')}", None
        return "PASS", f"{len(expected['checks'])} required checks verified", item
    except (OSError, ValueError, TypeError, OverflowError, KeyError) as exc:
        return "FAIL", f"malformed report: {exc}", None


def full_fp32(path: Path, gguf_hash: str, max_age_sec: int
              ) -> tuple[str, str]:
    if not path.is_file():
        return "BLOCKED", f"missing independent llama full-logit comparison: {path}"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return "FAIL", "invalid independent full-logit report: expected an object"
        if report.get("schema") != "h27.independent-fp32-gate.v1":
            return "FAIL", "independent numerical evidence has unknown schema"
        if report.get("passed") is False:
            return ("BLOCKED" if report.get("status") == "BLOCKED" else "FAIL",
                    "independent full-logit gate " +
                    str(report.get("status", "FAIL")) + ": " + str(report.get("error", "")))
        if (report.get("passed") is not True or
                report.get("reference") != "llama.cpp" or
                report.get("candidate") != "hermes-27"):
            return "FAIL", "full-vocab evidence is not independently labeled/validated"
        stamp = report.get("created_unix")
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or
                isinstance(stamp, float) and not math.isfinite(stamp)):
            return "FAIL", "invalid full-logit creation timestamp"
        now = time.time()
        if stamp < now - max_age_sec or stamp > now + 60:
            return "BLOCKED", "full-logit comparison stale"
        age = now - stamp
        if age < -60 or age > max_age_sec:
            return "BLOCKED", "full-logit comparison stale"
        if report.get("sha256_gguf") != gguf_hash:
            return "FAIL", "full-logit comparison used a different GGUF"
        matched_steps = report.get("matched_steps")
        if type(matched_steps) is not int or matched_steps <= 0:
            return "FAIL", "invalid full-logit matched_steps"
        for field, cap in (("max_abs_gate", .2), ("max_rmse_gate", .02)):
            value = report.get(field)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    isinstance(value, float) and not math.isfinite(value) or value < 0):
                return "FAIL", f"invalid full-logit {field}"
            if value > cap:
                return "FAIL", "numerical thresholds relaxed above release policy"
        has_steps = "steps_per_prompt" in report
        has_prompt_count = "distinct_prompt_count" in report
        if not has_steps and not has_prompt_count:
            return "BLOCKED", "legacy full-logit evidence lacks per-prompt coverage; recapture"
        if has_steps != has_prompt_count:
            return "FAIL", "incomplete full-logit per-prompt coverage"
        steps_per_prompt = report["steps_per_prompt"]
        distinct_prompt_count = report["distinct_prompt_count"]
        if (not isinstance(steps_per_prompt, list) or not steps_per_prompt or
                any(type(count) is not int or count <= 0 for count in steps_per_prompt)):
            return "FAIL", "invalid full-logit steps_per_prompt"
        if type(distinct_prompt_count) is not int or distinct_prompt_count <= 0:
            return "FAIL", "invalid full-logit distinct_prompt_count"
        if sum(steps_per_prompt) != matched_steps:
            return "FAIL", "per-prompt steps do not sum to matched_steps"
        if distinct_prompt_count > len(steps_per_prompt):
            return "FAIL", "distinct prompt count exceeds per-prompt coverage"
        if distinct_prompt_count < len(steps_per_prompt):
            return "BLOCKED", "duplicate prompt inputs make release coverage ambiguous"
        if matched_steps < 12:
            return "BLOCKED", "require >=12 independently matched steps (4 prompts x 3 steps)"
        if distinct_prompt_count < 4:
            return "BLOCKED", "require >=4 distinct exact prompts"
        if any(count < 3 for count in steps_per_prompt):
            return "BLOCKED", "require >=3 independently matched steps for every prompt"
        return "PASS", f"{report['matched_steps']} full-vocabulary steps compared"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return "FAIL", f"invalid independent full-logit report: {exc}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", required=True, type=Path)
    for label in EXPECTED:
        p.add_argument("--" + label.replace("_", "-"), required=True, type=Path)
    p.add_argument("--llama-fp32", required=True, type=Path)
    p.add_argument("--max-age-hours", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.max_age_hours <= 0 or args.max_age_hours > 168:
        p.error("--max-age-hours must be 1..168")
    criteria = []
    code = 0
    reports: dict[str, dict[str, Any]] = {}
    ttl = args.max_age_hours * 3600
    for label, expected in EXPECTED.items():
        source = getattr(args, label)
        state, message, result = evidence(source, expected, ttl)
        if state == "PASS" and label == "online":
            state, message = _online_details(result)
        criteria.append({"gate": label, "status": state, "detail": message,
                         "evidence_path": str(source)})
        if result is not None:
            reports[label] = result
        if state == "FAIL":
            code = 1
        elif state != "PASS" and code != 1:
            code = 2
    gguf_digest = None
    if not args.gguf.is_file():
        state, message = "BLOCKED", "exact checkpoint missing"
    else:
        gguf_digest = sha256(args.gguf)
        state, message = full_fp32(args.llama_fp32, gguf_digest, ttl)
    criteria.append({"gate": "llama-fp32", "status": state, "detail": message,
                     "evidence_path": str(args.llama_fp32)})
    if state == "FAIL":
        code = 1
    elif state != "PASS" and code != 1:
        code = 2
    # The independent token gate records its own SHA256. Demand same GGUF.
    if gguf_digest is not None and "llama_tokens" in reports:
        matching = any(
            check.get("name") == "same-checkpoint-llama-greedy" and
            isinstance(check.get("detail"), dict) and
            check["detail"].get("model_sha256") == gguf_digest
            for check in reports["llama_tokens"].get("checks", [])
        )
        criteria.append({"gate": "cross-check-checkpoint-SHA256",
                         "status": "PASS" if matching else "FAIL",
                         "detail": "real llama/HERMES token proof matches exact GGUF" if matching
                         else "independent token comparison missing/mismatched GGUF hash"})
        if not matching:
            code = 1
    else:
        criteria.append({"gate": "cross-check-checkpoint-SHA256", "status": "BLOCKED",
                         "detail": "no fresh GGUF or llama token evidence"})
        if code == 0:
            code = 2
    status = "GO_FOR_CONTROLLED_CANARY_ONLY" if code == 0 else (
        "NO_GO" if code == 1 else "NO_GO_EVIDENCE_INCOMPLETE")
    summary = {"schema": "h27.release-summary.v1",
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "status": status, "exit_code": code, "gguf_sha256": gguf_digest,
               "criteria": criteria,
               "scope": "controlled canary only; 24h soak, crash recovery and production security separate"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    for item in criteria:
        print(f"{item['status']:7s} {item['gate']}: {item['detail']}")
    print(f"RELEASE DECISION {status}: {args.out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
