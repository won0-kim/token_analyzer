#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_INFO = SCRIPT_DIR / "claude_model_info.json"

# Token dimensions recorded by Claude Code in message.usage.
# Claude reports the cached portions separately from input_tokens, so the
# total is the sum of input + cache_read + cache_creation + output (input is
# the uncached input count). cache_creation (cache write) is split into 5m and
# 1h sub-counts because Anthropic prices the two TTLs differently; the total
# cache_creation_input_tokens is kept for display and equals 5m + 1h.
USAGE_KEYS = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "cache_creation_5m_input_tokens",
    "cache_creation_1h_input_tokens",
    "output_tokens",
    "total_tokens",
)

RATE_KEYS = (
    "input_usd_per_1m",
    "cache_read_usd_per_1m",
    "cache_write_5m_usd_per_1m",
    "cache_write_1h_usd_per_1m",
    "output_usd_per_1m",
)

DATE_SUFFIX = re.compile(r"-\d{8}$")


def main() -> int:
    args = parse_args()
    claude_home = Path(args.claude_home or os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    tz = ZoneInfo(args.tz)
    start_date = parse_date_arg(args.start, "--start")
    end_date = parse_date_arg(args.end, "--end")
    if start_date and end_date and start_date > end_date:
        raise SystemExit("--start must be earlier than or equal to --end")
    model_info = load_model_info(Path(args.model_info).expanduser())
    overrides = {
        "input_usd_per_1m": args.input_usd_per_1m,
        "cache_read_usd_per_1m": args.cache_read_usd_per_1m,
        "cache_write_usd_per_1m": args.cache_write_usd_per_1m,
        "output_usd_per_1m": args.output_usd_per_1m,
    }
    model_name, cost_rates = resolve_cost_rates(
        model_info=model_info,
        model=args.model,
        overrides=overrides,
    )

    report = build_report(
        claude_home=claude_home,
        tz=tz,
        tz_name=args.tz,
        include_prompts=not args.no_prompts,
        prompt_limit=args.prompt_limit,
        start_date=start_date,
        end_date=end_date,
        show_progress=not args.quiet,
        workers=args.workers,
        model_name=model_name,
        cost_rates=cost_rates,
        model_info=model_info,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html(report), encoding="utf-8")

    print(f"Report written: {out_path}")
    print(f"Sessions: {report['summary']['sessionCount']}")
    print(f"Token events: {report['summary']['tokenEventCount']}")
    print(f"Days: {len(report['days'])}")
    print(f"Estimated cost: ${report['summary']['estimated_cost_usd']:.4f}")
    if report["summary"]["duplicateTokenEvents"]:
        print(f"Deduplicated token events: {report['summary']['duplicateTokenEvents']}")
    if report["summary"]["parseErrors"]:
        print(f"Skipped malformed JSONL lines: {report['summary']['parseErrors']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a local HTML report from Claude Code session token usage."
    )
    parser.add_argument(
        "--claude-home",
        default=os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude"),
        help="Claude config directory. Default: $CLAUDE_CONFIG_DIR or ~/.claude",
    )
    parser.add_argument(
        "--out",
        default="reports/claude-token-usage.html",
        help="Output HTML path. Default: reports/claude-token-usage.html",
    )
    parser.add_argument(
        "--tz",
        default=os.environ.get("TZ", "Asia/Seoul"),
        help="IANA timezone for day buckets. Default: $TZ or Asia/Seoul",
    )
    parser.add_argument(
        "--no-prompts",
        action="store_true",
        help="Do not include first user-message snippets.",
    )
    parser.add_argument(
        "--prompt-limit",
        type=int,
        default=160,
        help="First prompt snippet length. Default: 160",
    )
    parser.add_argument(
        "--start",
        help="Inclusive start date for token events, formatted YYYY-MM-DD.",
    )
    parser.add_argument(
        "--end",
        help="Inclusive end date for token events, formatted YYYY-MM-DD.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output while scanning session files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="Number of worker processes for parsing JSONL files. Use 1 to disable multiprocessing.",
    )
    parser.add_argument(
        "--model-info",
        default=str(DEFAULT_MODEL_INFO),
        help="Path to model pricing JSON. Default: claude_model_info.json next to this script.",
    )
    parser.add_argument(
        "--model",
        help="Pricing model key from claude_model_info.json. Default: claude_model_info.json default_model.",
    )
    parser.add_argument(
        "--input-usd-per-1m",
        type=float,
        default=env_float_or_none("CLAUDE_TOKEN_ANALYZER_INPUT_USD_PER_1M"),
        help="Override uncached input token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--cache-read-usd-per-1m",
        type=float,
        default=env_float_or_none("CLAUDE_TOKEN_ANALYZER_CACHE_READ_USD_PER_1M"),
        help="Override cache read (hit) token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--cache-write-usd-per-1m",
        type=float,
        default=env_float_or_none("CLAUDE_TOKEN_ANALYZER_CACHE_WRITE_USD_PER_1M"),
        help="Override cache write (creation) token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output-usd-per-1m",
        type=float,
        default=env_float_or_none("CLAUDE_TOKEN_ANALYZER_OUTPUT_USD_PER_1M"),
        help="Override output token price in USD per 1M tokens.",
    )
    return parser.parse_args()


def build_report(
    *,
    claude_home: Path,
    tz: ZoneInfo,
    tz_name: str,
    include_prompts: bool,
    prompt_limit: int,
    start_date: date | None,
    end_date: date | None,
    show_progress: bool,
    workers: int,
    model_name: str,
    cost_rates: dict[str, float],
    model_info: dict,
) -> dict:
    root = claude_home / "projects"
    if show_progress:
        print(f"Scanning Claude home: {claude_home}", flush=True)
    files = sorted(collect_jsonl_files(root))
    if show_progress:
        print(f"Found {len(files)} session transcript files.", flush=True)
        if start_date or end_date:
            print(
                f"Filtering token events from {start_date or 'beginning'} to {end_date or 'end'} in {tz_name}.",
                flush=True,
            )
    file_sessions: dict[str, dict] = {}
    parse_errors = 0

    if files:
        worker_count = max(1, workers)
        if show_progress:
            print(f"Parsing with {worker_count} worker process{'es' if worker_count != 1 else ''}.", flush=True)
        progress_step = max(1, len(files) // 20)
        tasks = [
            (
                str(file_path),
                tz_name,
                start_date.isoformat() if start_date else "",
                end_date.isoformat() if end_date else "",
                include_prompts,
                prompt_limit,
            )
            for file_path in files
        ]
        if worker_count == 1:
            for index, task in enumerate(tasks, start=1):
                if show_progress and (index == 1 or index == len(tasks) or index % progress_step == 0):
                    print(f"Processing files: {index}/{len(tasks)}", flush=True)
                session, errors = parse_session_file(task)
                file_sessions[session["file"]] = session
                parse_errors += errors
        else:
            completed = 0
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(parse_session_file, task) for task in tasks]
                for future in as_completed(futures):
                    session, errors = future.result()
                    file_sessions[session["file"]] = session
                    parse_errors += errors
                    completed += 1
                    if show_progress and (completed == 1 or completed == len(tasks) or completed % progress_step == 0):
                        print(f"Processing files: {completed}/{len(tasks)}", flush=True)

    merged_sessions, duplicate_token_events = merge_sessions(file_sessions.values())
    days: dict[str, dict] = defaultdict(empty_usage)
    day_model_usage: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(empty_usage))
    summary_model_usage: dict[str, dict[str, int]] = defaultdict(empty_usage)
    summary = empty_usage()
    token_event_count = 0

    session_rows = []
    for session in merged_sessions.values():
        if session["usage"]["total_tokens"] <= 0:
            continue
        add_usage(summary, session["usage"])
        token_event_count += session["tokenEventCount"]
        for day, usage in session["days"].items():
            add_usage(days[day], usage)
        for day, models in session["dayModelUsage"].items():
            for model, usage in models.items():
                add_usage(day_model_usage[day][model], usage)
        for model, usage in session["modelUsage"].items():
            add_usage(summary_model_usage[model], usage)
        session_rows.append(
            {
                "id": session["id"],
                "models": sorted(session["modelUsage"]),
                "file": session["file"],
                "files": session["files"],
                "fileCount": session["fileCount"],
                "cwd": session["cwd"],
                "source": session["source"],
                "firstSeen": session["firstSeen"],
                "lastSeen": session["lastSeen"],
                "firstPrompt": session["firstPrompt"],
                "usage": session["usage"],
                "model_usage": plain_model_usage(session["modelUsage"]),
                "tokenEventCount": session["tokenEventCount"],
                "days": [
                    {
                        "day": day,
                        **usage,
                        "model_usage": plain_model_usage(session["dayModelUsage"].get(day, {})),
                    }
                    for day, usage in sorted(session["days"].items(), key=lambda item: item[0])
                ],
            }
        )
    session_rows.sort(key=lambda item: item["usage"]["total_tokens"], reverse=True)

    day_rows = []
    for day, usage in sorted(days.items(), key=lambda item: item[0]):
        session_count = sum(1 for session in session_rows if any(part["day"] == day for part in session["days"]))
        day_rows.append(
            {
                "day": day,
                **usage,
                "model_usage": plain_model_usage(day_model_usage.get(day, {})),
                "session_count": session_count,
            }
        )

    models_seen = sorted(summary_model_usage)
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "claudeHome": str(claude_home),
        "timeZone": tz_name,
        "filters": {
            "start": start_date.isoformat() if start_date else "",
            "end": end_date.isoformat() if end_date else "",
        },
        "costModel": {
            "model": model_name,
            "rates": cost_rates,
        },
        "costRates": cost_rates,
        "modelInfo": model_info_for_report(model_info, model_name, cost_rates, models_seen),
        "roots": [str(root)],
        "summary": {
            **summary,
            "model_usage": plain_model_usage(summary_model_usage),
            "estimated_cost_usd": estimate_model_cost(summary_model_usage, model_info, model_name, cost_rates),
            "sessionCount": len(session_rows),
            "tokenEventCount": token_event_count,
            "parseErrors": parse_errors,
            "duplicateTokenEvents": duplicate_token_events,
            "fileCount": len(files),
        },
        "days": day_rows,
        "sessions": session_rows,
    }


def collect_jsonl_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [path for path in root.rglob("*.jsonl") if path.is_file() and path.stat().st_size > 0]


def should_parse_line(line: str, include_prompts: bool) -> bool:
    return '"usage"' in line or (include_prompts and '"type":"user"' in line)


def parse_session_file(task: tuple[str, str, str, str, bool, int]) -> tuple[dict, int]:
    file_name, tz_name, start, end, include_prompts, prompt_limit = task
    file_path = Path(file_name)
    tz = ZoneInfo(tz_name)
    start_date = date.fromisoformat(start) if start else None
    end_date = date.fromisoformat(end) if end else None
    parse_errors = 0
    session = {
        "id": file_path.stem,
        "file": str(file_path),
        "files": [str(file_path)],
        "fileCount": 1,
        "cwd": "",
        "source": "",
        "firstPrompt": "",
        "_tokenByKey": {},
    }

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not should_parse_line(line, include_prompts):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue

            session["id"] = event.get("sessionId") or session["id"]
            if not session["cwd"] and event.get("cwd"):
                session["cwd"] = event["cwd"]
            if not session["source"] and event.get("version"):
                session["source"] = "claude-code/" + str(event["version"])

            message = event.get("message") or {}

            if (
                include_prompts
                and not session["firstPrompt"]
                and event.get("type") == "user"
                and not event.get("isMeta")
                and not event.get("isSidechain")
            ):
                snippet = first_prompt_text(message.get("content"))
                if snippet:
                    session["firstPrompt"] = clean_snippet(snippet, prompt_limit)

            usage = message.get("usage")
            timestamp = event.get("timestamp")
            if not usage or not timestamp or event.get("type") != "assistant":
                continue

            day = timestamp_to_day(timestamp, tz)
            if not date_in_range(day, start_date, end_date):
                continue

            normalized = normalize_usage(usage)
            if normalized["total_tokens"] <= 0:
                continue
            model = message.get("model") or "unknown"
            event_key = token_event_key(event, message, timestamp, normalized)
            # A single assistant turn is written multiple times while streaming:
            # partial stubs (output_tokens=1, no stop_reason) plus the final
            # complete usage. Keep the record with the largest total — the final
            # one — rather than whichever was written first.
            existing = session["_tokenByKey"].get(event_key)
            if existing is not None and normalized["total_tokens"] <= existing["usage"]["total_tokens"]:
                continue
            session["_tokenByKey"][event_key] = {
                "key": event_key,
                "timestamp": timestamp,
                "day": day,
                "model": model,
                "usage": normalized,
            }

    session["_tokenEvents"] = list(session["_tokenByKey"].values())
    session.pop("_tokenByKey", None)
    return session, parse_errors


def first_prompt_text(content) -> str:
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"]
        text = " ".join(part for part in parts if part)
    else:
        return ""
    text = text.strip()
    # Skip tool results, command wrappers, and other non-prompt user payloads.
    if not text or text.startswith("<") or text.startswith("[Request interrupted"):
        return ""
    return text


def empty_usage() -> dict[str, int]:
    return {key: 0 for key in USAGE_KEYS}


def normalize_usage(usage: dict) -> dict[str, int]:
    cache_total = int(usage.get("cache_creation_input_tokens") or 0)
    detail = usage.get("cache_creation") or {}
    cache_5m = int(detail.get("ephemeral_5m_input_tokens") or 0)
    cache_1h = int(detail.get("ephemeral_1h_input_tokens") or 0)
    # If the per-TTL breakdown is absent, attribute the whole cache write to the
    # 5-minute tier (the default TTL). If present, trust the recorded total.
    if cache_5m + cache_1h == 0:
        cache_5m = cache_total
    if cache_total == 0:
        cache_total = cache_5m + cache_1h
    values = {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "cache_creation_input_tokens": cache_total,
        "cache_creation_5m_input_tokens": cache_5m,
        "cache_creation_1h_input_tokens": cache_1h,
        "output_tokens": int(usage.get("output_tokens") or 0),
    }
    values["total_tokens"] = (
        values["input_tokens"]
        + values["cache_read_input_tokens"]
        + values["cache_creation_input_tokens"]
        + values["output_tokens"]
    )
    return values


def add_usage(target: dict[str, int], usage: dict[str, int]) -> None:
    for key in USAGE_KEYS:
        target[key] += usage[key]


def plain_model_usage(model_usage: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    return {model: dict(usage) for model, usage in sorted(model_usage.items())}


def env_float_or_none(name: str) -> float | None:
    value = os.environ.get(name)
    if value in (None, ""):
        return None
    return float(value)


def load_model_info(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"model info file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid model info JSON: {path}: {exc}") from exc


def resolve_cost_rates(
    *,
    model_info: dict,
    model: str | None,
    overrides: dict[str, float | None],
) -> tuple[str, dict[str, float]]:
    model_name = model or model_info.get("default_model") or "custom"
    models = model_info.get("models") or {}
    if model_name not in models:
        available = ", ".join(sorted(models)) or "(none)"
        raise SystemExit(f"model not found in claude_model_info.json: {model_name}. Available: {available}")

    selected = models[model_name]
    rates = {key: float(selected.get(key, 0)) for key in RATE_KEYS}
    for key, value in overrides.items():
        if value is not None:
            rates[key] = value
    return model_name, rates


def resolve_pricing_key(model: str, models: dict) -> str | None:
    if model in models:
        return model
    base = DATE_SUFFIX.sub("", model)
    if base in models:
        return base
    low = model.lower()
    # Mythos shares Fable's pricing.
    if "mythos" in low and "fable" in models:
        return "fable"
    for family in ("opus", "sonnet", "haiku", "fable"):
        if family in low and family in models:
            return family
    return None


def estimate_cost(usage: dict[str, int], rates: dict[str, float]) -> float:
    return (
        usage.get("input_tokens", 0) * rates["input_usd_per_1m"]
        + usage.get("cache_read_input_tokens", 0) * rates["cache_read_usd_per_1m"]
        + usage.get("cache_creation_5m_input_tokens", 0) * rates["cache_write_5m_usd_per_1m"]
        + usage.get("cache_creation_1h_input_tokens", 0) * rates["cache_write_1h_usd_per_1m"]
        + usage.get("output_tokens", 0) * rates["output_usd_per_1m"]
    ) / 1_000_000


def rates_for_model(
    model: str,
    model_info: dict,
    fallback_model: str,
    fallback_rates: dict[str, float],
) -> dict[str, float]:
    models = model_info.get("models") or {}
    key = resolve_pricing_key(model, models)
    if key is None or key == fallback_model:
        return fallback_rates
    info = models.get(key) or {}
    return {rate_key: float(info.get(rate_key, 0)) for rate_key in RATE_KEYS}


def estimate_model_cost(
    model_usage: dict[str, dict[str, int]],
    model_info: dict,
    fallback_model: str,
    fallback_rates: dict[str, float],
) -> float:
    total = 0.0
    for model, usage in model_usage.items():
        total += estimate_cost(usage, rates_for_model(model, model_info, fallback_model, fallback_rates))
    return total


def model_info_for_report(
    model_info: dict,
    fallback_model: str,
    fallback_rates: dict[str, float],
    models_seen: list[str],
) -> dict:
    models = {}
    for model, info in (model_info.get("models") or {}).items():
        models[model] = {
            "display_name": info.get("display_name") or model,
            **{rate_key: float(info.get(rate_key, 0)) for rate_key in RATE_KEYS},
        }
    models[fallback_model] = {
        **models.get(fallback_model, {"display_name": fallback_model}),
        **fallback_rates,
    }
    # Add a resolved entry for every raw model id seen in the data so the
    # in-page cost calculation can look it up directly by model id.
    for model in models_seen:
        if model in models:
            continue
        models[model] = {
            "display_name": model,
            **rates_for_model(model, model_info, fallback_model, fallback_rates),
        }
    return {"default_model": fallback_model, "models": models}


def token_event_key(event: dict, message: dict, timestamp: str, usage: dict[str, int]) -> str:
    request_id = event.get("requestId") or ""
    message_id = message.get("id") or ""
    if request_id or message_id:
        return f"req:{request_id}|msg:{message_id}"
    usage_part = "|".join(str(usage[key]) for key in USAGE_KEYS)
    return f"{timestamp}|{usage_part}"


def merge_sessions(file_sessions) -> tuple[dict[str, dict], int]:
    file_sessions = list(file_sessions)
    merged: dict[str, dict] = {}

    # Collect session metadata (files, cwd, prompt) keyed by session id.
    for file_session in file_sessions:
        session_id = file_session["id"] or file_session["file"]
        target = merged.setdefault(
            session_id,
            {
                "id": session_id,
                "file": file_session["file"],
                "files": [],
                "fileCount": 0,
                "cwd": "",
                "source": "",
                "firstSeen": "",
                "lastSeen": "",
                "firstPrompt": "",
            },
        )
        if file_session["file"] not in target["files"]:
            target["files"].append(file_session["file"])
            target["fileCount"] = len(target["files"])
            target["file"] = target["files"][0]
        target["cwd"] = target["cwd"] or file_session["cwd"]
        target["source"] = target["source"] or file_session["source"]
        target["firstPrompt"] = target["firstPrompt"] or file_session["firstPrompt"]

    # Dedup token events GLOBALLY by key. One API call (requestId + message.id)
    # is billed once even though resume/fork copies it into transcripts under
    # different session ids. Keep the largest-total record and remember which
    # session it belongs to, so the event is counted exactly once.
    global_best: dict[str, tuple[dict, str]] = {}
    duplicate_token_events = 0
    for file_session in file_sessions:
        session_id = file_session["id"] or file_session["file"]
        for event in file_session["_tokenEvents"]:
            existing = global_best.get(event["key"])
            if existing is not None:
                duplicate_token_events += 1
                if event["usage"]["total_tokens"] <= existing[0]["usage"]["total_tokens"]:
                    continue
            global_best[event["key"]] = (event, session_id)

    # Initialize aggregation buckets, then attribute each deduped event to its
    # owning session.
    for target in merged.values():
        target["usage"] = empty_usage()
        target["days"] = defaultdict(empty_usage)
        target["modelUsage"] = defaultdict(empty_usage)
        target["dayModelUsage"] = defaultdict(lambda: defaultdict(empty_usage))
        target["tokenEventCount"] = 0

    for event, session_id in global_best.values():
        target = merged[session_id]
        model = event.get("model") or "unknown"
        add_usage(target["usage"], event["usage"])
        add_usage(target["days"][event["day"]], event["usage"])
        add_usage(target["modelUsage"][model], event["usage"])
        add_usage(target["dayModelUsage"][event["day"]][model], event["usage"])
        target["firstSeen"] = min_iso(target["firstSeen"], event["timestamp"])
        target["lastSeen"] = max_iso(target["lastSeen"], event["timestamp"])
        target["tokenEventCount"] += 1

    return merged, duplicate_token_events


def timestamp_to_day(timestamp: str, tz: ZoneInfo) -> str:
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return parsed.astimezone(tz).date().isoformat()


def parse_date_arg(value: str | None, label: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"{label} must be formatted YYYY-MM-DD: {value}") from exc


def date_in_range(day: str, start_date: date | None, end_date: date | None) -> bool:
    parsed = date.fromisoformat(day)
    if start_date and parsed < start_date:
        return False
    if end_date and parsed > end_date:
        return False
    return True


def min_iso(current: str, candidate: str) -> str:
    if not current:
        return candidate or ""
    if not candidate:
        return current
    return current if current < candidate else candidate


def max_iso(current: str, candidate: str) -> str:
    if not current:
        return candidate or ""
    if not candidate:
        return current
    return current if current > candidate else candidate


def clean_snippet(value: str, max_len: int) -> str:
    return " ".join(str(value).split())[:max_len]


def render_html(data: dict) -> str:
    data_json = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Claude Token Usage</title>
  <style>
    :root {{
      --bg: #f6f7f4;
      --panel: #fff;
      --ink: #1f2528;
      --muted: #647176;
      --line: #d9dedb;
      --teal: #c2562a;
      --teal-soft: #f6e2d6;
      --gold: #d98a3d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }}
    header {{
      padding: 22px 28px 14px;
      border-bottom: 1px solid var(--line);
      background: #fbfcfa;
    }}
    h1 {{ margin: 0 0 8px; font-size: 24px; line-height: 1.2; letter-spacing: 0; }}
    h2 {{ margin: 0; font-size: 16px; letter-spacing: 0; }}
    main {{ padding: 20px 28px 36px; display: grid; gap: 18px; }}
    .meta {{ color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px; }}
    .stats {{ display: grid; grid-template-columns: repeat(6, minmax(140px, 1fr)); gap: 12px; }}
    .stat, .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }}
    .stat {{ padding: 14px 16px; }}
    .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .value {{ margin-top: 6px; font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .panel {{ overflow: hidden; }}
    .panel-head {{
      padding: 14px 16px;
      display: flex;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--line);
    }}
    .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .date-control {{ display: inline-flex; gap: 6px; align-items: center; color: var(--muted); }}
    input, select, button {{
      height: 34px;
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 0 10px;
      font: inherit;
    }}
    button {{ cursor: pointer; color: #fff; background: var(--teal); border-color: var(--teal); font-weight: 600; }}
    .chart {{ padding: 12px 16px 16px; display: grid; gap: 8px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 110px 1fr 120px;
      gap: 10px;
      align-items: center;
      font-variant-numeric: tabular-nums;
    }}
    .bar-track {{ height: 18px; background: #edf0ed; border-radius: 5px; overflow: hidden; }}
    .bar {{ height: 100%; background: linear-gradient(90deg, var(--teal), var(--gold)); }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{
      position: sticky;
      top: 0;
      z-index: 1;
      background: #fbfcfa;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    tr:hover td {{ background: #f9faf7; }}
    .num {{ text-align: right; white-space: nowrap; }}
    .path, .prompt {{ max-width: 520px; overflow-wrap: anywhere; color: var(--muted); font-size: 12px; }}
    .when-primary {{ font-weight: 700; white-space: nowrap; }}
    .when-secondary {{ margin-top: 4px; max-width: 300px; overflow-wrap: anywhere; color: var(--muted); font-size: 12px; }}
    .pill {{
      display: inline-flex;
      align-items: center;
      min-height: 22px;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--teal-soft);
      color: #8a3a17;
      font-size: 12px;
      font-weight: 700;
    }}
    .table-wrap {{ max-height: 620px; overflow: auto; }}
    .empty {{ padding: 22px 16px; color: var(--muted); }}
    @media (max-width: 920px) {{
      header, main {{ padding-left: 16px; padding-right: 16px; }}
      .stats {{ grid-template-columns: repeat(2, minmax(140px, 1fr)); }}
      .panel-head {{ align-items: flex-start; flex-direction: column; }}
      .bar-row {{ grid-template-columns: 92px 1fr; }}
      .bar-row .num {{ grid-column: 2; text-align: left; }}
      th, td {{ padding: 8px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Claude Token Usage</h1>
    <div class="meta">
      <span>Generated <strong id="generatedAt"></strong></span>
      <span>Timezone <strong id="timeZone"></strong></span>
      <span>Claude home <strong id="claudeHome"></strong></span>
    </div>
  </header>
  <main>
    <section class="panel">
      <div class="panel-head">
        <h2>Date Range</h2>
        <div class="controls">
          <label class="date-control">Start <input id="startDate" type="date"></label>
          <label class="date-control">End <input id="endDate" type="date"></label>
          <input id="cwdFilter" type="search" placeholder="Project CWD">
          <select id="cwdMode">
            <option value="under">Under CWD</option>
            <option value="exact">Exact CWD</option>
            <option value="contains">Contains</option>
            <option value="regex">Regex</option>
          </select>
          <select id="daySelect"></select>
          <button id="clearDay">All days</button>
        </div>
      </div>
    </section>
    <section class="stats" id="stats"></section>
    <section class="panel">
      <div class="panel-head">
        <h2>Daily Usage</h2>
      </div>
      <div class="chart" id="dailyChart"></div>
    </section>
    <section class="panel">
      <div class="panel-head">
        <h2>Sessions</h2>
        <div class="controls">
          <input id="search" type="search" placeholder="Search cwd, prompt, file, id">
          <select id="sort">
            <option value="total">Sort by total tokens</option>
            <option value="date">Sort by latest activity</option>
            <option value="input">Sort by input tokens</option>
            <option value="output">Sort by output tokens</option>
          </select>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Session</th><th>When</th><th>CWD / Prompt</th>
              <th class="num">Input</th><th class="num">Cache read</th>
              <th class="num">Cache write</th><th class="num">Output</th><th class="num">Total</th>
            </tr>
          </thead>
          <tbody id="sessionRows"></tbody>
        </table>
      </div>
    </section>
  </main>
  <script>
    const DATA = {data_json};
    const fmt = new Intl.NumberFormat();
    const state = {{
      start: DATA.filters?.start || "",
      end: DATA.filters?.end || "",
      cwd: "",
      cwdMode: "under",
      query: "",
      sort: "total",
    }};
    const byId = (id) => document.getElementById(id);
    byId("generatedAt").textContent = new Date(DATA.generatedAt).toLocaleString();
    byId("timeZone").textContent = DATA.timeZone;
    byId("claudeHome").textContent = DATA.claudeHome;
    function n(value) {{ return fmt.format(value || 0); }}
    function escapeHtml(value) {{
      return String(value || "").replace(/[&<>"']/g, (ch) => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[ch]));
    }}
    function shortId(id) {{ return String(id || "").length > 18 ? String(id).slice(-18) : String(id || ""); }}
    function formatRange(first, last) {{
      if (!first && !last) return "";
      const a = first ? new Date(first).toLocaleString() : "";
      const b = last ? new Date(last).toLocaleString() : "";
      return a === b ? a : a + " to " + b;
    }}
    function formatDayRange(days) {{
      if (!days.length) return "";
      if (days.length === 1) return days[0];
      return days[0] + " ~ " + days[days.length - 1];
    }}
    function emptyUsage() {{
      return {{ input_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, cache_creation_5m_input_tokens: 0, cache_creation_1h_input_tokens: 0, output_tokens: 0, total_tokens: 0 }};
    }}
    function emptyAggregate() {{
      return {{ ...emptyUsage(), model_usage: {{}} }};
    }}
    function addUsage(target, usage) {{
      target.input_tokens += usage.input_tokens || 0;
      target.cache_read_input_tokens += usage.cache_read_input_tokens || 0;
      target.cache_creation_input_tokens += usage.cache_creation_input_tokens || 0;
      target.cache_creation_5m_input_tokens += usage.cache_creation_5m_input_tokens || 0;
      target.cache_creation_1h_input_tokens += usage.cache_creation_1h_input_tokens || 0;
      target.output_tokens += usage.output_tokens || 0;
      target.total_tokens += usage.total_tokens || 0;
    }}
    function addModelUsage(target, source) {{
      for (const [model, usage] of Object.entries(source || {{}})) {{
        if (!target[model]) target[model] = emptyUsage();
        addUsage(target[model], usage);
      }}
    }}
    function dayInRange(day) {{
      if (state.start && day < state.start) return false;
      if (state.end && day > state.end) return false;
      return true;
    }}
    function sessionMatchesCwd(session) {{
      const rawQuery = state.cwd.trim();
      const query = rawQuery.toLowerCase().replace(/\\/+$/, "");
      if (!query) return true;
      const cwd = String(session.cwd || "").toLowerCase().replace(/\\/+$/, "");
      if (state.cwdMode === "exact") return cwd === query;
      if (state.cwdMode === "contains") return cwd.includes(query);
      if (state.cwdMode === "regex") {{
        try {{
          return new RegExp(rawQuery, "i").test(String(session.cwd || ""));
        }} catch {{
          return false;
        }}
      }}
      return cwd === query || cwd.startsWith(query + "/");
    }}
    function selectedDays() {{
      if (!state.cwd.trim()) return DATA.days.filter((day) => dayInRange(day.day));
      const days = new Map();
      for (const session of DATA.sessions.filter(sessionMatchesCwd)) {{
        for (const day of session.days) {{
          if (!dayInRange(day.day)) continue;
          if (!days.has(day.day)) days.set(day.day, {{ day: day.day, session_count: 0, ...emptyAggregate() }});
          const target = days.get(day.day);
          addUsage(target, day);
          addModelUsage(target.model_usage, day.model_usage);
        }}
      }}
      const matchingSessions = DATA.sessions.filter(sessionMatchesCwd);
      for (const day of days.values()) {{
        day.session_count = matchingSessions.filter((session) => session.days.some((part) => part.day === day.day)).length;
      }}
      return Array.from(days.values()).sort((a, b) => a.day.localeCompare(b.day));
    }}
    function aggregateDays(days) {{
      const usage = emptyAggregate();
      for (const day of days) {{
        addUsage(usage, day);
        addModelUsage(usage.model_usage, day.model_usage);
      }}
      return usage;
    }}
    function estimatedCost(usage) {{
      const modelUsage = usage.model_usage || {{ [DATA.costModel?.model || "custom"]: usage }};
      let total = 0;
      for (const [model, modelTokens] of Object.entries(modelUsage)) {{
        const rates = DATA.modelInfo?.models?.[model] || DATA.costRates || {{}};
        total += (
          (modelTokens.input_tokens || 0) * (rates.input_usd_per_1m || 0) +
          (modelTokens.cache_read_input_tokens || 0) * (rates.cache_read_usd_per_1m || 0) +
          (modelTokens.cache_creation_5m_input_tokens || 0) * (rates.cache_write_5m_usd_per_1m || 0) +
          (modelTokens.cache_creation_1h_input_tokens || 0) * (rates.cache_write_1h_usd_per_1m || 0) +
          (modelTokens.output_tokens || 0) * (rates.output_usd_per_1m || 0)
        ) / 1000000;
      }}
      return total;
    }}
    function money(value) {{
      return "$" + Number(value || 0).toLocaleString(undefined, {{ minimumFractionDigits: 2, maximumFractionDigits: 4 }});
    }}
    function usageForSession(session) {{
      const usage = emptyAggregate();
      for (const day of session.days) {{
        if (dayInRange(day.day)) {{
          addUsage(usage, day);
          addModelUsage(usage.model_usage, day.model_usage);
        }}
      }}
      return usage;
    }}
    function visibleSessions() {{
      const query = state.query.toLowerCase();
      return DATA.sessions
        .filter(sessionMatchesCwd)
        .filter((session) => session.days.some((day) => dayInRange(day.day)))
        .filter((session) => !query || [session.id, session.cwd, session.file, session.files?.join(" "), session.firstPrompt, session.source].join(" ").toLowerCase().includes(query))
        .sort((a, b) => {{
          const au = usageForSession(a);
          const bu = usageForSession(b);
          if (state.sort === "date") return String(b.lastSeen).localeCompare(String(a.lastSeen));
          if (state.sort === "input") return bu.input_tokens - au.input_tokens;
          if (state.sort === "output") return bu.output_tokens - au.output_tokens;
          return bu.total_tokens - au.total_tokens;
        }});
    }}
    function renderStats() {{
      const days = selectedDays();
      const source = aggregateDays(days);
      const sessionCount = visibleSessions().length;
      const cards = [
        ["Total tokens", source?.total_tokens || 0],
        ["Input", source?.input_tokens || 0],
        ["Cache read", source?.cache_read_input_tokens || 0],
        ["Output", source?.output_tokens || 0],
        ["Est. cost", money(estimatedCost(source)), "money"],
        ["Sessions", sessionCount],
      ];
      byId("stats").innerHTML = cards.map(([label, value, kind]) => '<div class="stat"><div class="label">' + escapeHtml(label) + '</div><div class="value">' + (kind === "money" ? escapeHtml(value) : n(value)) + '</div></div>').join("");
    }}
    function renderDayControls() {{
      byId("daySelect").innerHTML = ['<option value="">All days</option>'].concat(DATA.days.map((day) => '<option value="' + day.day + '">' + day.day + ' - ' + n(day.total_tokens) + '</option>')).join("");
      byId("daySelect").value = state.start && state.start === state.end ? state.start : "";
      byId("startDate").value = state.start;
      byId("endDate").value = state.end;
      byId("cwdFilter").value = state.cwd;
      byId("cwdMode").value = state.cwdMode;
    }}
    function renderChart() {{
      const days = selectedDays();
      const max = Math.max(1, ...days.map((day) => day.total_tokens));
      if (days.length === 0) {{
        byId("dailyChart").innerHTML = '<div class="empty">No daily usage matches the selected date range.</div>';
        return;
      }}
      byId("dailyChart").innerHTML = days.map((day) => {{
        const width = Math.max(2, Math.round((day.total_tokens / max) * 100));
        return '<div class="bar-row"><button type="button" class="pill" data-pick-day="' + day.day + '">' + day.day + '</button><div class="bar-track"><div class="bar" style="width:' + width + '%"></div></div><div class="num">' + n(day.total_tokens) + '</div></div>';
      }}).join("");
    }}
    function renderSessions() {{
      const rows = visibleSessions();
      if (rows.length === 0) {{
        byId("sessionRows").innerHTML = '<tr><td colspan="8" class="empty">No sessions match the current filters.</td></tr>';
        return;
      }}
      byId("sessionRows").innerHTML = rows.map((session) => {{
        const usage = usageForSession(session);
        const days = session.days.filter((day) => dayInRange(day.day)).map((day) => day.day);
        const dayLabel = formatDayRange(days);
        const fileLabel = session.fileCount > 1 ? session.file + " +" + (session.fileCount - 1) + " files" : session.file;
        const modelLabel = (session.models || []).join(", ");
        return '<tr><td><strong>' + escapeHtml(shortId(session.id)) + '</strong><div class="path">' + escapeHtml(modelLabel || "unknown model") + '</div><div class="path">' + escapeHtml(fileLabel) + '</div></td><td><div class="when-primary">' + escapeHtml(dayLabel) + '</div><div class="when-secondary">' + escapeHtml(formatRange(session.firstSeen, session.lastSeen)) + '</div></td><td><div>' + escapeHtml(session.cwd || "(unknown cwd)") + '</div><div class="prompt">' + escapeHtml(session.firstPrompt || "") + '</div></td><td class="num">' + n(usage.input_tokens) + '</td><td class="num">' + n(usage.cache_read_input_tokens) + '</td><td class="num">' + n(usage.cache_creation_input_tokens) + '</td><td class="num">' + n(usage.output_tokens) + '</td><td class="num"><strong>' + n(usage.total_tokens) + '</strong></td></tr>';
      }}).join("");
    }}
    function render() {{ renderStats(); renderDayControls(); renderChart(); renderSessions(); }}
    byId("daySelect").addEventListener("change", (event) => {{
      state.start = event.target.value;
      state.end = event.target.value;
      render();
    }});
    byId("startDate").addEventListener("change", (event) => {{ state.start = event.target.value; render(); }});
    byId("endDate").addEventListener("change", (event) => {{ state.end = event.target.value; render(); }});
    byId("cwdFilter").addEventListener("input", (event) => {{ state.cwd = event.target.value; render(); }});
    byId("cwdMode").addEventListener("change", (event) => {{ state.cwdMode = event.target.value; render(); }});
    byId("clearDay").addEventListener("click", () => {{ state.start = ""; state.end = ""; render(); }});
    byId("search").addEventListener("input", (event) => {{ state.query = event.target.value; renderStats(); renderSessions(); }});
    byId("sort").addEventListener("change", (event) => {{ state.sort = event.target.value; renderSessions(); }});
    byId("dailyChart").addEventListener("click", (event) => {{
      const day = event.target?.dataset?.pickDay;
      if (!day) return;
      state.start = day;
      state.end = day;
      render();
    }});
    render();
  </script>
</body>
</html>"""


if __name__ == "__main__":
    raise SystemExit(main())
