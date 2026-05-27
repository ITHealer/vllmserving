from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# ============================================================
# Default config
# ============================================================

DEFAULT_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_MODEL = os.getenv("VLLM_MODEL", "")
DEFAULT_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")

DEFAULT_START_PROMPT_TOKENS = 32_768
DEFAULT_STEP_PROMPT_TOKENS = 16_384
DEFAULT_MAX_PROMPT_TOKENS = 262_144
DEFAULT_BINARY_SEARCH_STEP = 2_048
DEFAULT_ATTEMPTS_PER_SIZE = 1
DEFAULT_MAX_TOKENS = 8
DEFAULT_TIMEOUT = 600

DEFAULT_SYSTEM_PROMPT = "Return a short confirmation only."
DEFAULT_USER_PREFIX = "Context length stress test payload."
DEFAULT_FILLER_WORD = "token"
DEFAULT_WORDS_PER_LINE = 128

DEFAULT_OUTPUT_JSONL = ""
DEFAULT_SKIP_BINARY_SEARCH = False
DEFAULT_VERBOSE = False

_ANSI = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "green": "\033[32m",
    "red": "\033[31m",
    "yellow": "\033[33m",
    "cyan": "\033[36m",
    "magenta": "\033[35m",
}


def _c(text: str, *styles: str) -> str:
    """Wrap text with ANSI codes if stdout is a tty."""
    if not sys.stdout.isatty():
        return text
    prefix = "".join(_ANSI.get(s, "") for s in styles)
    return f"{prefix}{text}{_ANSI['reset']}"


# ============================================================
# Data models
# ============================================================


@dataclass
class ProbeResult:
    requested_prompt_tokens: int
    actual_prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    tokens_per_second: float | None
    avg_latency_ms: float
    attempts: int
    ok: bool
    status_code: int | None
    error: str | None


# ============================================================
# CLI
# ============================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm tra giới hạn context thực tế của endpoint chat vLLM.")

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL của server. Có thể có hoặc không có /v1.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model id. Nếu bỏ trống sẽ tự lấy model đầu tiên từ /v1/models.",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_API_KEY,
        help="Bearer token cho endpoint OpenAI-compatible.",
    )
    parser.add_argument(
        "--start-prompt-tokens",
        type=int,
        default=DEFAULT_START_PROMPT_TOKENS,
        help="Mốc prompt token đầu tiên để test.",
    )
    parser.add_argument(
        "--step-prompt-tokens",
        type=int,
        default=DEFAULT_STEP_PROMPT_TOKENS,
        help="Bước tăng prompt token trong giai đoạn ramp-up.",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=DEFAULT_MAX_PROMPT_TOKENS,
        help="Mức prompt token tối đa sẽ test.",
    )
    parser.add_argument(
        "--binary-search-step",
        type=int,
        default=DEFAULT_BINARY_SEARCH_STEP,
        help="Độ chính xác mục tiêu khi binary search refine.",
    )
    parser.add_argument(
        "--attempts-per-size",
        type=int,
        default=DEFAULT_ATTEMPTS_PER_SIZE,
        help="Số request chạy cho mỗi mốc prompt size.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Completion token budget cho mỗi request.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="HTTP timeout cho mỗi request, tính bằng giây.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt dùng cho mọi request.",
    )
    parser.add_argument(
        "--user-prefix",
        default=DEFAULT_USER_PREFIX,
        help="Tiền tố đặt trước phần filler content.",
    )
    parser.add_argument(
        "--filler-word",
        default=DEFAULT_FILLER_WORD,
        help="Từ dùng để lặp lại nhằm tăng độ dài prompt.",
    )
    parser.add_argument(
        "--words-per-line",
        type=int,
        default=DEFAULT_WORDS_PER_LINE,
        help="Số từ trên mỗi dòng khi build filler.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=DEFAULT_OUTPUT_JSONL,
        help="Đường dẫn file JSONL để lưu toàn bộ probe result.",
    )
    parser.add_argument(
        "--skip-binary-search",
        action="store_true",
        default=DEFAULT_SKIP_BINARY_SEARCH,
        help="Bỏ qua bước binary search sau khi gặp failure đầu tiên.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=DEFAULT_VERBOSE,
        help="In thêm preview phản hồi cho các probe thành công.",
    )

    args = parser.parse_args()

    if args.start_prompt_tokens <= 0:
        parser.error("--start-prompt-tokens must be > 0")
    if args.step_prompt_tokens <= 0:
        parser.error("--step-prompt-tokens must be > 0")
    if args.max_prompt_tokens < args.start_prompt_tokens:
        parser.error("--max-prompt-tokens must be >= --start-prompt-tokens")
    if args.binary_search_step <= 0:
        parser.error("--binary-search-step must be > 0")
    if args.attempts_per_size <= 0:
        parser.error("--attempts-per-size must be > 0")
    if args.max_tokens < 0:
        parser.error("--max-tokens must be >= 0")
    if args.words_per_line <= 0:
        parser.error("--words-per-line must be > 0")

    return args


# ============================================================
# HTTP helpers
# ============================================================


def normalize_api_root(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def http_request(
    method: str,
    url: str,
    api_key: str,
    timeout: int,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: bytes | None = None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url=url,
        data=body,
        method=method,
        headers=headers,
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))


def resolve_model(args: argparse.Namespace, api_root: str) -> str:
    if args.model:
        return args.model

    payload = http_request(
        method="GET",
        url=f"{api_root}/models",
        api_key=args.api_key,
        timeout=args.timeout,
    )
    models = payload.get("data", [])

    if not models:
        raise RuntimeError("No models returned from /v1/models")

    first_model = models[0].get("id")
    if not first_model:
        raise RuntimeError("First model in /v1/models has no id field")

    return str(first_model)


# ============================================================
# Prompt helpers
# ============================================================


def build_user_prompt(
    prefix: str,
    filler_word: str,
    approx_prompt_tokens: int,
    words_per_line: int,
) -> str:
    repeated_line = " ".join([filler_word] * words_per_line)
    full_lines, tail_words = divmod(approx_prompt_tokens, words_per_line)

    lines = [repeated_line] * full_lines
    if tail_words:
        lines.append(" ".join([filler_word] * tail_words))

    filler = "\n".join(lines)
    if filler:
        return f"{prefix}\n\n{filler}"
    return prefix


# ============================================================
# Formatting helpers
# ============================================================


def shorten_text(text: str, limit: int = 140) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 3]}..."


def extract_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8")
    except Exception:
        return str(exc)

    if not raw:
        return str(exc)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw

    error_value = parsed.get("error")
    if isinstance(error_value, dict):
        detail = error_value.get("message")
        if detail:
            return str(detail)

    if error_value:
        return str(error_value)

    return raw


def format_int(value: int | None) -> str:
    if value is None:
        return "-"
    return f"{value:,}"


def format_latency(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.1f} ms"


def format_tps(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.2f} tok/s"


def format_status(ok: bool) -> str:
    if ok:
        return _c("PASS", "green", "bold")
    return _c("FAIL", "red", "bold")


def divider(char: str = "─", width: int = 76) -> str:
    return _c(char * width, "dim")


def print_header(title: str) -> None:
    print()
    print(_c("═" * 76, "cyan"))
    print(_c(f"  {title}", "cyan", "bold"))
    print(_c("═" * 76, "cyan"))


def print_kv(label: str, value: Any) -> None:
    print(f"{label:<22}: {value}")


def print_probe_start(index: int, requested: int) -> None:
    print(divider())
    label = _c(f"Probe #{index}", "bold")
    tokens = _c(f"{requested:,} tokens", "yellow")
    print(f"  {label}  →  Sending {tokens} …")


def print_result_card(index: int, result: ProbeResult) -> None:
    status = format_status(result.ok)
    print(f"  Status   : {status}")
    print_kv("  Requested", format_int(result.requested_prompt_tokens) + " tokens")
    print_kv("  Actual   ", format_int(result.actual_prompt_tokens) + " tokens")
    print_kv("  Latency  ", format_latency(result.avg_latency_ms))
    print_kv("  Tok/s    ", format_tps(result.tokens_per_second))
    print_kv(
        "  Usage    ",
        (f"prompt={format_int(result.actual_prompt_tokens)}  " f"completion={format_int(result.completion_tokens)}  " f"total={format_int(result.total_tokens)}"),
    )
    if not result.ok:
        err_line = result.error or "-"
        http = result.status_code if result.status_code is not None else "-"
        print(f"  {_c('Error', 'red')}    : HTTP {http} — {_c(err_line, 'red')}")
    print()


def print_summary(
    best_success: ProbeResult | None,
    first_failure: ProbeResult | None,
    total_probes: int,
) -> None:
    print_header("SUMMARY")
    print_kv("  Total probes", total_probes)
    print()

    # ── Best success row ──
    print(_c("  Best success", "green", "bold"))
    print(divider())
    if best_success is not None:
        print_kv("  Requested", format_int(best_success.requested_prompt_tokens) + " tokens")
        print_kv("  Actual   ", format_int(best_success.actual_prompt_tokens) + " tokens")
        print_kv("  Latency  ", format_latency(best_success.avg_latency_ms))
        print_kv("  Tok/s    ", format_tps(best_success.tokens_per_second))
    else:
        print(_c("  No successful probes.", "red"))

    print()

    # ── First failure row ──
    print(_c("  First failure", "red", "bold"))
    print(divider())
    if first_failure is not None:
        http = first_failure.status_code if first_failure.status_code is not None else "-"
        print_kv("  Requested", format_int(first_failure.requested_prompt_tokens) + " tokens")
        print_kv("  HTTP     ", http)
        print_kv("  Error    ", _c(first_failure.error or "-", "red"))
    else:
        print(_c("  No failures recorded within test range.", "green"))

    print()

    # ── Gap ──
    if best_success and first_failure:
        gap = first_failure.requested_prompt_tokens - best_success.requested_prompt_tokens
        print(_c(f"  Gap (last success <-> first failure): {gap:,} tokens", "yellow", "bold"))

    print()


def print_runtime_config(args: argparse.Namespace, api_root: str, model: str) -> None:
    print_header("RUNTIME CONFIG")
    print_kv("API root", api_root)
    print_kv("Model", model)
    print_kv("Start prompt", format_int(args.start_prompt_tokens))
    print_kv("Step prompt", format_int(args.step_prompt_tokens))
    print_kv("Max prompt", format_int(args.max_prompt_tokens))
    print_kv("Binary step", format_int(args.binary_search_step))
    print_kv("Attempts per size", args.attempts_per_size)
    print_kv("Max completion", format_int(args.max_tokens))
    print_kv("Timeout", f"{args.timeout} s")
    print_kv("Output JSONL", args.output_jsonl or "-")
    print_kv("Binary search", "Off" if args.skip_binary_search else "On")
    print_kv("Verbose", "On" if args.verbose else "Off")
    print()


def print_phase(title: str, extra: str = "") -> None:
    print_header(title)
    if extra:
        print(extra)
        print()


# ============================================================
# Persistence
# ============================================================


def write_jsonl(path: str, result: ProbeResult) -> None:
    if not path:
        return

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(result), ensure_ascii=True) + "\n")


# ============================================================
# Probe logic
# ============================================================


def run_probe(
    args: argparse.Namespace,
    api_root: str,
    model: str,
    requested_prompt_tokens: int,
) -> ProbeResult:
    prompt = build_user_prompt(
        prefix=args.user_prefix,
        filler_word=args.filler_word,
        approx_prompt_tokens=requested_prompt_tokens,
        words_per_line=args.words_per_line,
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": args.system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": False,
    }

    prompt_token_values: list[int] = []
    completion_token_values: list[int] = []
    total_token_values: list[int] = []
    latency_values: list[float] = []
    response_preview = ""

    for _ in range(args.attempts_per_size):
        started_at = time.perf_counter()

        try:
            response = http_request(
                method="POST",
                url=f"{api_root}/chat/completions",
                api_key=args.api_key,
                timeout=args.timeout,
                payload=payload,
            )
        except urllib.error.HTTPError as exc:
            latency_ms = (time.perf_counter() - started_at) * 1000
            return ProbeResult(
                requested_prompt_tokens=requested_prompt_tokens,
                actual_prompt_tokens=max(prompt_token_values) if prompt_token_values else None,
                completion_tokens=max(completion_token_values) if completion_token_values else None,
                total_tokens=max(total_token_values) if total_token_values else None,
                tokens_per_second=None,
                avg_latency_ms=latency_ms,
                attempts=len(latency_values) + 1,
                ok=False,
                status_code=exc.code,
                error=shorten_text(extract_error_message(exc)),
            )
        except urllib.error.URLError as exc:
            latency_ms = (time.perf_counter() - started_at) * 1000
            return ProbeResult(
                requested_prompt_tokens=requested_prompt_tokens,
                actual_prompt_tokens=max(prompt_token_values) if prompt_token_values else None,
                completion_tokens=max(completion_token_values) if completion_token_values else None,
                total_tokens=max(total_token_values) if total_token_values else None,
                tokens_per_second=None,
                avg_latency_ms=latency_ms,
                attempts=len(latency_values) + 1,
                ok=False,
                status_code=None,
                error=shorten_text(str(exc.reason)),
            )

        latency_values.append((time.perf_counter() - started_at) * 1000)

        usage = response.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

        if isinstance(prompt_tokens, int):
            prompt_token_values.append(prompt_tokens)
        if isinstance(completion_tokens, int):
            completion_token_values.append(completion_tokens)
        if isinstance(total_tokens, int):
            total_token_values.append(total_tokens)

        if args.verbose:
            choices = response.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                response_preview = shorten_text(str(content).strip().replace("\n", " "), limit=120)

    if args.verbose and response_preview:
        print_kv("Response preview", response_preview)
        print()

    avg_latency_ms = sum(latency_values) / len(latency_values)

    _ct = max(completion_token_values) if completion_token_values else None
    _tps = (_ct / (avg_latency_ms / 1000.0)) if (_ct is not None and avg_latency_ms > 0) else None

    return ProbeResult(
        requested_prompt_tokens=requested_prompt_tokens,
        actual_prompt_tokens=max(prompt_token_values) if prompt_token_values else None,
        completion_tokens=_ct,
        total_tokens=max(total_token_values) if total_token_values else None,
        tokens_per_second=_tps,
        avg_latency_ms=avg_latency_ms,
        attempts=args.attempts_per_size,
        ok=True,
        status_code=200,
        error=None,
    )


def align_candidate(value: int, step: int, lower_bound: int, upper_bound: int) -> int:
    aligned = (value // step) * step

    if aligned <= lower_bound:
        aligned = lower_bound + step
    if aligned >= upper_bound:
        aligned = upper_bound - step

    return aligned


# ============================================================
# Main
# ============================================================


def main() -> int:
    args = parse_args()
    api_root = normalize_api_root(args.base_url)

    try:
        model = resolve_model(args, api_root)
    except Exception as exc:
        print_header("ERROR WHEN INIT")
        print(f"Cannot resolve model: {exc}", file=sys.stderr)
        return 1

    print_runtime_config(args, api_root, model)
    print_phase(
        "PHASE 1: RAMP-UP",
        (f"   Start= {args.start_prompt_tokens:,} tokens.\n" f"   Step = {args.step_prompt_tokens:,} tokens.\n" f"   Max  = {args.max_prompt_tokens:,} tokens.\n"),
    )

    best_success: ProbeResult | None = None
    first_failure: ProbeResult | None = None
    requested = args.start_prompt_tokens
    probe_index = 0

    while requested <= args.max_prompt_tokens:
        probe_index += 1
        print_probe_start(probe_index, requested)
        result = run_probe(args, api_root, model, requested)
        print_result_card(probe_index, result)

        if result.ok:
            best_success = result
            requested += args.step_prompt_tokens
            continue

        first_failure = result
        break

    if (
        not args.skip_binary_search
        and best_success is not None
        and first_failure is not None
        and first_failure.requested_prompt_tokens - best_success.requested_prompt_tokens > args.binary_search_step
    ):
        print_phase(
            "PHASE 2: BINARY SEARCH",
            (
                f"   Refine range = {best_success.requested_prompt_tokens:,} - {first_failure.requested_prompt_tokens:,} tokens.\n"
                f"   Step         = {args.binary_search_step:,} tokens."
            ),
        )

        low = best_success.requested_prompt_tokens
        high = first_failure.requested_prompt_tokens

        while high - low > args.binary_search_step:
            mid = align_candidate(
                value=(low + high) // 2,
                step=args.binary_search_step,
                lower_bound=low,
                upper_bound=high,
            )

            probe_index += 1
            print_probe_start(probe_index, mid)
            result = run_probe(args, api_root, model, mid)
            print_result_card(probe_index, result)

            if result.ok:
                best_success = result
                low = result.requested_prompt_tokens
            else:
                first_failure = result
                high = result.requested_prompt_tokens

    print_summary(
        best_success=best_success,
        first_failure=first_failure,
        total_probes=probe_index,
    )

    return 0 if best_success is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())