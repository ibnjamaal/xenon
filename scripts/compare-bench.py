#!/usr/bin/env python3
"""Client-side speed comparison: time-to-first-token + decode rate over
streaming SSE, identical methodology for any OpenAI-compatible endpoint
(halogen :8731, xenon engine :18736, ...).

Usage:
  python3 compare-bench.py --url http://127.0.0.1:8731 --model <id> [--tokens 128]

Methodology notes:
  * TTFT = wall time from request send to the first SSE chunk carrying
    content (includes queueing, template render, prefill, first sample).
  * decode rate = (chunks_after_first) / (wall from first to last content
    chunk). Chunk granularity makes this an approximation of token rate;
    it is the SAME approximation for both servers, so the comparison is
    fair. Server-reported usage (if present in the final chunk) is printed
    alongside as a cross-check.
  * temperature 0, fixed seed, fixed prompt => deterministic output.
"""
import argparse
import json
import sys
import time
import urllib.request

PROMPT = ("Explain in detail how large language models work, from tokenization "
          "to sampling, covering attention mechanisms, feed-forward layers, "
          "and how the model produces coherent text step by step with thorough "
          "examples.")


def sse_stream(url, payload, timeout=600):
    """Yield (t_arrival, parsed_chunk_or_raw) for each SSE data line."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\n").rstrip("\r")
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                yield time.monotonic(), None
                continue
            try:
                yield time.monotonic(), json.loads(data)
            except json.JSONDecodeError:
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:8731")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    label = args.label or args.model

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": args.tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
    }

    t_send = time.monotonic()
    first_content_t = None
    last_content_t = None
    n_chunks = 0
    n_chars = 0
    text_preview = ""
    usage = None
    finish = None

    try:
        for t, chunk in sse_stream(args.url.rstrip("/") + "/v1/chat/completions", payload):
            if chunk is None:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if choices[0].get("finish_reason"):
                finish = choices[0]["finish_reason"]
            if content:
                n_chars += len(content)
                if not text_preview:
                    text_preview = content[:60]
                if first_content_t is None:
                    first_content_t = t
                last_content_t = t
                n_chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] REQUEST FAILED: {e}", file=sys.stderr)
        return 1

    total_wall = (last_content_t or t_send) - t_send
    ttft = (first_content_t - t_send) if first_content_t else None
    decode_span = (last_content_t - first_content_t) if (first_content_t and last_content_t and n_chunks > 1) else None
    rate = (n_chunks - 1) / decode_span if decode_span else None

    print(f"[{label}] chunks={n_chunks} chars={n_chars} finish={finish}")
    print(f"[{label}] ttft_s={ttft if ttft is None else round(ttft, 3)} "
          f"total_wall_s={round(total_wall, 3)}")
    if rate is not None:
        print(f"[{label}] client_decode_rate_chunks_per_s={round(rate, 1)} "
              f"(chunk-level approximation)")
    if usage:
        print(f"[{label}] server_usage={json.dumps(usage)}")
    print(f"[{label}] text_preview={text_preview!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())