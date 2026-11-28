"""Reconstruction of the 2026-10-04 RTX 4090 community "code" sweep (its benchmark.py was trimmed).

Kept from the published method: synthetic repeated code-explanation text, each line tagged with a random
marker (no prefix reuse), temperature 0, reasoning_effort none, 256-token cap, 3 runs per case, one 4K
warm-up with 64 tokens, gen-only case with a 1024 cap, streaming; prompt/decode tok/s from the engine's
timings (prompt_per_second / predicted_per_second), TTFT = first non-empty delta.
The filler wording is ours: the original prompt text is not public.
usage: bench4090.py OUT.json [cases...]   cases: 4096 32768 gen
"""
import json, os, random, statistics, string, sys, time, urllib.request

BASE = "http://127.0.0.1:8080"
KEY = open(os.path.expanduser("~/mi100-work/serve/api_key")).read().strip()
FILLERS = [
    "The function `parse_records(input: &str) -> Result<Vec<Record>, ParseError>` reads the input line by line, "
    "splits every line on commas, trims each field and returns the list of records it could build.",
    "Error handling: `parse_records` must not stop at the first bad line; it collects a `Vec<ParseError>` with the "
    "line numbers and returns it together with the records that were read correctly.",
    "The cache helper `cache_lookup(key: u64) -> Option<&Record>` keeps parsed records in a `HashMap` keyed by the "
    "hash of the source line; an entry lives until the source file changes, and a version mismatch drops it.",
]
QUESTION = "\n\nImplement the code described above."


def make_prompt(chars):
    marker = "".join(random.choices(string.ascii_uppercase + string.digits, k=10))
    body, n = [], 0
    while n < chars:
        body.append(f"[{marker}-{len(body)}] " + random.choice(FILLERS))
        n += len(body[-1])
    return "\n".join(body) + QUESTION


def request(content, max_tokens):
    payload = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
               "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.monotonic(); ttft = None; timings = {}; usage = {}; text = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                d = json.loads(body)
            except ValueError:
                continue
            timings = d.get("timings") or timings
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
    wall = time.monotonic() - t0
    return {"prompt_n": timings.get("prompt_n"), "cached": timings.get("cache_n"),
            "prompt_s": timings.get("prompt_per_second"), "gen_n": usage.get("completion_tokens"),
            "gen_s": timings.get("predicted_per_second"), "draft_n": timings.get("draft_n"),
            "draft_ok": timings.get("draft_n_accepted"), "ttft_s": round(ttft or 0, 3), "wall_s": round(wall, 2),
            "text": "".join(text)[:80]}


def med(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return (round(statistics.median(v), 1), round(min(v), 1), round(max(v), 1)) if v else None


def main():
    out = sys.argv[1]
    cases = sys.argv[2:] or ["4096", "32768", "gen"]
    ratio = 4.0  # chars per token, refined by the warm-up
    wp = make_prompt(4096 * ratio)
    w = request(wp, 64)
    if w["prompt_n"]:
        ratio = len(wp) / w["prompt_n"]  # chars per token of this text
    print("warm-up", w, "chars/token", round(ratio, 3), flush=True)
    res = {"warmup": w, "cases": {}}
    for c in cases:
        rows = []
        for i in range(3):
            if c == "gen":
                content = "[" + "".join(random.choices(string.ascii_uppercase + string.digits, k=10)) + "] " + \
                    "Write a long, detailed Rust module that implements a CSV record parser with error collection " \
                    "and a hash-keyed cache, with doc comments and unit tests. Output only the code."
                r = request(content, 1024)
            else:
                r = request(make_prompt({"4096": 3971, "32768": 31307}[c] * ratio), 256)  # the 4090 report's lengths
            print(c, i, r, flush=True)
            rows.append(r)
        ok = sum(r["draft_ok"] or 0 for r in rows); n = sum(r["draft_n"] or 0 for r in rows)
        res["cases"][c] = {"runs": rows, "prompt_s": med(rows, "prompt_s"), "gen_s": med(rows, "gen_s"),
                           "ttft_s": med(rows, "ttft_s"), "draft": f"{ok}/{n}"}
        print("==", c, res["cases"][c]["prompt_s"], res["cases"][c]["gen_s"], res["cases"][c]["ttft_s"],
              res["cases"][c]["draft"], flush=True)
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)


main()
