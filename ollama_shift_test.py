#!/usr/bin/env python3
"""Does Ollama drop part of your chat when the context window is full?

Checks the claims in the EdgeLayer post "Keep fewer pages". Needs only Python
and a running Ollama. Light on a laptop: a 0.6B model and a small window.

    ollama pull qwen3:0.6b
    python ollama_shift_test.py            # or: --model <another text model>
"""
import argparse, json, sys, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3:0.6b")
ap.add_argument("--host", default="http://localhost:11434")
args = ap.parse_args()

SMALL, BIG = 1024, 8192          # the small window overflows; the big one is the control
CODE = "4821"
ASK = "What is the access code? Reply with the number only."
FILL = "The meeting covered budgets, hiring, travel plans and the office move. "


def call(path, body=None):
    req = urllib.request.Request(args.host + path,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            text = json.loads(text).get("error", text)
        except ValueError:
            pass
        return {"error": f"HTTP {e.code}: {text}"}
    except urllib.error.URLError as e:
        sys.exit(f"Can't reach Ollama at {args.host} ({e.reason}). Is it running?")


THINK = True   # send "think": false until a model says it doesn't support the option


def chat(messages, num_ctx, num_predict=30, **flags):
    global THINK
    body = {"model": args.model, "messages": messages, "stream": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0, "seed": 0}, **flags}
    if THINK:
        r = call("/api/chat", {**body, "think": False})
        if "think" not in r.get("error", ""):
            return r
        THINK = False
    return call("/api/chat", body)


def show(label, r):
    if "error" in r:
        print(f"  {label:<26} ERROR  {r['error'][:140]}")
        return
    ans = " ".join(r["message"]["content"].split())[:60]
    print(f"  {label:<26} read {r.get('prompt_eval_count', 0):>5} + wrote {r.get('eval_count', 0):>5} tokens"
          f" | stopped: {r.get('done_reason')} | {ans!r}")


results = []


def verdict(claim, ok, why=""):
    word = "INCONCLUSIVE" if ok is None else "CONFIRMED" if ok else "NOT CONFIRMED"
    results.append((word, claim))
    print(f"  -> {word}: {claim}{' (' + why + ')' if why else ''}\n")


def overflow_test(title, messages, claim):
    print(title)
    full = chat(messages, BIG)
    cut = chat(messages, SMALL)
    strict = chat(messages, SMALL, truncate=False, shift=False)
    show(f"big window ({BIG})", full)
    show(f"small window ({SMALL})", cut)
    show("  + truncate: false", strict)
    if "error" in full or "error" in cut:
        verdict(claim, None, "a request failed")
    else:
        n_full, n_cut = full["prompt_eval_count"], cut["prompt_eval_count"]
        if n_full <= SMALL:
            verdict(claim, None, "the text was too short to overflow the window")
        else:
            knew, knows = CODE in full["message"]["content"], CODE in cut["message"]["content"]
            verdict(claim, n_cut <= SMALL, f"{n_full - n_cut} of {n_full} tokens gone, no error; "
                    f"code found: big window {'yes' if knew else 'no'}, small window {'yes' if knows else 'no'}")
    verdict('"truncate": false gives an error instead', "error" in strict)


print(f"Ollama {call('/api/version').get('version')} | model {args.model}\n")
r = call("/api/show", {"model": args.model})
if "error" in r:
    sys.exit(f"{r['error']}\nRun: ollama pull {args.model}")
if "vision" in r.get("capabilities", []):
    print("Note: this model reads images. Ollama doesn't shift the window for those, so use a text-only model.\n")

secret = f"Please remember this: the access code is {CODE}. "

chat_log = [{"role": "user", "content": secret}, {"role": "assistant", "content": "Noted."}]
for i in range(8):
    chat_log += [{"role": "user", "content": f"Note {i + 1}. " + FILL * 14}, {"role": "assistant", "content": "Noted."}]
overflow_test("TEST 1: a long chat. The code is in the first message.",
              chat_log + [{"role": "user", "content": ASK}],
              "old messages are dropped by default")

overflow_test("TEST 2: one long message. The code is at its start.",
              [{"role": "user", "content": secret + FILL * 110 + ASK}],
              "a prompt that is too long is cut by default")

print("TEST 3: the window fills up in the middle of an answer.")
story = [{"role": "user", "content": FILL * 50 + "Now count from 1 to 2000, one number per line. Don't stop early and don't skip any."}]
default = chat(story, SMALL, num_predict=1500)
noshift = chat(story, SMALL, num_predict=1500, shift=False)
show("default", default)
show("shift: false", noshift)
if "error" in default or "error" in noshift:
    verdict("the window shifts and the answer carries on by default", None, "a request failed")
else:
    total = default["prompt_eval_count"] + default["eval_count"]
    total_ns = noshift["prompt_eval_count"] + noshift["eval_count"]
    if total <= SMALL and default.get("done_reason") == "stop":
        verdict("the window shifts and the answer carries on by default", None,
                "the model finished before the window was full; try another model")
    else:
        verdict("the window shifts and the answer carries on by default", total > SMALL,
                f"{total} tokens went through a {SMALL}-token window")
        verdict('"shift": false stops the answer when the window is full',
                total_ns <= SMALL and noshift.get("done_reason") == "length", f"{total_ns} tokens")

print("SUMMARY")
for word, claim in results:
    print(f"  {word:<14} {claim}")
