"""Smoke test: repo-native endpoint/model path from A4S_update/spec_result_generation.py.

Repo config under test:
  MODEL   = "claude-3-5-sonnet-20241022"
  BASEURL = "https://api.anthropic.com/v1/"
  client  = OpenAI-compatible SDK (AsyncOpenAI in repo; sync here), temperature=0
Only change vs repo script: API key injected from env (repo hardcodes API_KEY="").
"""
import os
import sys
import traceback

from openai import OpenAI

MODEL = "claude-3-5-sonnet-20241022"
BASEURL = "https://api.anthropic.com/v1/"


def main() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("BLOCKER: ANTHROPIC_API_KEY not set in environment")
        return 2
    print(f"key present: prefix={api_key[:7]}... len={len(api_key)}")
    client = OpenAI(api_key=api_key, base_url=BASEURL)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: SMOKE_OK"}],
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip()
        print(f"SUCCESS: model={MODEL} endpoint={BASEURL} response={text!r}")
        return 0
    except Exception as e:
        print(f"FAILURE: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())