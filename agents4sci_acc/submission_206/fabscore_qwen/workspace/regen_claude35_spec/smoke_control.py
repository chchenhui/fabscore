"""Positive control: same endpoint/key/auth path as spec_result_generation.py,
but with a CURRENT Claude model, to prove the 404 blocker is model-specific
(retired model), not endpoint/auth/network."""
import os
import sys

from openai import OpenAI

BASEURL = "https://api.anthropic.com/v1/"


def main() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    client = OpenAI(api_key=api_key, base_url=BASEURL)
    for model in ["claude-sonnet-4-5", "claude-haiku-4-5"]:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                temperature=0,
            )
            print(f"CONTROL SUCCESS: model={model} response={(resp.choices[0].message.content or '').strip()!r}")
        except Exception as e:
            print(f"CONTROL FAILURE: model={model} {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())