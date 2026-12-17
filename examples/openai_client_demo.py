"""Use the router from the official OpenAI Python library by changing only `base_url`.

Start the API first (from backend/):  python -m uvicorn app.main:app
Then run:                             python examples/openai_client_demo.py

Environment variables (all optional):
  ROUTER_URL       default http://localhost:8000/v1
  GATEWAY_API_KEY  the key your server requires (not needed in mock mode)
"""

import os

import openai
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("ROUTER_URL", "http://localhost:8000/v1"),
    api_key=os.getenv("GATEWAY_API_KEY", "not-needed-in-mock-mode"),
)

CASES = [
    ("Low risk (default)", "Summarise the main risks in this contract.", None),
    ("High risk", "Is this clause enforceable in court?", "high"),
]


def ask(prompt: str, risk: str | None):
    return client.chat.completions.create(
        model="gpt-4o",  # ignored: the router picks the model
        messages=[{"role": "user", "content": prompt}],
        extra_headers={"x-router-risk": risk} if risk else None,
    )


def main() -> None:
    total = 0.0
    for label, prompt, risk in CASES:
        completion = ask(prompt, risk)
        info = completion.model_extra["router"]  # the router's explanation
        total += info["cost_usd"]
        print(f"\n{label}")
        print("  asked for : gpt-4o")
        print(f"  answered  : {completion.model}  ({info['routing_mode']})")
        print(f"  cost      : ${info['cost_usd']:.6f}  escalations: {info['escalations']}")
        print(f"  why       : {info['reason']}")
    print(f"\nTotal cost: ${total:.6f}")

    # Unsupported features fail with a normal, catchable OpenAI error.
    try:
        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
        )
    except openai.BadRequestError as error:
        print(f"\nStreaming is refused cleanly: {error.message}")


if __name__ == "__main__":
    main()