import argparse
import sys

from logic import generate_text


def _read_prompt_from_stdin_if_piped() -> str | None:
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data and data.strip():
            return data.strip()
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Run Groq (gpt-oss-120b) from terminal with decoding params."
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt text. If omitted, reads from stdin (pipe) or asks interactively.",
    )

    parser.add_argument("--system", default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max output tokens (API: max_tokens)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (>=0)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top_p (0,1]")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling (optional)")

    args = parser.parse_args()

    prompt = args.prompt
    if not prompt:
        piped = _read_prompt_from_stdin_if_piped()
        if piped:
            prompt = piped
        else:
            prompt = input("Enter prompt: ").strip()

    out = generate_text(
        prompt=prompt,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    print(out)


if __name__ == "__main__":
    main()
