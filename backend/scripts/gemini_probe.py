"""Manual Gemini free-tier diagnostic probe (never prints API keys or burns bulk quota)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.services.llm.gemini_provider import (  # noqa: E402
    _extract_finish_reason,
    _extract_usage,
    sanitize_gemini_error_message,
)


class _ProbePingSchema(BaseModel):
    ok: bool
    note: str


def _print_probe_result(
    *,
    label: str,
    model: str,
    client: genai.Client,
    contents: str,
    config: types.GenerateContentConfig,
    api_key: str,
) -> None:
    print(f"\n=== Probe: {label} (model={model}) ===")
    try:
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        usage, thoughts_tokens = _extract_usage(resp, 0.0)
        finish_reason = _extract_finish_reason(resp)
        parsed = getattr(resp, "parsed", None)
        text = getattr(resp, "text", None)
        print(
            f"status=OK finish_reason={finish_reason} "
            f"prompt_tokens={usage.prompt_tokens} thoughts_tokens={thoughts_tokens} "
            f"completion_tokens={usage.completion_tokens} total_tokens={usage.total_tokens}"
        )
        print(f"parsed={parsed!r}")
        print(f"text={text!r}")
    except errors.APIError as exc:
        code = int(getattr(exc, "code", 0) or 0)
        raw_msg = str(getattr(exc, "message", None) or getattr(exc, "status", None) or exc)
        safe_msg = sanitize_gemini_error_message(raw_msg, api_key)
        print(f"status=APIError code={code} message={safe_msg}")
    except Exception as exc:  # noqa: BLE001
        safe_msg = sanitize_gemini_error_message(str(exc), api_key)
        print(f"status=Error type={type(exc).__name__} message={safe_msg}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose Gemini API model availability and structured JSON output.")
    parser.add_argument("--model", help="Override GEMINI_MODEL from env/settings.")
    parser.add_argument(
        "--with-low-schema",
        action="store_true",
        help="Also run one minimal ThinkingLevel.LOW + tiny Pydantic schema probe.",
    )
    parser.add_argument(
        "--test-minimal",
        action="store_true",
        help="Also probe whether ThinkingLevel.MINIMAL is accepted by the target model.",
    )
    args = parser.parse_args()

    settings = get_settings()
    api_key = settings.resolved_gemini_api_key()
    target_model = (args.model or settings.gemini_model).strip()
    fallbacks = settings.gemini_fallback_model_list

    if not api_key:
        print("ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Configure backend/.env first.")
        return 1

    print(f"Configured primary model : {target_model}")
    print(f"Configured fallbacks     : {fallbacks or ['(none)']}")
    print("API key                  : [REDACTED]")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=settings.gemini_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    print("\n=== Available Gemini models ===")
    try:
        listed: list[str] = []
        for m in client.models.list():
            name = str(getattr(m, "name", "") or "")
            if name:
                listed.append(name)
        gemini_names = [n for n in listed if "gemini" in n.lower() or "gemma" in n.lower()]
        for n in gemini_names:
            print(f"  - {n}")
        stripped = {n.removeprefix("models/") for n in listed}
        print(f"Primary reachable?       : {target_model in stripped}")
        for fb in fallbacks:
            print(f"Fallback {fb!r} reachable? : {fb in stripped}")
    except Exception as exc:  # noqa: BLE001
        print(f"models.list() failed: {sanitize_gemini_error_message(str(exc), api_key)}")

    _print_probe_result(
        label="plain JSON (thinking_budget=0 / no thinking)",
        model=target_model,
        client=client,
        contents='Return valid JSON object: {"ok": true, "note": "pong"}',
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=256,
            thinking_config=types.ThinkingConfig(
                thinking_budget=0,
                include_thoughts=False,
            ),
        ),
        api_key=api_key,
    )

    if args.test_minimal:
        _print_probe_result(
            label="ThinkingLevel.MINIMAL + plain JSON",
            model=target_model,
            client=client,
            contents='Return valid JSON object: {"ok": true, "note": "minimal"}',
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=256,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                    include_thoughts=False,
                ),
            ),
            api_key=api_key,
        )

    if args.with_low_schema:
        _print_probe_result(
            label="ThinkingLevel.LOW + tiny Pydantic schema",
            model=target_model,
            client=client,
            contents='Respond with JSON matching schema: ok=true, note="low-schema"',
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_ProbePingSchema,
                temperature=0.0,
                max_output_tokens=512,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW,
                    include_thoughts=False,
                ),
            ),
            api_key=api_key,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
