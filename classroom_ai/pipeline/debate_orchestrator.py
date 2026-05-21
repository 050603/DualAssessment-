from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from classroom_ai.llm.base import BaseLLM


@dataclass(frozen=True)
class DebateRoundResult:
    converged: bool
    rounds: int
    updated_reasons: dict[str, str]


def run_debate(
    high_score_reason: str,
    low_score_reason: str,
    llm: BaseLLM | None = None,
    llm_config: dict[str, Any] | None = None,
    max_rounds: int = 2,
) -> DebateRoundResult:
    """Run a reconciliation debate and produce unified reasons."""

    reasons = {
        "high_score_model": high_score_reason,
        "low_score_model": low_score_reason,
    }
    converged = _normalize(high_score_reason) == _normalize(low_score_reason)
    neutral_reason = ""
    rounds = 0

    while not converged and rounds < max_rounds:
        rounds += 1
        if llm is not None:
            prompt = (
                "现有两个不一致的评价理由，请重新审视并完成最终裁决。\n\n"
                f"理由A（高分派）：{high_score_reason}\n"
                f"理由B（低分派）：{low_score_reason}\n\n"
                "请给出一个唯一、中立且融合双方合理视角的最终裁决理由。"
            )
            messages = [
                {"role": "system", "content": "你是课堂评价仲裁员，目标是消解分歧并输出单一高质量裁决理由。"},
                {"role": "user", "content": prompt},
            ]
            cfg = llm_config or {}
            response = llm.generate(
                messages=messages,
                temperature=float(cfg.get("temperature", 0.2)),
                max_tokens=int(cfg.get("max_tokens", 512)),
            )
            neutral_reason = (response.text or "").strip()
            if neutral_reason:
                reasons["high_score_model"] = neutral_reason
                reasons["low_score_model"] = neutral_reason
                converged = True
                break

        reasons["high_score_model"] = (
            f"参考另一位AI专家的质疑后复核：{high_score_reason}；同时关注反方观点：{low_score_reason}"
        )
        reasons["low_score_model"] = (
            f"参考另一位AI专家的支持后复核：{low_score_reason}；同时吸收正方证据：{high_score_reason}"
        )
        converged = rounds >= max_rounds

    return DebateRoundResult(converged=converged, rounds=rounds, updated_reasons=reasons)


def _normalize(text: str) -> str:
    return "".join(ch for ch in text.lower().strip() if ch.isalnum())
