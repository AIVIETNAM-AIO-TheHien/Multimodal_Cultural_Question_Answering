"""Vietnamese reference material for the manual annotation UI."""

import hashlib
import json
from pathlib import Path
from typing import Mapping

import streamlit as st

_LOOKUP_PATH = Path(__file__).with_name("label_guide_vi.json")
_TRANSLATIONS_PATH = Path(__file__).with_name("question_translations_vi.json")
_EVIDENCE_GROUP = "Căn cứ (A và B)"


def render_label_lookup(pass_name: str, labels: Mapping[str, str], *, context: str) -> None:
    """Show the requested pass's options and reuse Pass A evidence in Pass B."""
    lookup = json.loads(_LOOKUP_PATH.read_text(encoding="utf-8"))
    sections = lookup[pass_name]
    if pass_name == "B":
        sections = {**sections, _EVIDENCE_GROUP: lookup["A"][_EVIDENCE_GROUP]}

    with st.expander(f"Tra nhãn Pass {pass_name}"):
        group = st.selectbox("Nhóm nhãn", tuple(sections), key=f"{context}_label_lookup_{pass_name}")
        rows = ["| Mã gốc | Tiếng Việt | Khi nào dùng | Ví dụ |", "| --- | --- | --- | --- |"]
        for code, usage, example in sections[group]:
            cells = (f"`{code}`", labels[code], usage, example)
            rows.append("| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |")
        st.markdown("\n".join(rows))


def render_question(question: str, batch: str) -> None:
    """Show the original and, for Train pilots, a local translation of the exact question."""
    st.markdown("**Câu hỏi (nguyên văn)**")
    st.text(question)

    if batch not in ("pilot_round_1", "pilot_round_2"):
        return
    try:
        translations = json.loads(_TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(translations, dict):
        return

    key = hashlib.sha256(question.encode("utf-8")).hexdigest()
    translation = translations.get(key)
    if isinstance(translation, str) and translation.strip():
        st.markdown("**Bản dịch tiếng Việt (tham khảo)**")
        st.text(translation)
