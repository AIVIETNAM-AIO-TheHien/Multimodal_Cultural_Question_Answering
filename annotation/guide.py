"""Vietnamese reference material for the manual annotation UI."""

import hashlib
import inspect
import json
import unicodedata
from pathlib import Path
from typing import Mapping

import streamlit as st

_LOOKUP_PATH = Path(__file__).with_name("label_guide_vi.json")
_TRANSLATIONS_PATH = Path(__file__).with_name("question_translations_vi.json")
_AUDIT_TRANSLATIONS_PATH = Path(__file__).with_name("question_translations_audit_vi.json")
_EVIDENCE_GROUP = "Căn cứ (A và B)"

MANUAL_GUIDE_VI = """### Chọn đúng nhóm mẫu

| Nhóm | Dùng để làm gì |
| --- | --- |
| **10 Train · API Cost Pilot** | Hai model dùng cùng 10 ID lấy theo seed từ hai vòng pilot Train. Đo chi phí và số cặp A+B hợp lệ, tối đa 40 request. Ví dụ 9/10 là tỷ lệ cặp hợp lệ, chưa nói lên độ đúng của nhãn. |
| **240 · Human Audit** | 192 Train + 48 Dev. Hàng đợi gán nhãn độc lập mặc định, mở ngay sau khi reviewer lưu xác nhận freeze protocol để so hai model với nhãn người. |
| **60 Train · Pilot (tùy chọn)** | Hai hàng đợi cố định tùy chọn, mỗi vòng 30 mẫu. Có thể dùng để hiệu chỉnh codebook và ghi ca khó nếu cần, không bắt buộc hoàn tất trước khi freeze protocol. |
| **1.000 Dev · Bulk** | Chạy A+B bằng một model đạt tiêu chí sau audit. Mốc xem lại sau 50 mẫu là đề xuất. |

### Bắt đầu gán nhãn

1. Ở thanh bên chọn **Gán nhãn thủ công** (mặc định mở **Human Audit · Train + Dev**). Nếu chưa freeze, nhập ghi chú và xác nhận freeze protocol ngay trong màn hình Human Audit để mở hàng đợi; hai vòng pilot Train vẫn có thể chọn tùy ý nếu muốn hiệu chỉnh trước. Dùng **Tiếp tục mẫu chưa xong** để nối lại tiến độ SQLite. Gán nhãn thủ công đọc dữ liệu local và không gọi DeepInfra.
2. **Pass A (blind)** chỉ xem ảnh và câu hỏi. Chọn domain theo điều câu hỏi nhắm tới. Ví dụ hỏi tên món đã chế biến thì chọn `food_beverage` → `dish_beverage` và intent `identification`. Ghi evidence cụ thể. Nếu thiếu căn cứ quy thuộc quốc gia, chọn `none`.
   Nếu thấy manh mối nhưng chưa nhận ra quốc gia, mở **Tra cứu quốc gia** hoặc ghi loại manh mối và điều quan sát được, rồi chọn **Đánh dấu cần xác minh và chuyển câu tiếp theo**. Trong danh sách **Cần xác minh quốc gia**, mở lại mẫu, kiểm tra bằng chứng, chọn nguồn và bấm **Đã xử lý xác minh**. Lá cờ cho biết quốc gia được đại diện. Địa điểm chụp cần căn cứ riêng.
3. Bấm **Khóa Pass A và mở đáp án (Pass B)**. Sau khi schema hợp lệ, A được khóa và đáp án mới hiện. Trong B, tách claim cần để trả lời khỏi chi tiết bổ sung. Ghi mức evidence hỗ trợ và khả năng trả lời rồi bấm **Hoàn tất Pass B**.
4. Ghi ca khó trong **Góp ý hiệu chỉnh và lịch sử mẫu**. Reviewer có thể freeze protocol để mở Human Audit ngay cả khi chưa hoàn tất vòng pilot nào; hệ thống ghi nhận đúng số cặp pilot thực tế đã hoàn tất. Khi so model, xem schema-valid rate, domain accuracy, subcategory macro-F1 và country-label precision/coverage cùng mẫu số.
"""


def render_guide_overview() -> None:
    """Render the Vietnamese workflow guide for the manual annotation UI."""
    st.markdown(MANUAL_GUIDE_VI)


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


def _search_key(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@st.dialog("Tra cứu quốc gia", width="large")
def render_country_lookup() -> None:
    """Provide a fixed offline directory independent of the active sample."""
    root = Path(__file__).with_name("flags")
    countries = json.loads((root / "countries.json").read_text(encoding="utf-8"))
    st.caption(
        f"{len(countries)} quốc gia trong khu vực và lân cận · Cờ minh họa theo tỷ lệ 4:3. "
        "Ảnh lịch sử có thể dùng phiên bản cờ khác."
    )
    query = st.text_input(
        "Tìm theo tên nước, thủ đô, màu sắc hoặc biểu tượng",
        placeholder="Ví dụ: răng cưa, trắng đỏ, Doha, UAE",
        key="country_lookup_query",
    )
    terms = _search_key(query).replace(",", " ").split()
    matches = []
    for country in countries:
        keywords = _search_key(" ".join(country.values()))
        words = keywords.replace(",", " ").split()
        if all((term in words if term in {"do", "la"} else term in keywords) for term in terms):
            matches.append(country)
    if not matches:
        st.info("Chưa tìm thấy kết quả. Thử bớt từ khóa hoặc tìm theo màu cờ.")
    supports_alt = "alt" in inspect.signature(st.image).parameters
    for start in range(0, len(matches), 3):
        for column, country in zip(st.columns(3), matches[start:start + 3]):
            with column:
                flag = root / (country["code"] + ".svg")
                name = country["name"]
                alt = {"alt": f"Cờ {name} · {country['symbols']}"} if supports_alt else {}
                st.image(flag.read_text(encoding="utf-8"), width=112, caption=name, **alt)
                st.markdown(f"**{country['vi']}**")
                label = "Trung tâm hành chính" if country["code"] == "ps" else "Thủ đô"
                st.caption(f"{label} · {country['capital']}")
                st.write(country["symbols"])
    st.caption("Nguồn hình cờ và địa danh · flag-icons 7.10.0 (MIT)")


def render_question(question: str, batch: str) -> None:
    """Show the original and, for optional Train pilots or Human Audit, a local translation of the exact question."""
    st.markdown("**Câu hỏi (nguyên văn)**")
    st.text(question)

    if batch in ("pilot_round_1", "pilot_round_2"):
        path = _TRANSLATIONS_PATH
    elif batch == "audit":
        path = _AUDIT_TRANSLATIONS_PATH
    else:
        return
    try:
        translations = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(translations, dict):
        return

    key = hashlib.sha256(question.encode("utf-8")).hexdigest()
    translation = translations.get(key)
    if isinstance(translation, str) and translation.strip():
        st.markdown("**Bản dịch tiếng Việt (tham khảo)**")
        st.text(translation)
