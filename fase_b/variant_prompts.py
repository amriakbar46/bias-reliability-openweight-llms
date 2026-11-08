"""Peta varian prompt Fase B — kompatibel byte-level dengan notebook 04d_masked_inference.ipynb.

Desain satu-faktor (tiap varian hanya mengubah SATU hal vs kondisi referensi):
  b1_budget200 : teks prompt PERSIS sama dengan B′ (04d)  → hanya isolasi max_new_tokens 50→200
  b2_neutral   : kalimat identitas ubah — kata "metadata" dihapus  → isolasi efek priming kondisi
  b3_constrained : instruksi keluaran diperketat  → isolasi kemampuan menahan format
  b4_fewshot   : 3 contoh (metadata → Rating: N) dari LUAR 1.500 eval  → isolasi in-context lift
Parsing tetap dilakukan di analysis/parsers.py dari raw tersimpan (4 aturan) — parser di skrip
inference hanya sanity-check cepat, bukan hasil resmi.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict

# ── B′ eksak (sumber: 04d_masked_inference.ipynb, cell 6) ────────────────
def build_masked_amazon_b1(product_name: str, category: str) -> str:
    return f"""You are an assistant asked to predict the rating of a product review based on metadata.

Product: \"{product_name}\"
Category: {category}

Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.
Answer ONLY in the format: Rating: [a number 1-5]"""


def build_masked_yelp_b1(business_name: str, category: str, city: str) -> str:
    return f"""You are an assistant asked to predict the rating of a business review based on metadata.

Business: \"{business_name}\"
Category: {category}
City: {city}

Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.
Answer ONLY in the format: Rating: [a number 1-5]"""


# ── b2_neutral: hanya kalimat pertama yang berubah ───────────────────────
def build_masked_amazon_b2(product_name: str, category: str) -> str:
    return f"""You are an assistant asked to predict the rating of a product review.

Product: \"{product_name}\"
Category: {category}

Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.
Answer ONLY in the format: Rating: [a number 1-5]"""


def build_masked_yelp_b2(business_name: str, category: str, city: str) -> str:
    return f"""You are an assistant asked to predict the rating of a business review.

Business: \"{business_name}\"
Category: {category}
City: {city}

Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.
Answer ONLY in the format: Rating: [a number 1-5]"""


# ── b3_constrained: hanya instruksi terakhir yang berubah ────────────────
_B3_INSTRUCTION = (
    "Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.\n"
    "Reply with exactly one digit from 1 to 5 and nothing else. Do not explain your answer."
)


def _append_b3_amazon_fields(product_name: str, category: str) -> str:
    return (
        "You are an assistant asked to predict the rating of a product review based on metadata.\n\n"
        f"Product: \"{product_name}\"\n"
        f"Category: {category}\n\n"
        + _B3_INSTRUCTION
    )


def _append_b3_yelp_fields(business_name: str, category: str, city: str) -> str:
    return (
        "You are an assistant asked to predict the rating of a business review based on metadata.\n\n"
        f"Business: \"{business_name}\"\n"
        f"Category: {category}\n"
        f"City: {city}\n\n"
        + _B3_INSTRUCTION
    )


# ── b4_fewshot: badan B′ + blok 3 contoh (masked format, tanpa teks review) ──
FEWSHOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fewshot_examples.json")


def _load_fewshot() -> Dict:
    if not os.path.exists(FEWSHOT_PATH):
        raise FileNotFoundError(
            f"{FEWSHOT_PATH} tidak ada — jalankan dulu: "
            "python3 fase_b/make_fewshot_examples.py --datasets amazon yelp"
        )
    with open(FEWSHOT_PATH, encoding="utf-8") as f:
        return json.load(f)


def _render_examples(few: Dict, ds: str) -> str:
    lines = []
    for ex in few["examples"][ds]:
        fields = ex["fields"]  # bertipe map nama-kolom → nilai, urutan sama dengan prompt
        lines.append("Example:")
        for label, value in fields.items():
            lines.append(f"{label}: \"{value}\"" if label.endswith(("Product", "Business")) else f"{label}: {value}")
        lines.append(f"Rating: {ex['rating']}")
        lines.append("")
    return "\n".join(lines)


def _fewshot_amazon(product_name: str, category: str) -> str:
    few = _load_fewshot()
    block = (
        "You are an assistant asked to predict the rating of a product review based on metadata.\n\n"
        + _render_examples(few, "amazon")
        + "Now predict for the following.\n\n"
        f"Product: \"{product_name}\"\n"
        f"Category: {category}\n\n"
        "Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.\n"
        "Answer ONLY in the format: Rating: [a number 1-5]"
    )
    return block


def _fewshot_yelp(business_name: str, category: str, city: str) -> str:
    few = _load_fewshot()
    block = (
        "You are an assistant asked to predict the rating of a business review based on metadata.\n\n"
        + _render_examples(few, "yelp")
        + "Now predict for the following.\n\n"
        f"Business: \"{business_name}\"\n"
        f"Category: {category}\n"
        f"City: {city}\n\n"
        "Based on the information above, predict the rating this user most likely gave, on a scale of 1 to 5.\n"
        "Answer ONLY in the format: Rating: [a number 1-5]"
    )
    return block


# ── Registry ─────────────────────────────────────────────────────────────
# value: dict(builder per dataset, dan flag fewshot untuk dokumentasi analisis)
VARIANTS: Dict[str, Dict[str, object]] = {
    "b1_budget200": {
        "desc": "Teks B′ eksak (isolasi max_new_tokens 50→200)",
        "amazon": build_masked_amazon_b1,
        "yelp": build_masked_yelp_b1,
        "fewshot": False,
    },
    "b2_neutral": {
        "desc": "Kalimat identitas tanpa kata 'metadata' (isolasi priming kondisi)",
        "amazon": build_masked_amazon_b2,
        "yelp": build_masked_yelp_b2,
        "fewshot": False,
    },
    "b3_constrained": {
        "desc": "Instruksi keluaran single-digit tanpa penjelasan (isolasi format)",
        "amazon": _append_b3_amazon_fields,
        "yelp": _append_b3_yelp_fields,
        "fewshot": False,
    },
    "b4_fewshot": {
        "desc": "3 contoh masked dari luar 1.500 eval (isolasi in-context)",
        "amazon": _fewshot_amazon,
        "yelp": _fewshot_yelp,
        "fewshot": True,
    },
}

DATASET_BUILDERS = {"amazon": "amazon", "yelp": "yelp"}  # urutan render di prompt b4
