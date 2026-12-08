"""Reusable UI styling and taxonomy helpers for PlantHealth AI V2."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def inject_v2_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F5F7F4;
            color: #193A2B;
        }
        .v2-header {
            background-color: #FFFFFF;
            border: 1px solid #DDE5DD;
            border-left: 6px solid #174D35;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
        }
        .v2-header h1 {
            color: #174D35;
            margin: 0 0 0.25rem 0;
            font-size: 1.65rem;
        }
        .v2-header p {
            color: #64748B;
            margin: 0;
            font-size: 0.95rem;
        }
        .v2-card {
            background-color: #FFFFFF;
            border: 1px solid #DDE5DD;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.9rem;
        }
        .v2-badge-ok {
            display: inline-block;
            background-color: #E7F3EC;
            color: #174D35;
            border: 1px solid #B7D7C4;
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .v2-badge-warn {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #F59E0B;
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .v2-badge-err {
            display: inline-block;
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #EF4444;
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-weight: 600;
            font-size: 0.82rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_catalogue_dataframe(
    species_classes: list[str],
    taxonomy: dict[str, dict[str, str]],
    compatibility: dict[str, list[str]],
) -> pd.DataFrame:
    rows = []
    for sp in species_classes:
        tax = taxonomy.get(sp, {})
        dis_list = compatibility.get(sp, [])
        has_dis = len(dis_list) > 0
        rows.append({
            "Common Name": sp,
            "Scientific Name": tax.get("botanical_taxon", "Not verified"),
            "Category": tax.get("category", "Crop"),
            "Species ID Supported": "Yes",
            "Disease Assessment": "Supported" if has_dis else "Species-only (No disease data)",
            "Supported Conditions": ", ".join(dis_list) if has_dis else "None (species identification only)",
            "Limitations": (
                "Requires clear leaf photograph" if has_dis
                else "Disease assessment unavailable; species identification only"
            ),
        })
    return pd.DataFrame(rows)
