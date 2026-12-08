"""Unified agricultural taxonomy, aliases, and species-disease compatibility for PlantHealth AI V2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

UNKNOWN_ID = -1
UNKNOWN_LABEL = "UNKNOWN"

# Canonical crop/species definitions: crop_category -> botanical_note (verified agricultural/botanical references)
CANONICAL_TAXONOMY: dict[str, dict[str, str]] = {
    "Almond": {"botanical_taxon": "Prunus dulcis", "category": "Nut crop"},
    "Aloe Vera": {"botanical_taxon": "Aloe vera", "category": "Medicinal succulent"},
    "Apple": {"botanical_taxon": "Malus domestica", "category": "Fruit tree"},
    "Banana": {"botanical_taxon": "Musa spp.", "category": "Tropical fruit crop"},
    "Bell Pepper": {"botanical_taxon": "Capsicum annuum (sweet cultivar group)", "category": "Vegetable crop (distinct from hot chilli)"},
    "Blueberry": {"botanical_taxon": "Vaccinium spp.", "category": "Berry crop"},
    "Cassava": {"botanical_taxon": "Manihot esculenta", "category": "Tuber crop"},
    "Cherry": {"botanical_taxon": "Prunus avium / Prunus cerasus", "category": "Stone fruit crop"},
    "Chilli": {"botanical_taxon": "Capsicum annuum / Capsicum frutescens (pungent group)", "category": "Spice/vegetable crop (distinct from bell pepper)"},
    "Cocoa": {"botanical_taxon": "Theobroma cacao", "category": "Beverage/industrial crop"},
    "Coconut": {"botanical_taxon": "Cocos nucifera", "category": "Palm crop"},
    "Coffee": {"botanical_taxon": "Coffea spp.", "category": "Beverage crop"},
    "Cucumber": {"botanical_taxon": "Cucumis sativus", "category": "Cucurbit vegetable crop"},
    "Frangipani": {"botanical_taxon": "Plumeria spp.", "category": "Ornamental/medicinal tree"},
    "Grape": {"botanical_taxon": "Vitis vinifera", "category": "Vine fruit crop"},
    "Guava": {"botanical_taxon": "Psidium guajava", "category": "Tropical fruit tree"},
    "Maize": {"botanical_taxon": "Zea mays", "category": "Cereal crop"},
    "Mango": {"botanical_taxon": "Mangifera indica", "category": "Tropical fruit tree"},
    "Moringa": {"botanical_taxon": "Moringa oleifera", "category": "Medicinal/leafy tree"},
    "Mustard Greens": {"botanical_taxon": "Brassica juncea", "category": "Leafy brassica crop"},
    "Okra": {"botanical_taxon": "Abelmoschus esculentus", "category": "Vegetable crop"},
    "Olive": {"botanical_taxon": "Olea europaea", "category": "Oil/fruit tree"},
    "Orange": {"botanical_taxon": "Citrus sinensis", "category": "Citrus fruit tree"},
    "Papaya": {"botanical_taxon": "Carica papaya", "category": "Tropical fruit crop"},
    "Peach": {"botanical_taxon": "Prunus persica", "category": "Stone fruit tree"},
    "Pineapple": {"botanical_taxon": "Ananas comosus", "category": "Tropical fruit crop"},
    "Pomegranate": {"botanical_taxon": "Punica granatum", "category": "Fruit shrub/tree"},
    "Pomelo": {"botanical_taxon": "Citrus maxima", "category": "Citrus fruit tree (distinct from sweet orange)"},
    "Potato": {"botanical_taxon": "Solanum tuberosum", "category": "Tuber crop"},
    "Raspberry": {"botanical_taxon": "Rubus idaeus", "category": "Berry crop"},
    "Sensitive Plant": {"botanical_taxon": "Mimosa pudica", "category": "Medicinal/wild legume"},
    "Sorghum": {"botanical_taxon": "Sorghum bicolor", "category": "Cereal crop"},
    "Soybean": {"botanical_taxon": "Glycine max", "category": "Legume crop"},
    "Squash": {"botanical_taxon": "Cucurbita spp.", "category": "Cucurbit crop"},
    "Strawberry": {"botanical_taxon": "Fragaria x ananassa", "category": "Berry crop"},
    "Sugarcane": {"botanical_taxon": "Saccharum officinarum", "category": "Industrial grass crop"},
    "Sunflower": {"botanical_taxon": "Helianthus annuus", "category": "Oilseed crop"},
    "Tobacco": {"botanical_taxon": "Nicotiana tabacum", "category": "Industrial crop"},
    "Tomato": {"botanical_taxon": "Solanum lycopersicum", "category": "Vegetable crop"},
    "Wheat": {"botanical_taxon": "Triticum aestivum", "category": "Cereal crop"},
}

# Raw folder/prefix aliases -> canonical species_name
SPECIES_ALIASES: dict[str, str] = {
    # User 30-species folders (Indonesian + English)
    "almond": "Almond",
    "aloevera": "Aloe Vera",
    "banana": "Banana",
    "Cherry": "Cherry",
    "chilli": "Chilli",
    "coconut": "Coconut",
    "Coffee-plant": "Coffee",
    "Cucumber": "Cucumber",
    "delima": "Pomegranate",
    "jagung": "Maize",
    "jambu_batu": "Guava",
    "jeruk_bali": "Pomelo",
    "kakao": "Cocoa",
    "kamboja": "Frangipani",
    "kelor": "Moringa",
    "mango": "Mango",
    "okra": "Okra",
    "papaya": "Papaya",
    "pineapple": "Pineapple",
    "putri-malu": "Sensitive Plant",
    "sawi": "Mustard Greens",
    "singkong": "Cassava",
    "sorgum": "Sorghum",
    "soyabean": "Soybean",
    "sugarcane": "Sugarcane",
    "sunflower": "Sunflower",
    "tobacco": "Tobacco",
    "tomato": "Tomato",
    "wheat": "Wheat",
    "zaitun": "Olive",
    # PlantVillage prefixes
    "Apple": "Apple",
    "Blueberry": "Blueberry",
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Maize",
    "Grape": "Grape",
    "Orange": "Orange",
    "Peach": "Peach",
    "Pepper,_bell": "Bell Pepper",
    "Potato": "Potato",
    "Raspberry": "Raspberry",
    "Soybean": "Soybean",
    "Squash": "Squash",
    "Strawberry": "Strawberry",
    "Tomato": "Tomato",
    # PlantDoc prefixes
    "Bell_pepper": "Bell Pepper",
    "Corn": "Maize",
    "grape": "Grape",
}

# PlantVillage 38 raw class -> (species_name, disease_name, health_status)
PLANTVILLAGE_CLASS_MAP: dict[str, tuple[str, str, str]] = {
    "Apple___Apple_scab": ("Apple", "Apple scab", "healthy" if False else "diseased"),
    "Apple___Black_rot": ("Apple", "Black rot", "diseased"),
    "Apple___Cedar_apple_rust": ("Apple", "Cedar apple rust", "diseased"),
    "Apple___healthy": ("Apple", "healthy", "healthy"),
    "Blueberry___healthy": ("Blueberry", "healthy", "healthy"),
    "Cherry_(including_sour)___Powdery_mildew": ("Cherry", "Powdery mildew", "diseased"),
    "Cherry_(including_sour)___healthy": ("Cherry", "healthy", "healthy"),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Maize", "Cercospora leaf spot / Gray leaf spot", "diseased"),
    "Corn_(maize)___Common_rust_": ("Maize", "Common rust", "diseased"),
    "Corn_(maize)___Northern_Leaf_Blight": ("Maize", "Northern Leaf Blight", "diseased"),
    "Corn_(maize)___healthy": ("Maize", "healthy", "healthy"),
    "Grape___Black_rot": ("Grape", "Black rot", "diseased"),
    "Grape___Esca_(Black_Measles)": ("Grape", "Esca (Black Measles)", "diseased"),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Grape", "Leaf blight (Isariopsis Leaf Spot)", "diseased"),
    "Grape___healthy": ("Grape", "healthy", "healthy"),
    "Orange___Haunglongbing_(Citrus_greening)": ("Orange", "Huanglongbing (Citrus greening)", "diseased"),
    "Peach___Bacterial_spot": ("Peach", "Bacterial spot", "diseased"),
    "Peach___healthy": ("Peach", "healthy", "healthy"),
    "Pepper,_bell___Bacterial_spot": ("Bell Pepper", "Bacterial spot", "diseased"),
    "Pepper,_bell___healthy": ("Bell Pepper", "healthy", "healthy"),
    "Potato___Early_blight": ("Potato", "Early blight", "diseased"),
    "Potato___Late_blight": ("Potato", "Late blight", "diseased"),
    "Potato___healthy": ("Potato", "healthy", "healthy"),
    "Raspberry___healthy": ("Raspberry", "healthy", "healthy"),
    "Soybean___healthy": ("Soybean", "healthy", "healthy"),
    "Squash___Powdery_mildew": ("Squash", "Powdery mildew", "diseased"),
    "Strawberry___Leaf_scorch": ("Strawberry", "Leaf scorch", "diseased"),
    "Strawberry___healthy": ("Strawberry", "healthy", "healthy"),
    "Tomato___Bacterial_spot": ("Tomato", "Bacterial spot", "diseased"),
    "Tomato___Early_blight": ("Tomato", "Early blight", "diseased"),
    "Tomato___Late_blight": ("Tomato", "Late blight", "diseased"),
    "Tomato___Leaf_Mold": ("Tomato", "Leaf Mold", "diseased"),
    "Tomato___Septoria_leaf_spot": ("Tomato", "Septoria leaf spot", "diseased"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Tomato", "Spider mites (Two-spotted spider mite)", "diseased"),
    "Tomato___Target_Spot": ("Tomato", "Target Spot", "diseased"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Tomato", "Tomato Yellow Leaf Curl Virus", "diseased"),
    "Tomato___Tomato_mosaic_virus": ("Tomato", "Tomato mosaic virus", "diseased"),
    "Tomato___healthy": ("Tomato", "healthy", "healthy"),
}

# PlantDoc 28 raw class -> (species_name, disease_name, health_status)
PLANTDOC_CLASS_MAP: dict[str, tuple[str, str, str]] = {
    "Apple Scab Leaf": ("Apple", "Apple scab", "diseased"),
    "Apple leaf": ("Apple", "healthy", "healthy"),
    "Apple rust leaf": ("Apple", "Cedar apple rust", "diseased"),
    "Bell_pepper leaf": ("Bell Pepper", "healthy", "healthy"),
    "Bell_pepper leaf spot": ("Bell Pepper", "Bacterial spot", "diseased"),
    "Blueberry leaf": ("Blueberry", "healthy", "healthy"),
    "Cherry leaf": ("Cherry", "healthy", "healthy"),
    "Corn Gray leaf spot": ("Maize", "Cercospora leaf spot / Gray leaf spot", "diseased"),
    "Corn leaf blight": ("Maize", "Northern Leaf Blight", "diseased"),
    "Corn rust leaf": ("Maize", "Common rust", "diseased"),
    "Peach leaf": ("Peach", "healthy", "healthy"),
    "Potato leaf early blight": ("Potato", "Early blight", "diseased"),
    "Potato leaf late blight": ("Potato", "Late blight", "diseased"),
    "Raspberry leaf": ("Raspberry", "healthy", "healthy"),
    "Soyabean leaf": ("Soybean", "healthy", "healthy"),
    "Squash Powdery mildew leaf": ("Squash", "Powdery mildew", "diseased"),
    "Strawberry leaf": ("Strawberry", "healthy", "healthy"),
    "Tomato Early blight leaf": ("Tomato", "Early blight", "diseased"),
    "Tomato Septoria leaf spot": ("Tomato", "Septoria leaf spot", "diseased"),
    "Tomato leaf": ("Tomato", "healthy", "healthy"),
    "Tomato leaf bacterial spot": ("Tomato", "Bacterial spot", "diseased"),
    "Tomato leaf late blight": ("Tomato", "Late blight", "diseased"),
    "Tomato leaf mosaic virus": ("Tomato", "Tomato mosaic virus", "diseased"),
    "Tomato leaf yellow virus": ("Tomato", "Tomato Yellow Leaf Curl Virus", "diseased"),
    "Tomato mold leaf": ("Tomato", "Leaf Mold", "diseased"),
    "Tomato two spotted spider mites leaf": ("Tomato", "Spider mites (Two-spotted spider mite)", "diseased"),
    "grape leaf": ("Grape", "healthy", "healthy"),
    "grape leaf black rot": ("Grape", "Black rot", "diseased"),
}


def build_taxonomy_artifacts(out_dir: Path) -> dict[str, Any]:
    """Generate and persist all V2 taxonomy, class, alias, and compatibility JSONs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    species_list = sorted(CANONICAL_TAXONOMY.keys())
    disease_set = {d for _, d, _ in PLANTVILLAGE_CLASS_MAP.values()} | {
        d for _, d, _ in PLANTDOC_CLASS_MAP.values()
    }
    # Keep "healthy" first (index 0), then alphabetical diseases
    disease_list = ["healthy"] + sorted(d for d in disease_set if d != "healthy")

    compat: dict[str, list[str]] = {sp: [] for sp in species_list}
    for sp, dis, _ in list(PLANTVILLAGE_CLASS_MAP.values()) + list(PLANTDOC_CLASS_MAP.values()):
        if dis not in compat[sp]:
            compat[sp].append(dis)
    for sp in compat:
        compat[sp] = sorted(compat[sp])

    (out_dir / "taxonomy.json").write_text(json.dumps(CANONICAL_TAXONOMY, indent=2), encoding="utf-8")
    (out_dir / "species_classes.json").write_text(json.dumps(species_list, indent=2), encoding="utf-8")
    (out_dir / "disease_classes.json").write_text(json.dumps(disease_list, indent=2), encoding="utf-8")
    (out_dir / "species_aliases.json").write_text(json.dumps(SPECIES_ALIASES, indent=2), encoding="utf-8")
    (out_dir / "species_disease_compatibility.json").write_text(json.dumps(compat, indent=2), encoding="utf-8")

    return {
        "species_count": len(species_list),
        "disease_count": len(disease_list),
        "species_with_disease_annotations": sum(1 for v in compat.values() if len(v) > 0),
        "species_without_disease_annotations": sum(1 for v in compat.values() if len(v) == 0),
    }


if __name__ == "__main__":
    summary = build_taxonomy_artifacts(Path(__file__).resolve().parents[1])
    print(json.dumps(summary, indent=2))
