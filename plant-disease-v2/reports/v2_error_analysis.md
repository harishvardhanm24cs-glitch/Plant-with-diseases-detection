# PlantHealth AI V2 — Weak Species Error Analysis (`splits/test.csv`)

## Almond (`N = 63`, Test Acc = `44.44%`, FN = `35`, FP = `15`)
- **Sources**: {'user_30_species': 63} (species-only supervision; diverse field/harvest/fruit/leaf web photos).
- **Most Frequent Confusions**: `{'Cassava': 6, 'Mango': 6, 'Cherry': 5, 'Cocoa': 4}`
- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).

## Mango (`N = 73`, Test Acc = `60.27%`, FN = `29`, FP = `19`)
- **Sources**: {'user_30_species': 73} (species-only supervision; diverse field/harvest/fruit/leaf web photos).
- **Most Frequent Confusions**: `{'Pomelo': 8, 'Cassava': 4, 'Pomegranate': 3, 'Guava': 3}`
- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).

## Pomelo (`N = 78`, Test Acc = `79.49%`, FN = `16`, FP = `22`)
- **Sources**: {'user_30_species': 78} (species-only supervision; diverse field/harvest/fruit/leaf web photos).
- **Most Frequent Confusions**: `{'Chilli': 3, 'Guava': 2, 'Papaya': 2, 'Moringa': 2}`
- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).

## Tobacco (`N = 71`, Test Acc = `60.56%`, FN = `28`, FP = `18`)
- **Sources**: {'user_30_species': 71} (species-only supervision; diverse field/harvest/fruit/leaf web photos).
- **Most Frequent Confusions**: `{'Sunflower': 7, 'Soybean': 5, 'Tomato': 4, 'Bell Pepper': 3}`
- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).

## Chilli (`N = 75`, Test Acc = `57.33%`, FN = `32`, FP = `28`)
- **Sources**: {'user_30_species': 75} (species-only supervision; diverse field/harvest/fruit/leaf web photos).
- **Most Frequent Confusions**: `{'Pomegranate': 5, 'Maize': 4, 'Bell Pepper': 3, 'Tomato': 3}`
- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).
