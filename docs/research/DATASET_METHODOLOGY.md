# Metodika dat a experimentu (person_combined)

**Fáze:** 2  
**Datum:** 2026-12-16  
**Hlavní dataset:** `data/datasets/derived/person_combined/dataset.yaml`  
**Konfigurace:** `configs/model.yaml` (`data: data/datasets/derived/person_combined/dataset.yaml`)

## 1. Sklad dat

| Veličina | Hodnota |
|---|---:|
| Obrázky v `person_combined` | 13,244 |
| Person boxů | 31,759 |
| Všech boxů před filtrováním | 59,525 |
| Odhozených ne-osobních boxů | 27,766 |
| Prázdných labelů (jen person nebo prázdné) | 1,484 |
| Třídy | 1 (`person`, id 0) |
| Zdroje | FLIR ADAS (5,142) + Thermal Person Detector (8,110) |
| TPD přesné duplicity odstraněny z tréninku | 8 (zdrojové soubory nedotčené) |

Prázdné labelů jsou validní negativy (FLIR rámce bez osoby), ne chyba; validátor
je hlásí, ale na seznam přidávání třídy je neovlivňují.

Rozdělení (kanonické, obsahově clustrované):

| Split | Obrázky | Person boxů |
|---|---:|---:|
| train | 9,494 | 22,576 |
| val | 1,596 | 3,710 |
| test | 2,154 | 5,473 |
| **celkem** | **13,244** | **31,759** |

Samostatné seznamy `flir_adas` (3,716/1,013/413) a `thermal_person_detector`
(5,778/583/1,741) jsou splits podle zdroje pro provenance. Hlavní
`combined`/`person_combined` nejsou jen koncatentací těchto seznamů; používají
obsahové clustery (viz níže).

## 2. Audit leakage a splitu

Nalezeno a opraveno:

- sousední FLIR rámečky (`FLIR_<n>`) mohly být v různých splitech;
- TPD video/scene snímky a FLIR snímky téhož obsahu mohly být v různých
  splitech, protože se zdroje dělily odděleně;
- 8 přesných TPD duplicit v tréninku byly odstraněny (SHA-256).

Oprava: `scripts/prepare/make_person_combined_split.py` vytvoří clustery pomocí
union-find:

1. sousední FLIR id (temporální skupina),
2. TPD `video-...-frame-...` a scene-prefixed čísla (video/scene skupina),
3. cross-source i within-source páry s pHash (8×8 DCT) Hamming <= 4.

Celé clustery se přiřazují do train/val/test subset-summ přesně na
9,494/1,596/2,154 (seed 42). Klíčové vlastnosti:

- 6,902 clustery, max. 306 obrázků v clustere;
- **0** dvojic na prahu pHash <= 4 napříč splity;
- žádný cluster neleží ve dvou splitech;
- přesná zachování počtů bez zásahu do zdrojových dat;
- deterministické (seed 42), přepisovatelné.

Ověření:

```bash
.venv/bin/python scripts/prepare/make_person_combined_split.py
.venv/bin/python -m pytest tests/test_splits.py -q
.venv/bin/aidet validate-data --dataset combined
```

Výsledek: 9 testů `test_splits.py` pass; `combined` validace PASS
(13,244 obrázků, 5 tříd, 9,494/1,596/2,154).

**Omezení:** pHash <= 4 nechává mimo semantically stejné, ale výrazně jinak
vzhledující snímky; FLIR id jsou frame indexy, ne původní sequence id (mezery
mohou oddělit rámce jednoho záznamu). Před závěrečným testem doporučuji
ruční revizi reprezentativních případů a/u úzkou kontrolu s nižším prahem
pHash. Toto není důvod k trénování na testu, ale k dokumentaci rizika.

## 3. Zdroje a rozdíly

- **FLIR ADAS:** 640×512, grayscale (1 kanál), 5 tříd; po filtrování jen person.
  Původní train/val, test vykopírovaný z tréninku; id `FLIR_<n>` jsou frame indexy.
- **Thermal Person Detector:** 640×640, barevně paletované (3 kanály), 1 třída
  person; originální test zachován, val vytčený z tréninku videem. Paletové
  snímky nejsou RGB fotografie; při tréninku je konzistentně zpracovat jako
  termální data.
- **combined:** 5 tříd, metadata-only kontejner (obrázky v zdrojových
  datasetech).
- **person_combined:** jednoklasá deriváta, jen třída 0, odhlučněné ne-osobní
  boxy; symlinky na zdrojové obrázky a filtrovaných labelů.

Licence: TPD CC-BY-4.0; FLIR/legacy indexy neověřené; LLVIP je RGB
viditelné dataset a **není** použit pro trénink/validaci/test termálního modelu.
Předpublikační použití ověřit FLIR podmínky.

## 4. Předzpracování (komparativně)

Zkoumané varianty (každá jako samostatná konfigurace, stejný split):

1. **Původní grayscale:** FLIR 1 kanál; TPD paletové 3 kanály převést na
   grayscale/termální intenzitu podle zdroje; 3 kanály pro model.
2. **Konzistentní normalizace intenzity:** dataset-statistiky nebo per-image
   normalization; dokumentovat, zda je per-image deterministické.
3. **Kanály:** grayscale replikován na 3 kanály, nebo úprava první konvoluce
   na 1 kanál; pokud 3 kanály, zvolit konzistentní replikaci.
4. **Resize:** 640×640 (nebo letterbox) s dokumentovaným škálováním; malé
   objekty sledovat při nižším rozlišení.

Pravidla: stejné transformace v tréninku/validaci/inference (augmentation
jen v tréninku); seed a verze augmentací v konfiguraci; žádná informace z
testu v tréninku/validaci. TPD paletové barvy nesmí být interpretovány jako
RGB foto.

## 5. Metodika experimentů

- **Train:** pouze trénink; žádná volba hyperparametrizací.
- **Val:** výběr modelů/hyperparametrů; každý kandidát hodnocen na stejném val.
- **Test:** jednorázově pro finále; žádné ladění na testu.
- **Reprodukovatelnost:** unikátní ID experimentu, config, seed, verze
  frameworků/hardwaru, přesný příkaz, log, checkpoint, metriky, VRAM/doba.
- **Srovnatelnost:** stejný split, rozlišení, augmentace (kromě záměrných
  ablaci), stejná měření latence/FPS/model size/VRAM.
- **Médiary:** Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, FP/FN,
  confusion/detection summary, latence, FPS, model size, VRAM/RAM; doplnit
  malé/vzdálené, zakryté, podobné pozadí, těžké termální podmienky a FP
  podobné lidem.
- **Vizualizace:** predikce a chyboví případy; malé reprezentativní snímky
  do Gitu pouze pokud licence dovoluje.

## 6. Reprodukce a výstupy

```bash
# sestavit/selit split (make_splits deleguje na content-cluster skript)
.venv/bin/python scripts/prepare/make_splits.py

# samostatně přepočítat obsahové clustery a přepisat seznamy
.venv/bin/python scripts/prepare/make_person_combined_split.py

# testy
.venv/bin/python -m pytest -q
```

Výsledky viz `experiments/results/`, konfigurace `experiments/configs/`,
skripty `scripts/experiments/`, vizualizace `experiments/visualizations/`.
Velké checkpointy/datasy nesmit se do Gitu; v Gitu konfigurace, skripty,
metriky, manifesty a malé licenčně povolené vizualizace. Manifesty uvedou,
kde jsou skutečné váhy a jak je získat.