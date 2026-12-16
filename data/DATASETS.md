# Datasety — přehled a ověření

Tento dokument popisuje **skutečný stav** datasession v repozitáři, ne původní
plán. Ověřeno skenem adresářů a kontrolem obsahu obrázků (počet, formát,
kanály, anotace).

## Zásada: termální vs. viditelné

Cílem systému je detekce **výhradně z termálních (LWIR) snímků**. Proto:

- termální datasety jsou v `data/datasets/processed/` (a v `combined`),
- viditelné/RGB data jsou v `data/datasets/non_thermal/` a **nejsou** součástí
  termálního tréninku,
- žádný dataset není označen za termální bez ověření obsahu.

Ovlivnění: `combined` (termální) byl přebudován bez LLVIP. Původní sloučenina
28,738 obrázků obsahovala 15,486 obrázků LLVIP (viditelné RGB) — ty byly
přesunuty do `non_thermal/`.

## Přehled

| Dataset | Cesta | Typ | Třídy | Obrázků | Splity (train/val/test) | Licence / zdroj |
|---|---|---|---|---|---|---|
| FLIR ADAS | `processed/flir_adas` | skutečné termální (stíněné grayscale) | 5 | 5,142 | 3,716 / 1,013 / 413 | Research use only — **neověřeno** |
| Thermal Person Detector | `processed/thermal_person_detector` | termální (barevně zalámané) | 1 (person) | 8,110 | 5,778 / 583 / 1,741 | CC-BY-4.0 (HF card/Voxel51; ověřeno) |
| **combined (termální)** | `processed/combined` | sloučenina termálních | 5 | **13,244** | 9,494 / 1,596 / 2,154 | odvozeno; redistribuce neověřena |
| **person_combined (derived)** | `derived/person_combined` | jednoklasová deriváta | 1 (person) | 13,244 | 9,494 / 1,596 / 2,154 | odvozeno z TPD + FLIR; redistribuce neověřena |
| LLVIP | `non_thermal/llvip` | **viditelné RGB** (low-light) | 1 (person) | 15,486 | 12,023 / – / 3,463 | nekomerční akademický/výzkumný režim (oficiální podmínky); **není Apache-2.0** |
| combined_test | `non_thermal/combined_test` | **viditelné RGB** (podmnožina LLVIP) | 5 | 160 | 100 / 60 / – | odvozeno z LLVIP; redistribuce neověřena |

`processed/combined` je metadata-only kontejner: obrázky žijí v
`processed/flir_adas` a `processed/thermal_person_detector`; v Gitu jsou jen
`dataset.yaml` a seznamy. Kanonické seznamy jsou v
`data/datasets/splits/lists/<name>/{train,val,test}.txt`.

`combined` má 9,494/1,596/2,154. Samostatné seznamy `flir_adas`
(3,716/1,013/413) a `thermal_person_detector` (5,778/583/1,741) jsou splits
podle zdroje a slouží jako provenance; hlavní `combined` a `person_combined`
používají obsahové clustery (sousední FLIR id, TPD video/scene id a
cross-source pHash <= 4), které jsou celé přiřazeny do jednoho splitu
(`scripts/prepare/make_person_combined_split.py`, seed 42). TPD měl 8 přesně
duplicitních snímků v tréninku — byly odstraněny (zdrojové soubory zůstaly
nedotčené), proto má 8,110 obrázků a 8,102 přiřazených; viz
`SPLIT_REPORT.json`. `person_combined` je stejné rozdělení po odhlučnění
ne-osobních boxů (31,759 person boxů).

## Ověření obsahu (skutečné měření)

| Dataset | Obrázky | Formát obrázků | Kanály | Anotace | Duplicity / poškození |
|---|---|---|---|---|---|
| flir_adas | 5,142 | JPEG 640×512 | 1 (grayscale) | YOLO txt, 5 tříd | chybějící/orphan label: 0 |
| thermal_person_detector | 8,110 | JPG 640×640 | 3 (barevné termální) | YOLO txt, 1 třída | chybějící/orphan label: 0 |
| combined | 13,244 | děleno podle zdrojů | děleno podle zdrojů | 5 tříd | cesty existují; 0 chybějících |
| person_combined | 13,244 | content-clustered | content-clustered | 1 (person) | YOLO txt, jen třída 0 | 31,759 person boxů; 0 ne-osobních boxů |
| llvip | 15,486 | JPG 1280×1024 | 3 (R=G=B, viditelné) | YOLO txt, 1 třída | **5 boxů s w=0** (jinak 0) |
| combined_test | 160 | JPG 1280×1024 | 3 (R=G=B) | YOLO txt, 5 tříd | 0 |

Zjištění:

- **FLIR ADAS** je skutečné termální data (grayscale 640×512), odpovídá
  popisu datasetu.
- **Thermal Person Detector** je termální, ale uložené jako barevný (paletový)
  obrázek 640×640; pro YOLO je to v pořádku, ale při tréninku je vhodné
  zvážit konzistentní předzpracování (grayscale/normalizace).
- **LLVIP** je viditelný low-light dataset (RGB). Jeho obrázky mají R=G=B
  (uložené jako grayscale ve třech kanálech), ale pocházejí z viditelného
  záznamu — **nejsou termální**. Proto jsou mimo `processed/`.
- **combined_test** je podmnožina LLVIP (100 train / 60 val, překryv s LLVIP),
  také ne termální.
- Duplicity mezi datasety: `combined_test` je částí LLVIP; `combined` je
  koncová sloučenina, ne další nezávislý soubor obrázků.

## Známé problémy

1. **LLVIP: 5 anotací se šířkou 0** (`w=0`, `h>0`) — `train/020118.txt:2`,
   `train/020236.txt:6`, `train/090437.txt:2`, `train/091180.txt:3`,
   `train/170350.txt:1`. Datový soubor záměrně neupraven; doporučení
   (PHASE 2) je filtrovat degenerované boxy při tréninku nebo před
   tréninkem vytvořit vyčištěnou kopii.
2. **TPD má 1 třídu**, `combined` deklaruje 5 třídy. Při tréninku na
   `combined` budou třídy 1–4 bez záznamů z TPD; to je v pořádku, ale
   métriky je třeba interpretovat podle zdroje.
3. **Žádný raw dataset není lokálně** — jsou jen zpracované YOLO složky.
   Skripty v `scripts/prepare/` regenerují zpracování z `data/datasets/raw/...`,
   které musí být staženy/umístěny ručně (nestahovány bezmyslně).
4. `combined_test` není nezávislý test na termálních datech — je to viditelná
   podmnožina a slouží jen jako rychlý technický test konzistence.

## Regenerace / konverze

- `scripts/prepare/_preprocess_flir_adas.py` — PASCAL VOC → YOLO (FLIR ADAS).
- `scripts/prepare/_preprocess_llvip.py` — zapisuje do `non_thermal/llvip`
  (LLVIP je viditelné, ne termální).
- `scripts/prepare/_preprocess_thermal_person_detector.py` — FiftyOne JSON → YOLO.

Skripty čtou z `data/datasets/raw/<dataset>/...` a píší do
`data/datasets/processed/...` (resp. `non_thermal/...`). Skripty nepouštějí
stahování; data musí být k dispozici ručně.

## Validace

```bash
aidet validate-data                 # všechno v processed/
aidet validate-data --dataset combined
```

Výsledek dnes: `combined`, `flir_adas`, `thermal_person_detector` a
`person_combined` = PASS; `llvip` (v `non_thermal/`) = FAIL pouze kvůli 5
degenerovaným boxům. `processed/combined` je metadata-only kontejner a počítá
obrázky z podadresářů.

Licence: TPD (CC-BY-4.0) a LLVIP (oficiální nekomerční akademický/výzkumný
režim, není Apache-2.0) jsou ověřené u zdrojů. FLIR a oba legacy indexy jsou
označeny jako neověřené — viz `data/ASSET_MANIFEST.json` a `license_warning`.
