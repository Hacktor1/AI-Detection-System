# AI Detection System — termální detekce osob

Modulární Python projekt pro **detekci osob a dalších objektů výhradně na
termálních (LWIR) snímkách a videu** pomocí modelů YOLO. Toto je základ pro
další vývoj (výzkum, trénink, porovnání architektur) — není to finální
aplikace ani deploy na hardwaru.

> **Stav fáze 1.1:** audit, opravy, restrukturalizace a technické ověření hotové.
> Žádný trénink na plných datech ani termální trénink nebyl spuštěn; proběhl
> 1-epoch smoke trénink na malém syntetickém vzorku. Žádný web/prezentace
> nebyla vytvořena.

## Co systém dělá

- Načtení termálního obrázku, adresáře obrázků nebo video souboru (nebo kamery).
- Běh detekce pomocí YOLO (`.pt` nebo `.onnx`) a nakreslení bounding boxů.
- Uložení annotovaného videu/obrázků, případně YOLO labelů nebo CSV.
- Validaci datasets (počet obrázků, shoda obrázků a labelů, platnost anotací).
- Trénink YOLO modelu z konfigurace (`aidet train`).
- Export `.pt` → `.onnx` (`aidet export`).
- Měření rychlosti inference u více backendů (`aidet benchmark`) — **jen rychlost, ne přesnost**.

## Co systém nedělá (a do budoucna nebude)

- Nepoužívá Jetson, TensorRT, MAVLink, drony, mobilní stream ani Flask/MJPEG
  integraci — tyto části byly v této fázi úplně odstraněny.
- Není to natrénovaný termální model. V repozitáři jsou pouze **předtrénované
  COCO váhy** (a neověřené archivní checkpointy); žádná váha nebyla trénována
  na termálním datasetu.
- RGB/viditelné data nejsou cílovým vstupem. Datový soubor LLVIP (viditelný)
  je oddělený pod `data/datasets/non_thermal/`.
- AI navrhuje detekce, které následně vyhodnotí člověk — systém sám nerozhoduje
  o ochraně osoby.

## Struktura repozitáře

```
AI-Detection-System/
├── src/aidet/            # hlavní zdrojový kód
│   ├── cli.py            # příkazová linie (aidet)
│   ├── config.py         # načítání configs/*.yaml
│   ├── datasets.py       # průchod a validace datasetů
│   ├── detector.py       # načítání a inference YOLO (.pt/.onnx)
│   ├── pipeline.py       # inference obrázek/adresář/video + výstupy
│   ├── thermal.py        # thermal/normalizace obrázků
│   ├── viz.py            # kreslení detekcí
│   ├── train.py          # trénink (Ultralytics)
│   ├── export.py         # .pt → .onnx
│   └── benchmark.py      # měření rychlosti (bez tvrzení o přesnosti)
├── configs/
│   ├── model.yaml        # inference + tréninkové parametry
│   └── pipeline.yaml     # defaulty pro `aidet predict`
├── data/
│   ├── DATASETS.md       # podrobný přehled datasetů
│   ├── samples/          # termální testovací video (30 rámečků)
│   ├── datasets/
│   │   ├── processed/    # termální dataset (combined + jednotlivé zdroje)
│   │   └── non_thermal/  # viditelná data (LLVIP) — mimo trénink termálního modelu
│   └── ...
├── models/
│   ├── *.pt, *.onnx      # dostupné váhy (předtrénované COCO)
│   ├── MODELS.md         # přehled, původ, hash, ověření
│   └── archive/          # neověřené checkpointy (zachované, nepoužité)
├── scripts/prepare/      # konverze původních datasetů na YOLO (FLIR, LLVIP, TPD)
├── tests/                # automatické testy (pytest)
├── results/
│   └── historical/       # staré výsledky s výhradou, že nejsou aktuální
├── docs/                 # USAGE, HISTORICAL_RESULTS
├── pyproject.toml        # instalace balíčku + konzolní příkaz `aidet`
├── requirements.txt      # runtime závislosti
└── README.md             # tento soubor
```

Neexistují prázdné adresáře ani duplicitní implementace téže funkce.
Staré adresáře (`pipeline_engineer/`, `edge_specialist/`, `ai_ml_architect/`,
`jetson_sim/`, `runs/`, prezentace, backup kopie) byly úplně odstraněny;
původní stav je zálohován mimo Git (viz „Checkpoint“ níže).

## Instalace

Vyžaduje Python 3.10+ a běžný Linux (GPL/ML závislosti se instalují do
virtuálního prostředí; žádné globální změny systému).

```bash
cd AI-Detection-System
python3 -m venv .venv
source .venv/bin/activate
pip install -e .          # nebo: pip install -r requirements.txt
```

Pro vývoj/testy: `pip install -r requirements-dev.txt`.

Pozn.: `requirements.txt` pinuje torch 2.14.0 + torchvision 0.29.0 (ověřeno s
CPU indexem). torchvision 0.29.2 v tomto prostředí nemá `torchvision::nms`,
takže párek je záměrně uzamčen.

Projekt nevyžaduje GPU ani specifický hardware; bez CUDA běží na CPU
(pomalé, ale funkční).

## Použití

```bash
# Přehled datasetů a modelů
aidet info

# Validace datasetů (combined je termální a čistý)
aidet validate-data
aidet validate-data --dataset combined

# Inference na obrázku / adresáři / videu
aidet predict --source data/samples/test_thermal.mp4 \
              --model models/yolov8s.pt \
              --output results/run1.mp4 --save-csv

# Jeden obrázek
aidet predict --source data/datasets/processed/flir_adas/images/train/FLIR_00002_PreviewData.jpeg \
              --model models/yolov8s.pt --output results/scan.png

# Rychlost (na reálném termálním videu; nejde o přesnost)
aidet benchmark --model models/yolov8s.pt --model models/yolov8s.onnx \
              --source data/samples/test_thermal.mp4 --frames 30 --input real

# Trénink (podle configs/model.yaml; nepoužívat v této fázi bez potřeby)
aidet train --config configs/model.yaml

# Export .pt → .onnx
aidet export --weights models/yolov8s.pt --output models/
```

Vše lze použít i jako Python API:

```python
from aidet.pipeline import run_inference
result = run_inference("data/samples/test_thermal.mp4", "models/yolov8s.pt",
                       output="results/run.mp4")
print(result.frames_processed, result.detections, result.avg_inference_ms)
```

Příkaz `aidet` vzniká instalací balíčku (`pip install -e .`); případně
`PYTHONPATH=src python -m aidet ...`.

### Konfigurace

- `configs/model.yaml` — váha, `imgsz`, `conf`, `iou`, `device`, `classes`
  (prázdný seznam = všechny třídy modelu) a parametry tréninku.
- `configs/pipeline.yaml` — defaulty pro `aidet predict`.
- Cesty v konfiguracích jsou relativní ke kořeni repozitáře; lze přepsat
  proměnnými `AIDET_DATA`, `AIDET_MODELS`, `AIDET_CONFIGS`, `AIDET_RESULTS`.

## Datasety

| Dataset | Umístění | Typ | Obrázků | Třídy | Použití |
|---|---|---|---|---|---|
| FLIR ADAS (thermal) | `data/datasets/processed/flir_adas` | skutečné termální (grayscale) | 5,142 | 5 | trénink/validace |
| Thermal Person Detector | `data/datasets/processed/thermal_person_detector` | termální (barevně zalámeme) | 8,110 | 1 (person) | trénink/validace |
| **combined (termální)** | `data/datasets/processed/combined` | srozumitelná sloučenina | **13,244** | 5 | trénink/validace |
| **person_combined (derived)** | `data/datasets/derived/person_combined` | **jednoklasová deriváta** | 13,244 | 1 (person) | **výchozí trénink** |
| LLVIP | `data/datasets/non_thermal/llvip` | **viditelné RGB** | 15,486 | 1 (person) | jen pro referenci, NENÍ termální |
| combined_test | `data/datasets/non_thermal/combined_test` | **viditelné RGB** (podmnožina LLVIP) | 160 | 5 | jen pro referenci |

Podrobnosti, licence, formáty, známé problémy (5 zero-width boxů v LLVIP)
a důvod oddělení viditelných dat jsou v [data/DATASETS.md](data/DATASETS.md).

Kanonické rozdělení je v `data/datasets/processed/*/dataset.yaml` (cesta k
seznamům `data/datasets/splits/lists/...`). `combined` má 9,494/1,596/2,154.
Samostatné seznamy `flir_adas` (3,716/1,013/413) a `thermal_person_detector`
(5,778/583/1,741) jsou splits podle zdroje a slouží jako provenance; hlavní
`combined` a `person_combined` používají obsahové clustery (sousední FLIR id,
TPD video/scene id a cross-source pHash <= 4), které jsou celé přiřazeny do
jednoho splitu (skript `scripts/prepare/make_person_combined_split.py`, seed 42).
TPD měl 8 přesně duplicitních snímků v tréninku — byly odstraněny (zdrojové
soubory zůstaly nedotčené), proto má 8,110 obrázků a 8,102 přiřazených; viz
`SPLIT_REPORT.json`. `person_combined` je derivovaná jednoklasová varianta
(13,244 obrázků, jen třída person, 31,759 person boxů) a je **výchozí dataset
pro trénink** (`configs/model.yaml`).

Manifest ne-Git assetů: [data/ASSET_MANIFEST.json](data/ASSET_MANIFEST.json),
regenerace přes `scripts/prepare/make_asset_manifest.py`. V Gitu jsou jen
YAML/listy a metadata datasetů — ne obrázky ani labely. `in_git` znamená skutečný
obsah (obrázky/labely/váhy/media), ne jakože je uložený i metadata; dva
YOLOv8s exporty (`yolov8s.pt`, `yolov8s.onnx`) a výchozí sample video jsou v
Gitu. Licence: TPD CC-BY-4.0 a LLVIP oficiální nekomerční podmínky jsou ověřené;
FLIR a legacy indexy jsou výslovně označené jako neověřené.

## Modely

| Soubor | Formát | Velikost | Původ | Stav |
|---|---|---|---|---|
| `models/yolov8n.pt` | PyTorch | 6.25 MB | Ultralytics COCO pretrained | načitelné |
| `models/yolov8s.pt` | PyTorch | 21.54 MB | Ultralytics COCO pretrained | načitelné |
| `models/yolov8m.pt` | PyTorch | 49.72 MB | Ultralytics COCO pretrained | načitelné |
| `models/yolov8x.pt` | PyTorch | 130.55 MB | Ultralytics COCO pretrained | načitelné |
| `models/yolo26x.pt` | PyTorch | 113.17 MB | Ultralytics YOLO26x COCO pretrained | načitelné |
| `models/rtdetr-x.pt` | PyTorch | 129.47 MB | RT-DETR COCO pretrained | načitelné |
| `models/yolov8s.onnx` | ONNX | 21.43 MB | export z `yolov8s.pt` (640×640, opset 14) | načitelné |

Všechny `.pt` soubory mají `epoch = -1` a `data = coco.yaml` — jsou to
**předtrénované COCO váhy, ne vlastní trénink na termálních datech**.
Žádný model zde není trénován na termálním datasetu; to je úkol PHASE 2.

`models/archive/` obsahuje dva stejně velké (113 MB) neověřené checkpointy
`yolo26x-best-run-1/2`; byly zachovány, ale nejsou použité a jejich původ
není prokázán. Detaily a SHA-256: [models/MODELS.md](models/MODELS.md).

Důsledek pro použití: `yolov8s.pt` má 80 tříd COCO, ne 5 tříd z našeho
unifikovaného datasu. Detekce tedy budou s COCO názvy (person, car, bicycle,
motorcycle…), nikoli s taxonomií `person/car/bicycle/dog/other_vehicle`.
Po tréninku na našem datasu (PHASE 2) bude model používat 5 tříd.

## Testy

```bash
python -m pytest -q
```

42 testů pokryvuje: konfigurace (včetně výchozího tréninku na
`person_combined`), scan/validaci datasetů včetně kanonických třísplitů
(bez přeshluhování a bez duplicit), single-class person dataset (jen třída 0),
chybějící absolutní cesty, sestavení a předání trénovacích argumentů (bez
duplicit), skutečný 1-epoch smoke trénink na malém vzorku, validaci datasetů,
načtení YAML přes Ultralytics, label validaci, thermal normalizaci, načtení
modelu, inference na obrázku, export videu + CSV, benchmark (syntetický vs.
skutečný vstup), CLI a odmítnutí nepodporovaného formátu. Zvlášť jsou pokryté
Git/licence stav manifestu (datasety jen metadata v Gitu).

Výsledek: **42 passed** (torch 2.14.0+cpu, torchvision 0.29.0+cpu).

### CI (bez velkých assetů)

`.github/workflows/tests.yml` běží na push/PR a nepřitáhne datasety ani váhy:
- `static` — konfigurace a manifest (jen `pytest` + `pyyaml`),
- `train-args` — trénovací argumenty a 1-epoch smoke na malém syntetickém
  vzorku (torch CPU; žádné datasety, žádné váhy).

Plný suite potřebuje lokální datasety a váhy, takže do CI se nezahrnuje.

## Poznámky k historickým výsledkům

Ve `results/historical/` jsou staré JSON/TXT výsledky z původního plánu
(včetně simulace na Jetson). Nejsou aktuální, neodpovídají tomuto
repozitáři a nejsou měřením přesnosti. Jsou zařazeny jako historické
záznamy s výhradou — viz [docs/HISTORICAL_RESULTS.md](docs/HISTORICAL_RESULTS.md).

## Známá omezení

- **Žádný natrénovaný termální model** — dostupné váhy jsou COCO pretrained.
- `yolov8s.onnx` je export COCO modelu, ne termálního modelu.
- LLVIP je viditelné RGB a je mimo termální trénink; 5 anotací v něm má
  nulovou šířku boxu (data záměrně nezměněna).
- `combined` test obsahuje FLIR test + TPD test; žádný snímek se vyskytuje
  ve dvou splitech (ověřeno testy). TPD měl 8 přesných duplicit v tréninku,
  byly odstraněny; zdrojové soubory zůstaly nedotčené.
- Datasety nejsou v Gitu (jen YAML/listy/metadata); dva YOLOv8s exporty
  (`yolov8s.pt`, `yolov8s.onnx`) a výchozí sample video jsou v Gitu.
  Manifest `data/ASSET_MANIFEST.json` rozlišuje `in_git`/`content_in_git`
  (skutečný obsah) od `metadata_in_git` (jen YAML/listy), obsahuje velikost,
  SHA-256, původ, licenci a status/warning; obnova je popsána v
  `data/DATASETS.md` a v manifeste.
- Benchmark měří rychlost, ne přesnost; syntetické snímky nejsou termální.
- Žádná integrace s kamerou/hardwarem v této fázi (zadání ji vyloučilo).

## Plán dalších fáz (PHASE 2)

1. Trénink termálního modelu na `combined` (FLIR ADAS + Thermal Person
   Detector), s rozdělením podle zdroje a bez LDVIP.
2. Validace na oddělené termálním testu (TPD test / FLIR val), metriky
   (mAP, precision/recall) — ne jen FPS.
3. Porovnání YOLOv8n/s/m/x, YOLO26x, RT-DETR x na stejných datech.
4. Export do ONNX a měření rychlosti na cílovém běžném Linuxu.
5. Zachování historických čísel jen jako historických; nová čísla
   generována verzovanými skripty s uvedením dat a zařízení.

## Checkpoint a záloha

Před destruktivními změnami byl vytvořen kompletní checkpoint mimo Git:
`/home/hacktor/checkpoints/AIDetection_Phase1_20261216` (14 GB, ~165 tisíc
souborů) — původní kódy, modely, datasety, konfigurace a historické
výsledky. Obsahu i původní Git stav (commit). Obnovení: zkopírovat obsah
checkpointu zpět, nebo použít `git log`/větev.
