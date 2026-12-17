# AI Detection System — termální detekce osob

Modulární Python projekt pro **detekci osob výhradně na termálních (LWIR)
snímkách a videu**. Toto je výzkumný/porovnávací systém, ne finální
produkt ani deploy na hardwaru.

**Stav:** PHASE 2.2 experimenty byly dohrané a PHASE 2.3 byl proveden jako
konečný audit, validace a synchronizace s GitHubem. **PHASE 2.5** zaklade
výzkumnou část: PHASE 2.4.2 je ověřená (`PASS_GT_PARITY`), finální testovací
srovnání je hotové, existuje `PHASE2_FINAL_REPORT.md`, `PHASE3_HANDOFF.md`
a grafy v `docs/research/figures/phase2_final/`. CF001 je primární model,
CF003 je recall-oriented fallback. **PHASE 3 (prezentační web) nebyla zahájena.**
Závěrečný commit/CI/backup je v `docs/research/PHASE2_CLOSURE_STATUS.md`.
Produkční nasazení není.

## Co systém dělá

- Načtení termálního obrázku, adresáře obrázků nebo video souboru (nebo kamery).
- Běh detekce pomocí YOLO (`.pt` nebo `.onnx`) a nakreslení bounding boxů.
- Uložení annotovaného videu/obrázků, případně YOLO labelů nebo CSV.
- Validaci datasetů (počet obrázků, shoda obrázků a labelů, platnost anotací).
- Trénink YOLO modelu z konfigurace (`aidet train`).
- Export `.pt` → `.onnx` (`aidet export`).
- Měření rychlosti inference u více backendů (`aidet benchmark`) — **jen rychlost, ne přesnost**.

## Co systém nedělá

- Repozitář obsahuje hlavně **předtrénované COCO váhy** (`models/`); ty nejsou
  trénovány na termálním datasetu a nejsou použitelné jako finální termální model.
- Výsledné experimentální váhy jsou v `runs/experiments/**/weights` (mimo Git)
  a v zálohách; nejsou nasazeny ani exportovány do produkce.
- RGB/viditelné data nejsou cílovým vstupem. LLVIP a `combined_test` jsou
  oddělené pod `data/datasets/non_thermal/`.
- AI navrhuje detekce, které následně vyhodnotí člověk — systém sám nerozhoduje
  o ochraně osoby.
- **FINÁLNÍ TESTOVACÍ METRIKY JSOU** v `docs/research/PHASE2_FINAL_REPORT.md`
  (PHASE 2.4.2, 2,154 images / 5,473 boxes, parity-correct). Testovací split
  už nebyl použit k ladění a další evaluaci neprovádím; produkční nasazení
  není.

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
│   │   ├── derived/      # person_combined (jednoklasová deriváta)
│   │   └── non_thermal/  # viditelná data (LLVIP) — mimo trénink termálního modelu
│   └── ASSET_MANIFEST.json
├── models/
│   ├── *.pt, *.onnx      # dostupné váhy (předtrénované COCO)
│   ├── MODELS.md         # přehled, původ, hash, ověření
│   └── archive/          # neověřené checkpointy (zachované, nepoužité)
├── experiments/
│   ├── configs/          # experimentální konfigurace P001–P006, CF001–CF003
│   ├── results/          # trénovací/evaluace JSON, audit, metriky
│   ├── visualizations/   # validační vizualizace a contact sheet manifest
│   └── logs/             # evaluační logy a README o chybějících train logy
├── scripts/
│   ├── prepare/          # konverze původních datasetů na YOLO (FLIR, LLVIP, TPD)
│   └── experiments/      # make_phase23_audit.py / make_phase23_figures.py
├── runs/experiments/     # tréninkové runy, váhy a results.csv (mimo Git)
├── tests/                # automatické testy (pytest)
├── docs/research/        # ARCHITECTURE_REVIEW, DATASET_METHODOLOGY, EXPERIMENTS,
│                        # MODEL_SELECTION, PHASE2_REPORT + figures/
├── docs/HISTORICAL_RESULTS.md
├── pyproject.toml        # instalace balíčku + konzolní příkaz `aidet`
├── requirements.txt      # runtime závislosti
└── README.md             # tento soubor
```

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
(pomalé, ale funkční). Tréninkové běhy v PHASE 2 byly na RTX 3070 Ti 8 GB.

## Použití

```bash
# Přehled datasetů a modelů
aidet info

# Validace datasetů (combined i person_combined)
aidet validate-data --dataset combined
aidet validate-data --dataset data/datasets/derived/person_combined/dataset.yaml

# Inference na obrázku / adresáři / videu
aidet predict --source data/samples/test_thermal.mp4 \
              --model models/yolov8s.pt \
              --output results/run1.mp4 --save-csv

# Rychlost (na reálném termálním videu; nejde o přesnost)
aidet benchmark --model models/yolov8s.pt --model models/yolov8s.onnx \
              --source data/samples/test_thermal.mp4 --frames 30 --input real

# Trénink (podle configs/model.yaml; používá person_combined)
aidet train --config configs/model.yaml

# Export .pt → .onnx
aidet export --weights models/yolov8s.pt --output models/
```

Výsledné experimentální konfigurace a eval skripty:

```bash
# Trénovací/evaluace JSON a audit
ls experiments/results/*_eval.json experiments/results/phase23_audit.json

# Přegenerovat audit z JSON + checkpointů (vyžaduje runs/experiments/**/weights)
python scripts/experiments/make_phase23_audit.py

# Přegenerovat grafy a contact sheet manifest
python scripts/experiments/make_phase23_figures.py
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
  (prázdný seznam = všechny třídy modelu) a parametry tréninku; tréninkový
  default je `person_combined`.
- `configs/pipeline.yaml` — defaulty pro `aidet predict`.
- Experimentální konfigurace jsou v `experiments/configs/` (P001–P006, CF001–CF003).
- Cesty v konfiguracích jsou relativní ke kořeni repozitáře; lze přepsat
  proměnnými `AIDET_DATA`, `AIDET_MODELS`, `AIDET_CONFIGS`, `AIDET_RESULTS`.

## Datasety

| Dataset | Umístění | Typ | Obrázků | Třídy | Použití |
|---|---|---|---|---|---|
| FLIR ADAS (thermal) | `data/datasets/processed/flir_adas` | skutečné termální (grayscale) | 5,142 | 5 | trénink/validace |
| Thermal Person Detector | `data/datasets/processed/thermal_person_detector` | termální (barevně zalámeme) | 8,110 | 1 (person) | trénink/validace |
| **combined (termální)** | `data/datasets/processed/combined` | srozumitelná sloučenina | **13,244** | 5 | referenční 5třídní datový soubor |
| **person_combined (derived)** | `data/datasets/derived/person_combined` | **jednoklasová deriváta** | 13,244 | 1 (person) | **hlavní trénink/validace** |
| LLVIP | `data/datasets/non_thermal/llvip` | **viditelné RGB** | 15,486 | 1 (person) | jen pro referenci, NENÍ termální |
| combined_test | `data/datasets/non_thermal/combined_test` | **viditelné RGB** (podmnožina LLVIP) | 160 | 5 | jen pro referenci |

`person_combined`: **13 244 obrázků, 31 759 person boxů, 1 484 prázdných
validních negativních labelů**; train 9 494, validation 1 596, test 2 154.
`combined` má stejné obrázky a rozdělení, ale 5 tříd; používá se jako
referencí/složená data, nikoli jako hlavní person-only dataset.

Podrobnosti, licence, formáty, známé problémy a důvod oddělení viditelných dat
jsou v [data/DATASETS.md](data/DATASETS.md) a
[docs/research/DATASET_METHODOLOGY.md](docs/research/DATASET_METHODOLOGY.md).

Kanonické rozdělení je v `data/datasets/processed/*/dataset.yaml` (cesta k
seznamům `data/datasets/splits/lists/...`). `combined` i `person_combined`
mají 9 494/1 596/2 154. Samostatné seznamy `flir_adas` (3 716/1 013/413) a
`thermal_person_detector` (5 778/583/1 741) jsou splits podle zdroje a slouží
jako provenance; hlavní `combined` a `person_combined` používají obsahové
clustery (sousední FLIR id, TPD video/scene id a cross-source pHash <= 4),
které jsou celé přiřazeny do jednoho splitu (skript
`scripts/prepare/make_person_combined_split.py`, seed 42). TPD měl 8 přesně
duplicitních snímků v tréninku — byly odstraněny (zdrojové soubory zůstaly
nedotčené), proto má 8 110 obrázků a 8 102 přiřazených; viz
`SPLIT_REPORT.json`.

Jeden duplicitní box zůstává označený k revizi v
`test/flir_adas__FLIR_09055_PreviewData.txt`; nebyl smazán. Nelze použít
LLVIP ani RGB datasety; thermální-only person detection zůstává.

Manifest ne-Git assetů: [data/ASSET_MANIFEST.json](data/ASSET_MANIFEST.json),
regenerace přes `scripts/prepare/make_asset_manifest.py`. V Gitu jsou jen
YAML/listy a metadata datasetů — ne obrázky ani labely. `in_git` znamená
skutečný obsah (obrázky/labely/váhy/media), `metadata_in_git` jen YAML/listy;
dva YOLOv8s exporty (`yolov8s.pt`, `yolov8s.onnx`) a výchozí sample video jsou
v Gitu. Licence: TPD CC-BY-4.0 a LLVIP oficiální nekomerční podmínky jsou
ověřené; FLIR a legacy indexy jsou výslovně označené jako neověřené.

## Experimenty a modely

Hlavní výsledky jsou v `experiments/results/*_eval.json` a v
`experiments/results/phase23_audit.json`. Všechny metriky v tabulce jsou z
**validačního** splitu (1 596 obrázků), ne z testu. `mAP` znamená mAP50:95;
`mAP50` je mAP@0.5. P/R/F1 jsou při score 0.25 a IoU 0.5; mAP používá
score 0.001.

| ID | Model | Role | mAP50 | mAP | P | R | F1 | Lat. ms | FPS | VRAM GB | Checkpoint |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P001 | YOLO26n | 5-epoch pilot | 0.553440 | 0.249762 | 0.5993 | 0.5221 | 0.5581 | 4.93 | 61.42 | 0.22 | 5.45 MB |
| P002 | YOLO11n | 5-epoch pilot | 0.526229 | 0.233932 | 0.6147 | 0.4911 | 0.5460 | 5.18 | 69.22 | 0.25 | 5.50 MB |
| P003 | RT-DETR-L | 5-epoch pilot | 0.405243 | 0.188564 | 0.2732 | 0.6809 | 0.3899 | 19.87 | 23.52 | 0.78 | 66.21 MB |
| P004 | Faster R-CNN R50-FPN-v2 | 5-epoch re-run | 0.447221 | 0.179355 | 0.2106 | 0.6561 | 0.3189 | 112.59 | 17.54 | 0.68 | 173.38 MB |
| P005 | RetinaNet R50-FPN-v2 | 5-epoch re-run | 0.545895 | 0.229061 | 0.4238 | 0.6871 | 0.5243 | 99.45 | 19.83 | 0.34 | 145.73 MB |
| P006 | SSDLite320-MobileNetV3 | 5-epoch weak config | 0.162323 | 0.057362 | 0.1608 | 0.3720 | 0.2245 | 29.78 | 127.12 | 0.05 | 15.15 MB |
| CF001 | YOLO26n | 20-epoch finalist | 0.598394 | 0.285946 | 0.5922 | 0.6119 | 0.6019 | 3.30 | 128.02 | 0.22 | 5.46 MB |
| CF002 | YOLO11n | 20-epoch control | 0.581321 | 0.276530 | 0.5730 | 0.6105 | 0.5912 | 3.43 | 122.94 | 0.25 | 5.51 MB |
| CF003 | RetinaNet R50-FPN-v2 | 20-epoch finalist | 0.757766 | 0.380463 | 0.5671 | 0.7995 | 0.6635 | 38.24 | 51.19 | 0.34 | 145.73 MB |

Poznámky:

- P001–P003 jsou 5-epoch piloty; jejich training JSON má legacy schéma bez
  per-epoch metriek/checkpointů, eval JSON je autoritativní. Nejsou
  přímo srovnatelné s 20-epoch CF běhy.
- P004/P005 jsou bezpečné re-runy s checkpointy a opraveným P/R matching;
  původní P004 měl NaN precision/recall ve všech epochách a **není** úspěšný.
  Původní P005 měl validní metriky, ale žádné checkpointy; zůstal jako
  historický referenční běh. Nové re-runy mají best/last checkpointy a
  ověřené SHA-256.
- P006 je slabá negativní konfigurace (eval mAP50 0.162323; tréninkový
  final epoch 0.083528). Není verdiktem o SSDLite obecně, ale o této
  konfiguraci.
- CF001/CF002/CF003 jsou 20-epoch potvrzovací běhy s max. 20 epochami a
  early stoppingem; žádné náročné tréninky neběžely souběžně. CF001 best
  epoch 14, CF002/CF003 best epoch 20. CF001/CF002 mají `results.csv`,
  CF003 má úplný JSON historie, ale žádný train log.
- CF003 interní training mAP50 je 0.596262; nezávislá eval dá 0.757766.
  Rozdíl je mezi interním/leaderboard metrikou a nezávislou eval metodikou,
  není to falešný výsledek; je to dokumentovaný rozdíl.
- Finalisté: **CF003** (nejvyšší mAP50/mAP, ale výrazně pomalejší/větší)
  a **CF001** (nejrychlejší/nejmenší finalist). CF002 je architektonický
  kontrolní běh, ne demonstrovaná nadřazenost nad CF001.
- Původní soubory `cf_yolo26n_long_eval.json`, `cf_yolo11n_long_eval.json`
  a `cf_retinanet_r50_fpn_long_override_eval.json` mají identické metriky
  jako kanonické CF eval, ale jiné latency/FPS; používají se kanonické
  `*_eval.json` z `cf001`/`cf002`/`cf003`.

Kompletní audit včetně checkpoint integrity, missing evidence a omezení:
`experiments/results/phase23_audit.json`. Grafy:
`docs/research/figures/01…06`. Kontaktní sheety pro každý validační model:
`experiments/visualizations/<run>/contact_sheet.jpg`, metadata v
`experiments/visualizations/visualizations_manifest.json`. Jednotlivé crops
jsou generované lokálně a ignorované; do Gitu jsou jen contact sheety a manifest.

## Testy a CI

```bash
python -m pytest -q
```

**53 testů** pokryvuje: konfigurace (včetně výchozího tréninku na
`person_combined`), scan/validaci datasetů včetně kanonických třísplitů
(bez přeshluhování a bez duplicit), single-class person dataset (jen třída 0),
chybějící absolutní cesty, sestavení a předání trénovacích argumentů (bez
duplicit), skutečný 1-epoch smoke trénink na malém vzorku, validaci datasetů,
načtení YAML přes Ultralytics, label validaci, thermal normalizaci, načtení
modelu, inference na obrázku, export videu + CSV, benchmark (syntetický vs.
skutečný vstup), CLI a odmítnutí nepodporovaného formátu, Git/licence stav
manifestu, audit schema a vizualizační manifest. Zvlášť jsou pokryté
P004-staré NaN metriky, finalisty a fakt, že test split není použit.

Výsledek: **53 passed** (torch 2.14.0+cpu, torchvision 0.29.0+cpu).
Kontrola `git diff --check` a `pip check` prochází.

### CI (bez velkých assetů)

`.github/workflows/tests.yml` běží na push/PR a nepřitáhne datasety ani váhy:
- `static` — konfigurace, manifest a audit schema (jen `pytest` + `pyyaml`;
  checkpoint test se v CI přeskakuje, protože `runs/experiments/**/weights`
  nejsou v Gitu),
- `train-args` — trénovací argumenty a 1-epoch smoke na malém syntetickém
  vzorku (torch CPU; žádné datasety, žádné váhy).

Plný suite potřebuje lokální datasety a váhy, takže do CI se nezahrnuje.
Smoke test **není** kompletní test suite.

## Poznámky k historickým výsledkům

Ve `results/historical/` jsou staré JSON/TXT výsledky z původního plánu
(včetně simulace na Jetson). Nejsou aktuální, neodpovídají tomuto
repozitáři a nejsou měřením přesnosti. Jsou zařazeny jako historické
záznamy s výhradou — viz [docs/HISTORICAL_RESULTS.md](docs/HISTORICAL_RESULTS.md).

## Známá omezení

- **Žádný produkční termální model ani deploy** — `models/` zůstává COCO
  pretrained; experimentální váhy jsou v `runs/experiments/**/weights` a zálohách.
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
- Původní P004/P005 checkpointy nebyly uloženy; zůstaly jen re-run checkpointy.
- CF001/CF002/CF003 train logy (a CF003 results.csv) nebyly k dispozici;
  JSON historie a eval logy jsou dostupné. Chybějící logy jsou zdokumentovány
  v `experiments/logs/README.md`, ne doplněny synteticky.
- Latency/FPS jsou měřené hodnoty z eval JSON; opakovaná měření se mohou
  lišit podle zátěže/zařízení. Pro srovnání používejte kanonický eval JSON.
- Benchmark měří rychlost, ne přesnost; syntetické snímky nejsou termální.
- Žádná integrace s kamerou/hardwarem v této fázi (zadání ji vyloučilo).
- Licence: CF001 je AGPL-3.0 (Ultralytics), CF003 používá torchvision
  weights; před produkčním nasazením je nutná licence review.

## Otevřené úkoly

1. PHASE 3 (prezentační web) **nebyla zahájena**; po schválení navrhnout a zrealizovat
   prezentaci podle `PHASE3_HANDOFF.md`. Žádný inference/deploy scope.
2. Revize jednoho duplicitního boxu v `test/flir_adas__FLIR_09055_PreviewData.txt`
   (zatím zachovaná, nesmazaná).
3. Archivace/chytrá evidence chybějících CF001/CF002/CF003 train logů/results.csv.
4. Licence a hardware/batch review pro případné produkční nasazení CF001/CF003.
5. Rozhodnutí, zda CI rozšířit o artefaktový/full suite; aktuální CI je
   statické + training-arg smoke.
6. Druhá nezávislá kontrola až po posledním commitem/pushu a kontrole GitHub Actions.

## Checkpoint a záloha

Před destruktivními změnami byl vytvořen kompletní checkpoint mimo Git:
`/home/hacktor/checkpoints/AIDetection_Phase1_20261216` (14 GB, ~165 tisíc
souborů) — původní kódy, modely, datasety, konfigurace a historické
výsledky. Obsahu i původní Git stav (commit). Obnovení: zkopírovat obsah
checkpointu zpět, nebo použít `git log`/větev.

Pro PHASE 2.3 byla vytvořena nová záloha před merge/push:
`/home/hacktor/backups/AIDet-phase2.3-20261217T130437Z.bundle` a
`...-worktree.tar.gz`. Požadované `AIDet-phase2.1-20261217T062210Z.bundle`
a `...-worktree.tar.gz` na začátku auditu **neexistovaly**; je to zaznamenáno
v `experiments/results/phase23_audit.json` jako missing evidence.