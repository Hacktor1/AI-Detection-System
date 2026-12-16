# Použití a instalace

Krátký praktický průvodce pro běžný Linux (Python 3.10+). Žádný Jetson,
žádný CUDA a žádná hardware integrace nejsou nutné.

## 1. Instalace

```bash
cd AI-Detection-System
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Nebo bez instalace balíčku:

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

Ověření:

```bash
aidet --version
aidet info
```

`aidet` je konzolní příkaz z `pyproject.toml` (`aidet.cli:main`).
Bez instalace lze použít `python -m aidet` s `PYTHONPATH=src`.

## 2. Datasety

```bash
aidet info                 # seznam datasetů/modelů a počty
aidet validate-data        # validace všech datasetů v processed/
aidet validate-data --dataset combined
```

Očekávaný výsledek: `combined`, `flir_adas`, `thermal_person_detector` = PASS.
`llvip` leží v `non_thermal/` a má 5 degenerovaných boxů (viz
`data/DATASETS.md`).

## 3. Inference

```bash
# Video → annotované video + CSV
aidet predict --source data/samples/test_thermal.mp4 \
              --model models/yolov8s.pt \
              --output results/run.mp4 --save-csv

# Jeden obrázek
aidet predict --source data/datasets/processed/flir_adas/images/train/FLIR_00002_PreviewData.jpeg \
              --model models/yolov8s.pt --output results/scan.png

# Adresář obrázků → adresář s annotacemi
aidet predict --source data/datasets/processed/flir_adas/images/val \
              --model models/yolov8s.pt --output results/annotated

# Jen první N rámečků, jen osoby, jiné prahy
aidet predict --source data/samples/test_thermal.mp4 --model models/yolov8s.pt \
              --output results/clip.mp4 --max-frames 30 --classes 0 --conf 0.4
```

Poznámka: `models/yolov8s.pt` je COCO model (80 tříd). `--classes 0` znamená
COCO person, ne nutně naše unifikovaná třída 0. Po tréninku na našem datasu
bude model mít 5 tříd.

Výstupní formát podle přípony:

- `.mp4` / `.avi` → annotované video (mp4v),
- `.png` / `.jpg` → jeden annotovaný obrázek (při obrázkovém vstupu),
- adresář nebo koncovka bez přípony → adresář `frame_XXXXXX.jpg`.

Volby: `--conf`, `--iou`, `--imgsz`, `--max-frames`, `--classes 0 1 ...`,
`--device cpu`, `--save-txt` (YOLO label soubory), `--save-csv` (frame,
class, label, confidence, x, y, w, h), `--json` (soubor s metrikami běhu).

## 4. Trénink

```bash
aidet train --config configs/model.yaml
```

Config `configs/model.yaml` obsahuje sekci `training` (model, data, epochs,
imgsz, batch, patience, project/name, device, augmentace). Trénink používá
Ultralytics `YOLO(...).train(...)`; GPU se vybere automaticky, jinak CPU.

Trénink **není** součástí fáze 1 — slouží jako příprava pro PHASE 2.
Dataset `configs/model.yaml` ukazuje na `data/datasets/processed/combined`
(termální, 13,252 obrázků). Než spustíte trénink, rozdělte data podle zdroje
a vyčistite 5 degenerovaných boxů v LLVIP, pokud byste LLVIP znovu přidal.

## 5. Export

```bash
aidet export --weights models/yolov8s.pt --output models/
```

Výsledek je `models/yolov8s.onnx` (nebo jméno podle zdroje). Volby:
`--half`, `--dynamic`, `--opset`, `--imgsz`, `--no-simplify`.

Poznámka: export pracuje s kopíou váhy do dočasného adresáře, takže
nezhodnotí původní soubor a nezapíše vedle něj jiný format.

## 6. Benchmark rychlosti

```bash
aidet benchmark --model models/yolov8s.pt --model models/yolov8s.onnx \
              --source data/samples/test_thermal.mp4 --frames 30 --input real
```

Výsledek je JSON v `results/` (timestamped) a obsahuje `input_kind`
(`real`/`synthetic`) a poznámku, zda jde o rychlost, ne přesnost.
Syntetická měření:

```bash
aidet benchmark --model models/yolov8s.pt --source ignored --frames 10 --input synthetic
```

Syntetická měření nejsou termální data a neslouží jako důkaz přesnosti.

## 7. Testy

```bash
python -m pytest -q
```

17 testů; včetně validace datasetů, inference, videu+CSV, benchmarku a CLI.

## 8. Problémy a řešení

- `FileNotFoundError: Model not found` → zkontrolujte cestu; relative paths
  se vyřešují od kořene repozitáře.
- `Unsupported model format` → podporovány jsou jen `.pt` a `.onnx`
  (TensorRT/Jetson engines byly odstraněny).
- `Cannot open source` → cesta neexistuje, není to obrázek/video, nebo je
  kamera nedostupná.
- Prázdné detekce → zkuste nižší `--conf` a vhodnější `--imgsz`; u COCO
  modelu na termálním obraze může být počet detekcí nízký.
- Chybějící dataset v `validate-data` → zkontrolujte `data/datasets/processed/`
  a cesty v `dataset.yaml`.

## 9. Struktura konfigurací

- `configs/model.yaml` — inference (`model:`) a trénink (`training:`).
- `configs/pipeline.yaml` — defaulty `aidet predict`.
- Environment variables: `AIDET_DATA`, `AIDET_MODELS`, `AIDET_CONFIGS`,
  `AIDET_RESULTS` (přepíšou výchozí adresáře).
