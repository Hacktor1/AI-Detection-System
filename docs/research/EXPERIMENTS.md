# Plán experimentů (Phase 2)

**Datum:** 2026-12-16  
**Cíl:** skutečně natrénovat a porovnat termální detektory osob na `person_combined`, nejen připravit dokumentaci.  
**Hlavní dataset:** `data/datasets/derived/person_combined` (9,494/1,596/2,154; 31,759 person boxů).  
**Test:** pouze jednorázově na finálele; žádné ladění/hyperparametry na testu.

## 1. První akce a kontrola stavu

1. Audit HEAD/worktree — `main`, čistý strom, commit `a55f3e9` (oprava splitu).
2. Checkpoint mimo Git před většími změnami — tar v `/home/hacktor/backups/`.
3. Oprava `git_head` v `data/ASSET_MANIFEST.json` na aktuální commit.
4. Dokumentace: `docs/research/ARCHITECTURE_REVIEW.md`, `DATASET_METHODOLOGY.md`,
   tento plán; po výběru `MODEL_SELECTION.md` a `PHASE2_REPORT.md`.
5. Výzkum architektur — hotovo (viz ARCHITECTURE_REVIEW).
6. Audit dat/leakage — hotovo (viz DATASET_METHODOLOGY; 0 cross-split near-duplicates).
7. Hardware/VRAM — RTX 3070 Ti 8 GB, driver 620.85.02; PyTorch CUDA build se
   instaluje/ověřuje (pozorováno CPU-only torch v `.venv`).
8. Tento plán a pilotní běhy.

Pokud data/licence/GPU podpora chybí, popsat překážku a pokračovat v nezávislých
částech; nevymýšlet výsledky.

## 2. Srovnatelné podmínky pro všechny kandidáty

- stejný train/val/test split (`person_combined`);
- stejné vstupní data (termální, jedna třída `person`);
- rozlišení 640×640 (případně záměrná ablacia 960; pak samostatný experiment);
- augmentace: dokumentovaná, seed 42, mosaic/flip/scale/translate podle modelu;
- AMP pokud GPU; batch dle VRAM (záznam, ne skrytí chyby);
- optimizer/lr závisí na architektuře, ale záznam a základní hodnota stejné logiky;
- fixed seed, verze ultralytics/torch/torchvision, hardware, datum;
- předtrénované RGB COCO/RGB váhy jen inicializace; finální model trénovaný
  na termálních datech;
- každý experiment: ID, config, log, checkpoint, metriky, doba, VRAM, přesný
  reprodukční příkaz.

## 3. Pilotní běhy (ne desítky)

| ID | Model / impl. | Role | Epok | Batch | Poznámka |
|---|---|---|---:|---:|---|
| P000 | YOLOv8n (Ultralytics) | technický smoke | 1 | 8 | ověřit data/váhy/labelů, VRAM; není důkaz kvality |
| P001 | YOLO26n | YOLO nový | 5 | 8 | pilot na reálném tréninku |
| P002 | YOLO11n | YOLO reference | 5 | 8 | pilot |
| P003 | RT-DETR-L (Ultralytics/RT-DETR) | DETR | 5 | 2 | nízký kvórum kvůli VRAM; ověřit váhy |
| P004 | Faster R-CNN R50-FPN (torchvision) | two-stage CNN | 5 | 2 | konverze labelů, custom loop; VRAM |
| P005 | RetinaNet R50-FPN (torchvision) | one-stage CNN | 5 | 2 | jednoduchý one-stage protiklad |
| P006 | SSDLite MobileNet-V3 (torchvision) | lehký one-stage | 5 | 4 | edge/nízké VRAM baseline |

Podle výsledků rozhodnout: kdo dostane delší trénink/finalistu, kdo jen
dokumentaci, kdo náhrada. Neprovádět desítky nekontrolovaných běhů.

### 3a. Dosavadní pilotní výsledky

P000 byl dokončen jako technický smoke na GPU (1 epoka, 9,494 train /
1,596 val obrázků, 640×640, batch 8). Není důkazem kvality detekce:

| Metrika (val) | Hodnota |
|---|---:|
| Precision | 0.3349 |
| Recall | 0.1941 |
| mAP@0.5 | 0.1781 |
| mAP@0.5:0.95 | 0.0725 |
| best epoch | 1 |
| čas | 58.3 s |
| VRAM peak | 0.97 GB |

Výsledek je zapisán v `experiments/results/p000_smoke_yolov8n.json` a
`runs/experiments/p000_smoke_yolov8n/results.csv`. Test data zůstaly nepoužité.

P001 (YOLO26n, předtrénované, 5 epok, 640×640, batch 8, seed 42) byl dokončen:

| Metrika (val) | Hodnota |
|---|---:|
| Precision | 0.5424 |
| Recall | 0.6043 |
| mAP@0.5 | 0.5682 |
| mAP@0.5:0.95 | 0.2633 |
| čas | 476.9 s |
| VRAM peak | 1.27 GB |

P001 je první smysluplný běh na termálním `person_combined`; test data zůstala
nepoužitá. P002 (YOLO11n, stejné 5 epok/640/batch 8) byl dokončen:

| Metrika (val) | Hodnota |
|---|---:|
| Precision | 0.5420 |
| Recall | 0.5563 |
| mAP@0.5 | 0.5453 |
| mAP@0.5:0.95 | 0.2498 |
| čas | 333.9 s |
| VRAM peak | 1.13 GB |

P002 je ~30 % rychlejší než P001 s mírně nižší kvalitou; oba běhy mají stejný
split/config mimo architekturu. P003 (RT-DETR-L, batch 2 kvůli VRAM, 5 epok)
byl dokončen:

| Metrika (val) | Hodnota |
|---|---:|
| Precision | 0.4288 |
| Recall | 0.4779 |
| mAP@0.5 | 0.3734 |
| mAP@0.5:0.95 | 0.1726 |
| čas | 2669.6 s |
| VRAM peak | 2.13 GB |

RT-DETR-L je tento režim ~5,6× pomalejší než P001/P002 a má nižší val mAP;
proti P001/P002 nezvyšuje kvalitu při stejném rozpočtu epok.

P004 (Faster R-CNN R50-FPN-v2, batch 2 kvůli VRAM, 5 epok, 640×640) byl
dokončen:

| Metrika (val) | Hodnota |
|---|---:|
| mAP@0.5:0.95 | 0.1653 |
| mAP@0.5 | 0.4115 |
| mAP@0.75 | 0.0975 |
| čas | 3380.7 s |
| VRAM peak | 1.73 GB |

P004 má vyšší mAP@0.5 než P003, ale nižší mAP@0.5:0.95 než P001/P002 a je
přibližně 7× pomalejší než P001. Precision/recall pro P004 nejsou dostupné:
ten běh používal starou verzi runneru, která P/R pocházela z torchmetrics
1.9 (klíče tam nebyly) a neukládal checkpointy; mAP zůstává platné. Toto je
explicitní omezení experimentu, ne nula. Od tohoto commitu se checkpointy
ukládají a P/R se počítá vlastním greedy matchem; P005/P006 tento problém
nebudou mít.

P005 (RetinaNet R50-FPN-v2, batch 2, 5 epok, 640×640) byl dokončen:

| Metrika (val) | Hodnota |
|---|---:|
| mAP@0.5:0.95 | 0.1813 |
| mAP@0.5 | 0.4536 |
| mAP@0.75 | 0.1090 |
| Precision / Recall / F1 | 0.3686 / 0.5976 / 0.4560 |
| čas | 2392.0 s |
| VRAM peak | 1.8 GB |

P005 má lepší mAP@0.5 než P004/P003, ale nižší než P001/P002 a je ~5×
pomalejší než P001. P/R zde byly počítané novým matchem; checkpointy u P005
nebyly uloženy, protože ten běh startoval před fixem „save checkpoints“.
Jeho metriky jsou tedy platné, ale samotný model neumíme spustit znovu bez
retrainu.

P006 (SSDLite320-MobileNetV3, batch 4, 5 epok, 320×320) dokončil:

| Metrika (val) | Hodnota |
|---|---:|
| mAP@0.5:0.95 | 0.0213 |
| mAP@0.5 | 0.0835 |
| mAP@0.75 | 0.0036 |
| Precision / Recall / F1 | 0.1113 / 0.3208 / 0.1652 |
| čas | 544.0 s |
| VRAM peak | 0.25 GB |

P006 je nejslabší výsledek a loss konvergoval špatně (konečný train loss
3.83); to je validní negativní výsledek, ale není důkazem, že SSDLite je
univerzálně horší — konfigurace (lr 1e-3, 320 px, 5 epok) nemusí být pro něj
optimální. Checkpointy se u P006 uložily (mimo Git) a efektivní override
konfigurace zůstala uložená, takže P006 je reprodukovatelný.

Souhrn val mAP@0.5 / mAP@0.5:0.95 po P000–P006:

| P | Model | mAP@0.5 | mAP@0.5:0.95 | čas (s) |
|---|---|---:|---:|---:|
| P000 | YOLOv8n smoke | 0.1781 | 0.0725 | 68.1 |
| P001 | YOLO26n | 0.5682 | 0.2633 | 476.9 |
| P002 | YOLO11n | 0.5453 | 0.2498 | 333.9 |
| P003 | RT-DETR-L | 0.3734 | 0.1726 | 2669.6 |
| P004 | Faster R-CNN R50-FPN-v2 | 0.4115 | 0.1653 | 3380.7 |
| P005 | RetinaNet R50-FPN-v2 | 0.4536 | 0.1813 | 2392.0 |
| P006 | SSDLite320-MobileNetV3 | 0.0835 | 0.0213 | 544.0 |

P000 je technický smoke (1 epoka, 1 iterace) a neslouží k porovnání; P006
je řazen stejně jako byl běh, ale jeho špatná konvergence musí být brána jako
výsledek této konfigurace, ne jako absolutní vlastnost SSDLite.

Po pilotách může být potřeba ablacia:

- A1: grayscale/replikace 3 kanálů vs. 1kanálová první vrstva;
- A2: normalizace intenzity (dataset vs. per-image);
- A3: 640 vs. 960 (pokud VRAM);
- A4: augmentace (mosaic/mixup/flip) on/off.

Každá ablacia samostatný ID, config a výsledek; žádné skrývání neúspěchů.

## 4. Konfigurace a skripty

- `experiments/configs/p000_smoke_yolov8n.yaml` … `p006_*.yaml`
- `scripts/experiments/run_ultralytics_pilot.py` – spuštění YOLO/RT-DETR s
  základními nastaveními, zápis metrik/VRAM do JSON.
- `scripts/experiments/train_torchvision_detection.py` – Faster R-CNN/RetinaNet/
  SSDlite přes torchvision, konverze YOLO→pytorch, stejný split, metriky.
- `experiments/results/` – JSON/CSV metriky, logy, zápis checkpointů mimo Git
  (`runs/` nebo `/home/hacktor/backups/checkpoints/`).
- `experiments/visualizations/` – predikce/chyby (malé, licenčně povolené).

Reprodukce: přesný příkaz v každém resultu, verze zařízení, seed, config
SHA256, cesta ke checkpointu. Velké checkpointy necommitovat do Gitu; manifest
uveďte, kde jsou a jak získat.

## 5. Měření a metriky

Na val (stejný dataset/proces):

- Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95;
- FP/FN, confusion/detection summary;
- inference latency (předzpracování/inference/postprocessing, pokud možno),
  FPS, model size, VRAM/RAM;
- nároky na malé/vzdálené osoby, zakryté, podobné pozadí, těžké termální
  podmienky, FP podobné lidem;
- vizualizace predikcí a chyb.

Test: jednorázově pro finalisty, stejným pokrmem měření; žádné opakované
ladění po výsledku testu (dokumentovat, pokud se to stane).

## 6. Rozhodování a výběr

Vítěz neautomaticky nejrychlejší/největší. Kriterie: kvalita detekce, recall/FNR,
precision/FP, robustnost přes oba termální zdroje, rychlost, VRAM, velikost,
reprodukovatelnost, limity dat/licencí. Pokud je to nejednoznačné, více
finalistů a jasné kompromisy. Výsledek do `docs/research/MODEL_SELECTION.md`.

## 7. Rizika a řízení

- CUDA torch není inicialně v `.venv` (CPU-only): instalace CUDA buildu
  (`torch 2.14.0+cu126`, `torchvision 0.29.0+cu126`) nebo dokumentace CPU
  omezení; nic nevymýšlet.
- RT-DETR/DETR/Faster R-CNN mohou přesáhnout 8 GB: snížit batch/rozlišení,
  zapsat to; neprocházet chybu.
- Některé torchvision modely/varianty nemají vhodné předtrénované váhy nebo
  konverzi: dokumentovat a nabídnout náhradu.
- Licence AGPL/Enterprise u Ultralytics: výzkum OK, produkce vyžaduje licenci.
- Neúspěšné běhy zaznamenat s chybou/konfigurací; nesmazat.

## 8. Výstupy

`experiments/configs/`, `experiments/results/`, `experiments/visualizations/`,
`scripts/experiments/`, `docs/research/MODEL_SELECTION.md`,
`docs/research/PHASE2_REPORT.md`. Konfigurace/skripty/metriky/manifesty do Gitu,
velké váhy/checkpointy mimo Git.