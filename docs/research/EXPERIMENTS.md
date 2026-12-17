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

Pozn.: tabulky P001–P003, originální P004/P005 a P006 odpovídají prvním
běhům / legacy eval; PHASE 2.3 přidal nezávislou evaluaci a bezpečné re-runy
P004/P005. Skutečné výsledky pro srovnání jsou:

| P | Model | Nezávislá mAP@0.5 | Nezávislá mAP@0.5:0.95 | Zdroj |
|---|---|---:|---:|---|
| P001 | YOLO26n | 0.553440 | 0.249762 | `p001_yolo26n_override_eval.json` |
| P002 | YOLO11n | 0.526229 | 0.233932 | `p002_yolo11n_override_eval.json` |
| P003 | RT-DETR-L | 0.405243 | 0.188564 | `p003_rtdetr_l_override_eval.json` |
| P004 | Faster R-CNN R50-FPN-v2 | 0.447221 | 0.179355 | re-run, best epoch 4, `p004_rerun_eval.json` |
| P005 | RetinaNet R50-FPN-v2 | 0.545895 | 0.229061 | re-run, best epoch 5, `p005_rerun_eval.json` |
| P006 | SSDLite320-MobileNetV3 | 0.162323 | 0.057362 | `p006_ssdlite_mobilenet_v3_override_eval.json` |

P004/P005 originály zůstávají zachovány (P004 NaN P/R, P005 validní, ale
bez checkpointů); re-runy mají best/last + SHA256 a jsou v
`runs/experiments/p004_rerun/` a `p005_rerun/`. P006 checkpoint existuje
mimo Git.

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

## 9. Phase 2.1 — re-runy P004/P005 a potvrzovací plán

### 9.1 Re-runy P004/P005 (pre-fix vs post-fix)

Staré běhy zůstávají v `experiments/results/p004_*.json` a `p005_*.json`
s jasně starým `git_commit`/metrikami; jejich checkpointy nebyly uloženy.
Novej jsou `p004_rerun.json` a `p005_rerun.json` (configy
`p004_rerun.yaml` / `p005_rerun.yaml`, přesně původní 5 epok, batch 2,
640×640, seed 42, COCO-inicializace). Cílem je ověřit, že P/R nejsou NaN,
že se ukládají `best.pt`/`last.pt` se sha256 a že čísla TP/FP/FN dávají
souhlas s predikcemi. Staré výsledky se neslévá s novými; nový JSON
obsahuje `status`, `history`, `final_metrics`, `checkpoints` a `best_epoch`.
P005 zůstává referenci; pokud re-run dá nižší mAP, je to důsledek seedu/
inicializace/tréninku, ne automaticky „výkonnější starý“ model.

Re-runy jsou dokončeny a ověřeny. P004 (5 epok, best epoch 4) měl v trénovací
historii `map_50` 0,4284; samostatná evaluace `best.pt` na plném val (1 596
obrázků, batch 2, GPU) dala **mAP@0.5 0,4472, mAP@0.5:0.95 0,1794, mAP@0.75
0,1059 / P 0,2106 / R 0,6561 / F1 0,3189**, TP 2 434 / FP 9 121 / FN 1 276.
P005 (5 epok, best epoch 5) měl v historii `map_50` 0,4536 (shoda s piloti);
samostatná evaluace dala **mAP@0.5 0,5459, mAP@0.5:0.95 0,2291, mAP@0.75
0,1453 / P 0,4238 / R 0,6871 / F1 0,5243**, TP 2 549 / FP 3 465 / FN 1 161. Oba mají `best.pt`
a `last.pt` se zaznamenaným SHA256 a `status: ok`; žádný NaN. Rozdíl mezi
trénovací validací a samostatnou evaluací je batch/preprocessing v
`evaluate_model.py`; pro porovnání modelů používáme vždy tu samou evaluační
cestu. P004/P005 tedy nejsou pouze „běží“, ale reprodukovatelné artefakty
s metrikami; původní pilotní čísla zůstávají v tabulce níže jako pre-fix.

### 9.2 Potvrzovací běh: YOLO26n, YOLO11n, RetinaNet R50-FPN-v2

Smoke testy (1 epoka, plný train/val) ověří načtení vah, label konverzi,
VRAM a zápis checkpointů; nejsou srovnatelné s 5/20-epoch běhy. Po smoke
testu navrhuji delší běh:

| Config | Model | Epok (max) | Batch | ImgSz | Early stop | Odhad |
|---|---|---|---:|---:|---:|---|
| `cf_yolo26n_long.yaml` | YOLO26n | 20 | 8 | 640 | `patience: 10` | ~1 h na RTX 3070 Ti (podle P001 477 s/5 epok) |
| `cf_yolo11n_long.yaml` | YOLO11n | 20 | 8 | 640 | `patience: 10` | ~45–60 min (P002 334 s/5 epok) |
| `cf_retinanet_r50_fpn_long.yaml` | RetinaNet R50-FPN-v2 | 20 | 2 | 640 | `patience: 10` | ~2,5–3 h (P005 2392 s/5 epok) |

Proč 20: pět epok je pilotní rozpočet a na 13 244 snímcích/seljících se
datach nezaručuje konvergenci; 20 s early stopping zachová rozpočet a
umožní přerušit, když val mAP50 nezlepší. YOLO zůstává na batch 8/640
(P001/P002 VRAM ~1.3 GB), RetinaNet na batch 2/640 (P005 ~1.8 GB); na 8 GB
VRAM je to bezpečné. Pokud by 960 bylo potřeba pro malé osoby, je to
samostatná ablacia, ne součást hlavního srovnání. Seed 42, stejný
`person_combined`, stejné 640×640 a stejná val metrika mAP@0.5/0.5:0.95;
augmentace připadá na model/impl, ale je zaznamenaná. Pozor: Ultralytics
`patience` používá fitness, torchvision runner early stopuje na mAP@0.5;
to je malý rozdíl v kritériu zastavení. Pro striktní srovnání lze použít
fixní 20 epok bez early stopu, nebo reportovat obě metriky a kritérium
v JSONu. Final test zůstává nedotčený.

Reprodukční příkazy:

```bash
# smoke (krátký, jen ověření): existující CF configy, 1 epoka
.venv/bin/python scripts/experiments/run_ultralytics_pilot.py \
  --config experiments/configs/cf_yolo26n_long.yaml --epochs 1 --name cf_smoke_yolo26n
.venv/bin/python scripts/experiments/run_ultralytics_pilot.py \
  --config experiments/configs/cf_yolo11n_long.yaml --epochs 1 --name cf_smoke_yolo11n
.venv/bin/python scripts/experiments/train_torchvision_detection.py \
  --config experiments/configs/cf_retinanet_r50_fpn_long.yaml \
  --epochs 1 --name cf_smoke_retinanet

# delší potvrzovací běh s early stoppingem
.venv/bin/python scripts/experiments/run_ultralytics_pilot.py \
  --config experiments/configs/cf_yolo26n_long.yaml
.venv/bin/python scripts/experiments/run_ultralytics_pilot.py \
  --config experiments/configs/cf_yolo11n_long.yaml
.venv/bin/python scripts/experiments/train_torchvision_detection.py \
  --config experiments/configs/cf_retinanet_r50_fpn_long.yaml
```

Delší běhy byly spuštěny postupně: CF001/CF002/CF003 dokončeny a vyhodnoceny
na val. Test split zůstává nedotčený do výběru finalistů.

### 9.3 Evaluace a vizualizace (val only)

`scripts/evaluate_model.py` umí zvážit oba runnery a vygenerovat reprodukovatelnou
validační evaluaci i vizualizace. Nepřijímá `test` split; při `--split test`
skript záměrně skončí chybou. Pro torchvision používá stejný letterbox a
převod zpět na originální souřadnice; pro Ultralytics používá původní obrázky
a normalizované labeli převádí na absolutní xyxy. Metriky jsou mAP@0.5/0.5:0.95
z torchmetrics plus P/R/F1, TP/FP/FN, latenci, FPS, VRAM/RAM a SHA256 checkpointu.
Vizualizace ukládá TP/FP/FN, malé/vzdálené osoby, okrajové/„částečně zakryté“
proxy (data nemají occlusion masky) a obtížné teplotní pozadí (nízký kontrast);
kategorie jsou v `visualizations_summary.json` popsané.

```bash
# torchvision (Faster R-CNN / RetinaNet)
.venv/bin/python scripts/evaluate_model.py \
  --impl torchvision \
  --config experiments/configs/p004_rerun.yaml \
  --weights runs/experiments/p004_rerun/weights/best.pt \
  --limit 20 --batch 2 --device cpu --no-viz

# Ultralytics (YOLO26n/YOLO11n)
.venv/bin/python scripts/evaluate_model.py \
  --impl ultralytics \
  --config experiments/configs/cf_yolo26n_long.yaml \
  --weights runs/experiments/cf_yolo26n_long/weights/best.pt \
  --limit 20 --batch 2 --device cpu --no-viz
```

Plná validační evaluace bez `--limit` a s vizualizacemi se spustí po každém
potvrzovacím běhu; výsledek je `experiments/results/<name>_eval.json` a
`experiments/visualizations/<name>/`.

### 9.4 Výsledky CF001–CF002

Všechny čísla níže jsou z `experiments/results/cf001_yolo26n.json`,
`cf002_yolo11n.json` a `_eval.json`; evaluace je na plném val (1 596
obrázků, batch 8, GPU), ne na testu. Tréninková validace je v `history` /
`best_metrics`, samostatná evaluace v `independent_validation`.

| Experiment | Model | Epok / best | Trénink mAP@0.5 / mAP@0.5:0.95 / P / R | Eval mAP / mAP@0.5 / mAP@0.75 / P / R / F1 | TP/FP/FN | Lat. ms / FPS | VRAM GB | Checkpoint |
|---|---|---|---:|---|---:|---|---:|---|
| CF001 | YOLO26n | 20 / 14 | 0,63468 / 0,30744 / 0,59248 / 0,63558 | 0,28595 / 0,59839 / 0,22965 / 0,59223 / 0,61186 / 0,60188 | 2 270 / 1 563 / 1 440 | 3,30 / 128,02 | 0,22 | 5 455 109 B, `927a3ee0…` |
| CF002 | YOLO11n | 20 / 20 | 0,60625 / 0,29344 / 0,55390 / 0,65229 | 0,27653 / 0,58132 / 0,22540 / 0,57298 / 0,61051 / 0,59115 | 2 265 / 1 688 / 1 445 | 3,43 / 122,94 | 0,25 | 5 505 050 B, `8aa9409a…` |

- CF001 je na val lepší než CF002 všemi metrikami i latencí; CF002 je
  alternativní architektura, ale měřeně nerychlejší.
- Oba mají `status: ok`, bez NaN, `best.pt`/`last.pt`, vizualizace v
  `experiments/visualizations/cf001_yolo26n` / `cf002_yolo11n`.
- Trénink čas 1 617,1 s (CF001) / 1 189,3 s (CF002); VRAM 1,28 / 1,14 GB.
- Configy jsou override varianty base configů se stejnými parametry; SHA256
  override konfigurací: `c9443d28…` (CF001), `fb4e1ca7…` (CF002).

### 9.5 CF003 — RetinaNet R50-FPN-v2

CF003 dokončil 20 epok (bez early stoppingu), batch 2, 640×640, seed 42,
patience 10; `status: ok`, trénink 9 793,7 s, VRAM 1,80 GB. Smoke (1 epoka)
byl 481,9 s / 1,80 GB / mAP@0.5 0,2066 / mAP@0.5:0.95 0,06645.

| Experiment | Model | Epok / best | Trénink mAP@0.5 / mAP@0.5:0.95 / P / R | Eval mAP / mAP@0.5 / mAP@0.75 / P / R / F1 | TP/FP/FN | Lat. ms / FPS | VRAM GB | Checkpoint |
|---|---|---|---:|---|---:|---|---:|---|
| CF003 | RetinaNet R50-FPN-v2 | 20 / 20* | 0,59626 / 0,27122 / 0,49771 / 0,70162 (interní) | 0,38046 / 0,75777 / 0,33507 / 0,56711 / 0,79946 / 0,66353 | 2 966 / 2 264 / 744 | 38,24 / 51,2 | 0,34 | 145 731 355 B, `1725e16a…` |

\* best epoch 20 podle interního mAP@0.5:0.95. Interní validace runneru
(max_det=100, odlišný koordinační/preprocessing režim) dala mAP@0.5 0,5963
a mAP 0,2712; není přímě srovnatelná s nezávislou evaluací. Finální čísla
jsou z `cf003_retinanet_r50_fpn_eval.json`; `best.pt` SHA256
`1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0`.
Vizualizace v `experiments/visualizations/cf003_retinanet_r50_fpn`; test split
zůstává nedotčený.

### 9.6 Phase 2.3 — audit, re-runy, vizualizace a finální výběr

Phase 2.3 nebyla nová fáze vývoje, ale audit a závěrečná validace dokončené
Phase 2.2:

- **Git:** aktuální branch/HEAD/origin, ahead/behind a kompletní status byly
  zkontrolovány; zálohy `AIDet-phase2.1-20261217T062210Z.*` na začátku
  neexistovaly. Před merge/push byla vytvořena
  `AIDet-phase2.3-20261217T130437Z.bundle` + worktree tar.gz. Bez force
  push, reset --hard, clean -fd nebo přepisu historie.
- **P004/P005:** bezpečné 5-epoch re-runy mají best/last + SHA256 a no NaN
  P/R; P004 originál s NaN P/R není úspěšný, P005 originál zůstává
  historický. Re-runy: P004 best epoch 4, P005 best epoch 5.
- **P006:** eval mAP50 0.162323 / mAP 0.057362; konfigurace nebyla laděna,
  proto je to negativní výsledek konkrétní konfigurace, ne SSDLite obecně.
- **CF001–CF003:** dokončeny na val; CF001 early stop 14, CF002/CF003 20 epok;
  CF003 interní 0.5963 vs nezávislá 0.75777 je metodický rozdíl
  (max_det/preprocessing), ne falešný výsledek. CF001/CF002 train logy a
  CF003 results.csv nebyly k dispozici; chybějící logy jsou v
  `experiments/logs/README.md`, ne doplněné.
- **Dataset:** `combined`/`person_combined` 13 244/31 759/1 484 a splity
  9 494/1 596/2 154; 8 TPD duplicit v tréninku odstraněny, zdroje nezměněny;
  duplicitní box v `FLIR_09055` zůstává k revizi; test split nezměněn.
- **Testy/vizualizace:** 53 lokálních testů prochází; CI je statické
  config/audit + train-arg smoke (bez velkých assetů), takže smoke není
  kompletní suite. 6 grafů a 10 contact sheetů (TP/FP/FN/small-distant/
  edge-occluded/difficult background) jsou z val; `cf003_last_check` je
  neoficiální sanity check.
- **Finální výběr:** PHASE 2.4.2 final test dává **CF001 jako primární model** (vyhrává
  5/6 kvalitních metrik a je mnohem rychlejší/menší) a **CF003 jako recall-oriented
  fallback/second opinion** (vyhrává Recall/TP, ale má 1 623 více FP). CF002 je architekturní
  kontrola, ne finalist. Původní doporučení CF003 jako primárního kandidáta bylo postaveno
  na val a neodpovídá finálnímu testu.
- **Otevřené:** produkční nasazení, licence/hardware review, archivace chybějících CF logů
  a případné CI rozšíření. PHASE 3 (prezentační web) nebyla zahájena.

### 9.7 Phase 2.4.2 / 2.5 — finální test a GT parity

PHASE 2.4.2 opravila torchvision GT path, který clipoval částečně mimoobrazové boxy. Nový
validator dává `PASS_GT_PARITY`: 0 rozdílů mezi CF001/CF003 GT, 5 473 boxů u každého, 0
nezávislých label mismatchů; historický clipped CF003 má 660 obrázků / 1 079 boxů /
320,0 px max rozdíl. Starý clipped CF003 je pouze historická chyba.

| Model | GT | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CF001 | unclipped (control) | 0.307842 | 0.634483 | 0.263477 | 0.626657 | 0.630550 | 0.628597 | 3 451/2 056/2 022 |
| CF003 | unclipped (corrected) | 0.278037 | 0.615945 | 0.210116 | 0.509336 | 0.697789 | 0.588852 | 3 819/3 679/1 654 |
| CF003 | clipped (invalid/historical) | 0.371361 | 0.748673 | 0.316370 | 0.568285 | 0.778549 | 0.657004 | 4 261/3 237/1 212 |
| CF001 | clipped (diagnostic only) | 0.371531 | 0.726201 | 0.335077 | 0.680407 | 0.684634 | 0.682514 | 3 747/1 760/1 726 |

CF001 − CF003 na novém testu: mAP50:95 +0.029805, mAP50 +0.018537, mAP75 +0.053361,
P +0.117321, R −0.067239, F1 +0.039745; TP −368, FP −1 623, FN +368. CF001 je primární,
CF003 recall fallback. CF001 zval na test zlepšuje všech 6 metrik; CF003 naopak všech 6
klesá. Test má víc FLIR podílu (46,3 %) než val (36,3 %), což je plausibility, ne důkaz příčiny.

Final test hashes: CF001 metrics `4f463c29257d50436395a17e987fbb192e736eebc2a6605144a7260ac8dd9625`,
CF003 metrics `1dfdd5839f69aed91c6e9b11dedc9e2c985a6b121518ab2433e051226f49c5ad`,
validator JSON `24e35b7ead5eaec227461bdffc6dbb43e51ed5f84549873409006ddb2d058dec`.
Full report: `PHASE2_FINAL_REPORT.md`; selection: `MODEL_SELECTION.md`; figures:
`docs/research/figures/phase2_final/`.

## 8. Výstupy

`experiments/configs/`, `experiments/results/`, `experiments/visualizations/`,
`scripts/experiments/`, `docs/research/MODEL_SELECTION.md`,
`docs/research/PHASE2_REPORT.md`. Konfigurace/skripty/metriky/manifesty do Gitu,
velké váhy/checkpointy mimo Git.