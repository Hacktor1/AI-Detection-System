# AI DETECTION SYSTEM – PHASE 2.4
## Final Evaluation Preflight – CF001 vs CF003

| Položka | Hodnota |
|---|---|
| Datum | 2026-12-17 (Europe/Prague) |
| Repozitář | `Hacktor1/AI-Detection-System` |
| Větev | `main` |
| Preflight HEAD | `b3a2b241b168c8ab86d3a9ccb15902b353e369e2` |
| Dokumentace commit | `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8` |
| CI run | `50095293431` (obě joby success) |
| `origin/main` | `b3a2b241b168c8ab86d3a9ccb15902b353e369e2` (preflight); po dokumentaci `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8` |
| Pracovní strom | čistý (`git status --short --branch` bez výstupu) |
| Záloha před změnami | `/home/hacktor/backups/AIDet-phase2.4-pre-20261217T154952Z.bundle` |
| SHA256 zálohy | `687fa6c0e3dacc5da2430a441b1ef6405230c59b262a5d2ecc6447ca4d936be3` |
| Scope | příprava, audit a dokumentace; bez tréninku, bez testovací evaluace, bez změny checkpointů/datasetů/splitů, bez startu PHASE 3 |

Tento dokument je přípravný prefinalní preflight. Neobsahuje testovací metriky ani odhady. Cílem je doložit, že CF001 a CF003 lze bezpečně a reprodukovatelně evaluovat na valu, a že testovací split zůstává nedotčený.

## 0. Rychlý verdikt

- Oba best checkpointy a obě experimentální konfigurace jsou přítomné a mají doložené SHA256. Architektury, počet tříd a vstupní formát byly ověřeny.
- Existují nezávislé val-only evaluační JSONy pro oba modely se `status: ok`, 1 596 evaluačními obrázky a kompletními metrikami. Tyto výsledky se berou jako aktuální val-only evidence; nejsou to testovací metriky.
- Testovací split (2 154 obrázků) nebyl použit pro evaluaci, inference, metriky ani úpravy. `scripts/evaluate_model.py` výslovně odmítá `--split test`.
- Známé mezery jsou hlavně v metadatech checkpointů, v některých raw train logů a v tom, že eval JSON neobsahuje `max_det` ani environment. Tyto mezery jsou označeny jako `UNKNOWN`/gap; nejsou nahrazeny odhadem.
- DONE podmínky 1–4 jsou ověřené. Podmínky 5–6 (commit/push a GitHub Actions pro nový commit) budou splněny až po finálním commitu, pushu a kontrole běhu. Tímto dokumentem samotným nejsou splněny.
- Žádný nový trénink, žádná změna CF001/CF003 checkpointů, žádná změna datasetů nebo splitů, žádná testovací evaluace a žádný start PHASE 3 nebyly provedeny.

## 1. Bezpečnostní kontrola

### 1.1 Git, pracovní strom a záloha

Provedeno:

- `git fetch origin` – úspěšně.
- `git status --short --branch` – `## main...origin/main`, bez upravených/neužtrackovaných souborů.
- `git rev-parse HEAD` a `git rev-parse origin/main` – oba `b3a2b241b168c8ab86d3a9ccb15902b353e369e2`.
- `git ls-remote origin` – `HEAD` a `refs/heads/main` na `b3a2b241b168c8ab86d3a9ccb15902b353e369e2`.
- `git diff --check` – bez výstupu (žádné merge konflikty/whitespace chyby).
- `python -m pytest -q` – **53 passed**, 3 deprecation warnings (bez test failures).
- Záloha vytvořena před jakýmkoli zásahem do dokumentace:

```
Bundle: /home/hacktor/backups/AIDet-phase2.4-pre-20261217T154952Z.bundle
SHA256: 687fa6c0e3dacc5da2430a441b1ef6405230c59b262a5d2ecc6447ca4d936be3
Status: git bundle verify -> "is okay", complete history
Refs: main, origin/HEAD, origin/main = b3a2b241b168c8ab86d3a9ccb15902b353e369e2; tag pre-phase1.1-6fb86caf
Manifest: /home/hacktor/backups/AIDet-phase2.4-pre-20261217T154952Z.manifest.sha256
Head/status: .../AIDet-phase2.4-pre-20261217T154952Z.head / .status
```

Záloha je mimo repo a nebyla commitovaná. Obsahuje kompletní Git historii i referenci na tag `pre-phase1.1-6fb86caf`. Manifest obsahuje SHA256 checkpointů, konfigurací, eval JSON a split listů. Žádný force push, `reset --hard`, `clean -fd` ani přepisování historie nebyly použity.

### 1.2 Dataset a splity

Zdroj: `experiments/results/phase23_audit.json`, `experiments/results/cf001_yolo26n.json`, `experiments/results/cf003_retinanet_r50_fpn.json`, `data/datasets/splits/lists/person_combined/*.txt`.

| Split | Obrázky | SHA256 listu | Role |
|---|---:|---|---|
| `train` | 9 494 | `4f0fa4faff4cb1a7093a5213c1e12ff47cf36e238b777a3095119c9c6e966781` | trénink |
| `val` | 1 596 | `a6e511da6091ec576690796afd7affac2e22e35e8d7e8723ee480c0b22fd481b` | validace a evaluace |
| `test` | 2 154 | `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364` | zakázáno pro eval |
| kombinace | 13 244 | `af213ecfa329e638a0d8ac4ce4279459cf8579c840980c6e2ab40f4e45a2e855` | kontrolní commitment výsledků tréninku |

Poznámky:

- `phase23_audit.json` uvádí `images: 13244`, `train: 9494`, `val: 1596`, `test: 2154`, `person_boxes: 31759`, `empty_valid_negative_labels: 1484`, `person_combined_validation: PASS`, `combined_validation: PASS`, `test_split_used: false`.
- Globální počty boxů a prázdných negativních labelů jsou dataset auditní metadata, ne testovací metriky. Nebyly použity pro výběr modelu ani pro evaluaci.
- Oba training JSONy mají `dataset_lists_sha256 = af213ecfa329e638a0d8ac4ce4279459cf8579c840980c6e2ab40f4e45a2e855`, což odpovídá aktuální kombinaci listů. Tím je doloženo, že obsah split listů se od tréninku nezměnil.
- `tests/test_splits.py` a `tests/test_configs.py` ověřují disjoint train/val/test, délky 9 494/1 596/2 154 a sety. Celá suite prošla (53 passed).
- Žádný soubor datasetu ani split nebyl v této fázi upravován. `git status` je čistý.

### 1.3 Explicitní zákaz testovacího splitu

Testovací split **nebyl použit**:

- `scripts/evaluate_model.py` má `if args.split == "test": raise SystemExit("refusing to evaluate the test split here; use val until finalists are approved")` (řádky 497–498). Příkaz s `--split test` tedy nespustí evaluaci.
- Trénovací a evaluační cesty pracují s `train` a `val`; nejsou spouštěny inference nad testovacími snímky ani výpočet testovacích metrik.
- Neupravovány byly testovací soubory; `git status` zůstal čistý a SHA256 `test.txt` zůstává `f366f420...364`.
- Jediný test-related read je integritní: `wc -l` a SHA256 `test.txt` pro kontrolu rozdělení, případně `_dataset_lists_sha256`, které zahesaruje bajty všech tří listů (včetně `test.txt`) jako commitment. Tato funkce neparsuje testovací anotace, neinačí testovací obrázky a nezakládá model ani metriky. Pokud by byl požadován přísný file-access izolacní režim, je potřeba v budoucnu zahesarovat jen `train.txt`/`val.txt`; tato změna není v PHASE 2.4 provedena.
- Neexistují žádné testovací výsledky ani odhady; nebylo spuštěno žádné testovací spouštění.

## 2. Audit CF001 a CF003

### 2.0 Srovnávací přehled

| Položka | CF001 – YOLO26n | CF003 – RetinaNet R50-FPN-v2 |
|---|---|---|
| impl | `ultralytics` | `torchvision` |
| best checkpoint | `runs/experiments/cf001_yolo26n/weights/best.pt` | `runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt` |
| best bytes | 5 455 109 | 145 731 355 |
| best SHA256 | `927a3ee0ae4ca40336d3290943de9157b621ab0d3bcc33fc2674514b119d85b9` | `1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0` |
| last SHA256 | `13b9a86642f88072d38b85a03294219aa11068313319496d2c3a10ea2662fff3` | `0ab0230010f4f8bb31b2bdfdbeed93f7a7575f3644ad61aebdd6160487ce2bf1` |
| config | `experiments/configs/cf_yolo26n_long_override.yaml` | `experiments/configs/cf_retinanet_r50_fpn_long_override.yaml` |
| config SHA256 | `c9443d2811f7fa987e3acf2f5ceeeb2ea1e05960b113bae4657d3ea2748a197e` | `b86221e155fd9377c8d9dd43a32daf59a684e589e3eca8215c72646208b04892` |
| best epoch (training JSON) | 14 | 20 |
| val images | 1 596 | 1 596 |
| independent eval map | 0.28594595193862915 | 0.3804631233215332 |
| independent eval mAP50 | 0.5983938574790955 | 0.757765531539917 |
| independent eval mAP75 | 0.22964967787265778 | 0.33506667613983154 |
| independent eval P/R/F1 | 0.5922254109052961 / 0.6118598382749326 / 0.6018825401034071 | 0.567112810707457 / 0.7994609164420485 / 0.6635346756152126 |
| eval latency mean/p95/min | 3.30 / 3.79 / 2.49 ms | 38.24 / 38.77 / 34.51 ms |
| eval FPS / VRAM / RAM / wall | 128.02 / 0.22 GB / 1775.0 MB / 12.5 s | 51.19 / 0.34 GB / 2206.3 MB / 31.2 s |

### 2.1 CF001 – YOLO26n

#### Checkpoints a provenance

| Soubor | Bytes | SHA256 | Poznámka |
|---|---:|---|---|
| `runs/experiments/cf001_yolo26n/weights/best.pt` | 5 455 109 | `927a3ee0ae4ca40336d3290943de9157b621ab0d3bcc33fc2674514b119d85b9` | ultralytics checkpoint; `epoch=-1`, `best_fitness=None` |
| `runs/experiments/cf001_yolo26n/weights/last.pt` | 5 455 109 | `13b9a86642f88072d38b85a03294219aa11068313319496d2c3a10ea2662fff3` | koncový checkpoint; pro tuto fázi není rozhodující |

Best `pt` je ultralytics `DetectionModel` s `nc=1`, `names={0: 'person'}`, `task='detect'`, `scale='n'` a 2 533 886 parametry. Checkpoint obsahuje `train_args` s `split: val`, `epochs: 20`, `batch: 8`, `imgsz: 640`, `optimizer: AdamW`, `lr0: 0.002`, `max_det: 300`, `seed: 42`, `workers: 8`, `amp: true`, `pretrained: true`, `cos_lr: true`, `close_mosaic: 0`.

Metadata `epoch` a `best_fitness` v checkpointu nejsou uložená (`-1`/`None`). `best_epoch: 14` a `final_metrics` epoch 20 pocházejí z `experiments/results/cf001_yolo26n.json`, ne z checkpointu. To je doložený gap checkpoint metadata; nejsou to odhady.

Konfigurace `cf_yolo26n_long_override.yaml` obsahuje: `name: cf001_yolo26n`, `impl: ultralytics`, `model: yolo26n.pt`, `data: data/datasets/derived/person_combined/dataset.yaml`, `epochs: 20`, `batch: 8`, `imgsz: 640`, `device: 0`, `seed: 42`, `project: runs/experiments`, `workers: 8`, `amp: true`, `pretrained: true`, `exist_ok: true`, `mosaic: 1.0`, `close_mosaic: 0`, `fliplr: 0.5`, `scale: 0.5`, `translate: 0.1`, `optimizer: auto`, `lr0: 0.01`, `cos_lr: true`, `patience: 10`.

Poznámka k rozdílu YAML vs checkpoint: YAML uvádí `optimizer: auto` a `lr0: 0.01`; ultralytics `auto` rozložil na `AdamW` a `lr0: 0.002` v `train_args`. `max_det` je 300. Toto je autorita effective configu z tréninku, ne chyba v checkpointu.

Provenance: training JSON uvádí `git_commit = c1a95caa2e745b358fb86a0a591b80c6a8bb1ed3`. Tento commit obsahuje pouze `docs/research/PHASE2_REPORT.md`; override konfigurace a result JSON byly přidány později (`88c19ed` pro config, `b82c20d` pro result JSON). Obsah konfigurace i result JSON odpovídá aktuálním SHA256. Šlo tedy o launch v dirty worktree na `c1a95ca`; přesný stav neodchozených souborů není plně rekonstruovatelný. Content hashes jsou doložené a slušné.

#### Tréninkové metriky (interní validace)

| Epoch | mAP50-95 | mAP50 | Precision | Recall | Poznámka |
|---:|---:|---:|---:|---:|---|
| 14 (best) | 0.30744 | 0.63468 | 0.59248 | 0.63558 | `best_epoch` 14 |
| 19 | 0.30749 | 0.63043 | 0.57633 | 0.65854 | mírně vyšší mAP50-95, ale nižší mAP50 |
| 20 (final) | 0.30585 | 0.62825 | 0.58169 | 0.64825 | `final_metrics` |

Ultralytics fitness je zdánlivě `0.1 * mAP50 + 0.9 * mAP50-95`; pro epoch 14 vyjde přibližně 0.340164 a pro epoch 19 0.339784. Proto je epoch 14 považována za best i přesto, že epoch 19 má o tři desetiny procentní bod vyšší mAP50-95. Toto je vysvětlení, ne nová evaluace.

#### Nezávislá val-only evaluace

Zdroj: `experiments/results/cf001_yolo26n_eval.json` (config `cf_yolo26n_long_override.yaml`, SHA `c9443d28...197e`, weights `best.pt`, SHA `927a3ee0...85b9`). `status: ok`, `split: val`, `images_evaluated: 1596`.

| Metrika | Hodnota |
|---|---:|
| mAP (0.5:0.95) | 0.28594595193862915 |
| mAP50 | 0.5983938574790955 |
| mAP75 | 0.22964967787265778 |
| Precision @0.25 | 0.5922254109052961 |
| Recall @0.25 | 0.6118598382749326 |
| F1 @0.25 | 0.6018825401034071 |
| TP / FP / FN | 2270 / 1563 / 1440 |
| Latence mean / p95 / min | 3.30 / 3.79 / 2.49 ms |
| FPS | 128.02 |
| VRAM peak | 0.22 GB |
| RAM maxrss | 1775.0 MB |
| Wall time | 12.5 s |

Existuje i starší artifact `experiments/results/cf_yolo26n_long_eval.json` se základní konfigurací `cf_yolo26n_long.yaml` (SHA `eb4a4b7987d5e0cd3df9e9f797c6b652d132ead1a46aebb214c9311a2a276b38`) a odlišným latency/reprodukcí (mean 3.07 ms, FPS 137.62, RAM 1806.1 MB, wall 11.6 s). Ten není vybraný jako finální CF001 eval, protože nepoužívá override config odpovídající tréninku. Zůstává v repo jako historie; nesmí se mísit s finálním srovnáním.

#### Preprocessing, načítání a normalizace CF001

- CF001 používá ultralytics pipeline: `LetterBox` na 640 s paddingem 114, `ToTensor` dělá `/255` (výsledek 0–1) a zachová BGR pořadí kanálů (podle dokumentace `ToTensor`/`LetterBox`). Trénink používá ultralytics augmentace (mosaic 1.0, close_mosaic 0, fliplr 0.5, scale 0.5, translate 0.1, HSV defaults).
- Evaluace CF001 používá `model.predict` přes ultralytics loader; `_read_original_targets` čte YOLO normalizované `cx,cy,w,h`, převede je na absolutní `xyxy` a převede klasifikátor na label 1. Předpokládá jednu třídu a prázdné/ chybějící label soubory jsou tolerovány jako prázdné detekce.
- CF001 nevyužívá custom `YOLOImageDataset`; ten patří torchvision cestě.
- Žádná další thermal-specific normalizace není v evaluaci. Termální snímky jsou načteny jako obrázky a zpracovány standardním image pipeline.

#### Evaluační skript a parametry

`scripts/evaluate_model.py` je záměrně val-only. Pro CF001 byl použit:

```
--impl ultralytics
--config experiments/configs/cf_yolo26n_long_override.yaml
--weights runs/experiments/cf001_yolo26n/weights/best.pt
--split val
--score-threshold 0.25
--iou-threshold 0.5
--batch 8
--device 0
```

mAP pochází z `torchmetrics.detection.MeanAveragePrecision` na predikcích z low-confidence passu (`map_score_threshold = 0.001`); P/R/F1 pocházejí z vlastního greedy matcheru na práci `score >= 0.25`, `IoU >= 0.5`, jedna třída (label 1). Evaluace nezapíná `--limit` ani `--no-viz`; vizualizace jsou součástí výstupu. `max_det` v eval skriptu není explicitně nastaven; ultralytics default je 300. Eval JSON neobsahuje `max_det` ani environment.

Závislosti: Python 3.11.17, torch 2.14.0+cu126, torchvision 0.29.0+cu126, ultralytics 8.4.242, CUDA dostupné, `NVIDIA GeForce RTX 3070 Ti`. `cf001_yolo26n.json` má tento env; `cf001_yolo26n_eval.json` environment neobsahuje.

#### Známé mezery CF001

- Checkpoint `best.pt`/`last.pt` neobsahuje `epoch`/`best_fitness`; `best_epoch` je jen z training JSON. Checkpoint self-description je `UNKNOWN`.
- `runs/experiments/cf001_yolo26n/train.log` neexistuje; `results.csv` existuje. Tréninkové history a metriky jsou v JSON, takže hlavní evidence je kompletní, ale raw log není.
- `git_commit` v JSON (`c1a95ca`) neobsahuje config/result soubory; přidány později. Content SHA odpovídá, ale commit-level provenance není plná.
- Existují dvě CF001 eval JSONY s různými konfiguracemi; finální je `cf001_yolo26n_eval.json` (override), starší `cf_yolo26n_long_eval.json` (base) je historický artifact.
- Eval JSON neobsahuje `max_det` ani environment; kódové defaulty jsou doložené, ale ne v JSON.

### 2.2 CF003 – RetinaNet R50-FPN-v2

#### Checkpoints a provenance

| Soubor | Bytes | SHA256 | Poznámka |
|---|---:|---|---|
| `runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt` | 145 731 355 | `1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0` | čistý `state_dict` (OrderedDict), 362 klíčů; bez tréninkových metadat |
| `runs/experiments/cf003_retinanet_r50_fpn/weights/last.pt` | 145 731 355 | `0ab0230010f4f8bb31b2bdfdbeed93f7a7575f3644ad61aebdd6160487ce2bf1` | koncový checkpoint; pro tuto fázi není rozhodující |

Best `state_dict` se načetl strict do `retinanet_resnet50_fpn_v2` s `num_classes=2`: 0 missing keys, 0 unexpected keys. Model má 36 352 630 parametrů, `RetinaNetHead` s `classification_head.cls_logits.out_channels = 18` a `regression_head.bbox_reg.out_channels = 36`; backbone je `BackboneWithFPN`. Třídy: background + person (2). Tento strict load doložuje architekturu a kompatibilitu checkpointu, ale ne epoch/best metadata – ty nejsou v souboru.

Konfigurace `cf_retinanet_r50_fpn_long_override.yaml` obsahuje: `name: cf003_retinanet_r50_fpn`, `impl: torchvision`, `model: retinanet_resnet50_fpn_v2`, `num_classes: 2`, `data: data/datasets/derived/person_combined/dataset.yaml`, `epochs: 20`, `batch: 2`, `imgsz: 640`, `device: 0`, `seed: 42`, `optimizer: sgd`, `lr0: 0.001`, `weight_decay: 0.0005`, `pretrained: true`, `amp: true`, `project: runs/experiments`, `workers: 4`, `exist_ok: true`, `patience: 10`.

Provenance: training JSON uvádí `git_commit = c1a95caa2e745b358fb86a0a591b80c6a8bb1ed3`; tento commit obsahuje pouze `docs/research/PHASE2_REPORT.md`. Override config a result JSON byly přidány později (`88c19ed` pro config, `b0735ca` pro result JSON). Content SHA odpovídá aktuálním souborům; launch byl v dirty worktree na `c1a95ca`. Stejný provenance gap jako u CF001.

#### Tréninkové metriky (interní validace)

`best_epoch: 20`, `best_metrics == final_metrics`, `early_stopped: false`. Interní validace používala `max_det=100`, score 0.25, IoU 0.5, jedna třída label 1.

| Metrika | Hodnota |
|---|---:|
| mAP (0.5:0.95) | 0.27121761441230774 |
| mAP50 | 0.5962623953819275 |
| mAP75 | 0.21133585274219513 |
| Precision @0.25 | 0.4977055449330784 |
| Recall @0.25 | 0.7016172506738545 |
| F1 @0.25 | 0.5823266219239375 |
| TP / FP / FN | 2603 / 2627 / 1107 |

Tyto interní metriky nejsou přímě srovnatelné s nezávislou eval, protože eval používá plný `best.pt`, original coordinates, jiný preprocessing režim a jiné `max_det`. Pro výběr/finalizaci se používá nezávislá eval.

#### Nezávislá val-only evaluace

Zdroj: `experiments/results/cf003_retinanet_r50_fpn_eval.json` (config `cf_retinanet_r50_fpn_long_override.yaml`, SHA `b86221e1...4892`, weights `best.pt`, SHA `1725e16a...506f0`). `status: ok`, `split: val`, `images_evaluated: 1596`.

| Metrika | Hodnota |
|---|---:|
| mAP (0.5:0.95) | 0.3804631233215332 |
| mAP50 | 0.757765531539917 |
| mAP75 | 0.33506667613983154 |
| Precision @0.25 | 0.567112810707457 |
| Recall @0.25 | 0.7994609164420485 |
| F1 @0.25 | 0.6635346756152126 |
| TP / FP / FN | 2966 / 2264 / 744 |
| Latence mean / p95 / min | 38.24 / 38.77 / 34.51 ms |
| FPS | 51.19 |
| VRAM peak | 0.34 GB |
| RAM maxrss | 2206.3 MB |
| Wall time | 31.2 s |

Existuje duplicitní artifact `experiments/results/cf_retinanet_r50_fpn_long_override_eval.json` se shodnými metrikami/latency/SHA. Jde o stejný eval zapsaný pod jiným názvem; použitý je `cf003_retinanet_r50_fpn_eval.json`.

#### Preprocessing, načítání a normalizace CF003

- CF003 používá custom `YOLOImageDataset`: `Image.open(...).convert("RGB")`, letterbox na 640 s paddingem 114 (`ImageOps.expand`), potom `/255` a normalizaci `(x - 0.5) / 0.5` (výsledek −1 až 1). Bóxy jsou z normalizovaných YOLO `cx,cy,w,h` převedeny na absolutní `xyxy` a odfazovány letterboxem. Prázdné/chybějící label soubory vytvoří prázdné bóxy.
- Evaluace používá `YOLOImageDataset` a `_torchvision_eval_aligned`; predikce i ground-truth bóxy jsou odfazovány zpět do original coordinates. Metriky tedy pohlcují original-coordinate boxy, ne letterbox coords.
- Augmentace v tréninku je jen vertikální flip při 50% pravděpodobnosti; eval má `augment=False`.
- `max_det` pro interní validaci byl 100; eval skript nastavuje `MeanAveragePrecision` bez `max_det`, takže torchmetrics default je `None` (bez stropu). To je rozdíl proti internímu tréninku a gap v eval JSON.

#### Evaluační skript a parametry

Pro CF003 byl použit:

```
--impl torchvision
--config experiments/configs/cf_retinanet_r50_fpn_long_override.yaml
--weights runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt
--split val
--score-threshold 0.25
--iou-threshold 0.5
--batch 2
--device 0
```

mAP pochází z `torchmetrics.detection.MeanAveragePrecision` na všech predikcích modelu (žádný explicitní 0.001 filter; JSON mapuje `map_score_threshold = 0.001` jako nominální hodnotu). P/R/F1 pocházejí z vlastního greedy matcheru na práci `score >= 0.25`, `IoU >= 0.5`, jedna třída (label 1). Evaluace nezapíná `--limit` ani `--no-viz`; vizualizace jsou součástí výstupu. `max_det` není explicitně nastaven a eval JSON ho neobsahuje.

Závislosti: torch 2.14.0+cu126, torchvision 0.29.0+cu126, CUDA dostupné, `NVIDIA GeForce RTX 3070 Ti`; `cf003_retinanet_r50_fpn.json` má tento env (bez Python/ultralytics položek). `cf003_retinanet_r50_fpn_eval.json` environment neobsahuje.

#### Známé mezery CF003

- Best `state_dict` nemá epoch/best metadata; `best_epoch: 20` je z training JSON, ne z checkpointu. Checkpoint self-description je `UNKNOWN`.
- `runs/experiments/cf003_retinanet_r50_fpn/train.log` a `results.csv` neexistují; hlavní evidence je JSON s history/metrikami.
- `git_commit` (`c1a95ca`) neobsahuje config/result soubory; přidány později (`88c19ed`, `b0735ca`). Content SHA odpovídá, ale commit-level provenance není plná.
- Existují dvě identické CF003 eval JSONY; použitý je `cf003_retinanet_r50_fpn_eval.json`.
- Eval JSON neobsahuje `max_det` ani environment; kódové defaulty jsou doložené, ale ne v JSON.
- Interní tréninkové metriky (`max_det=100`) nejsou přímě srovnatelné s eval (bez stropu, jiný preprocessing/original coords).

### 2.3 Srovnání architektur a preprocessingu

| Oblast | CF001 | CF003 | Doporučení |
|---|---|---|---|
| Formát dat | YOLO labels, val 1 596, jedna třída | stejný `person_combined` YAML/val, jedna třída | formát je shodný |
| Metriky | torchmetrics mAP + greedy P/R/F1 | stejné knihovny a pravidla | metriky jsou koncipovány shodně |
| mAP predikce | low-confidence pass 0.001 | všechny predikce modelu | dokumentovat rozdíl; JSON uvádí 0.001 pro oba |
| P/R/F1 | greedy, score 0.25, IoU 0.5 | greedy, score 0.25, IoU 0.5 | definice TP/FP/FN shodné |
| Prázdné labely | tolerovány jako prázdné | tolerovány jako prázdné | chování shodné |
| Confidence | 0.25 pro P/R/F1; 0.001 pro mAP | 0.25 pro P/R/F1; 0.001 nominální pro mAP | srovnatelné, ale mAP implementace se liší |
| `max_det` | ultralytics default 300 | torchmetrics default None (bez stropu); trénink interně 100 | gap v eval JSON; doporučit explicitní zápis |
| Barvy/kanály | BGR (ultralytics loader) | RGB (PIL `.convert("RGB")`) | rozdíl; nenechat záměně |
| Normalizace | `/255` → 0–1 | `/255` → `(x-0.5)/0.5` → −1–1 | rozdíl; nenechat „identický“ |
| Letterbox | ultralytics `LetterBox` 640/pad 114 (cv2) | PIL resize/expand 640/pad 114 | princip shodný, implementace/rounding se liší |
| Batch | 8 | 2 | latency/FPS nejsou model-only metriky |
| Trénink augmentace | ultralytics (mosaic, flip, scale, …) | jen flip 50% | rozdíl; eval augmentace off |
| Latence/VRAM | operating pass timing; low-confidence pass mimo timing | per-batch forward; data loading částečně mimo timing | evidence existuje, přímé srovnání ne vede |

Praktický závěr: oba modely lze evaluovat stejným skriptem a na stejném val formátu, ale **není to uměle identický pipeline**. Pro smysluplné srovnání je nutné dokumentovat rozdíly v barvách, normalizaci, `max_det` a zdroji predikcí pro mAP. Není výhodné vynucovat jednu umělou normalizaci, která by odlišila tréninkové prostředí.

## 3. Reprodukovatelnost

### 3.1 Co je shodné

- Stejný `person_combined` dataset a stejný `val` seznam 1 596 obrázků.
- Stejný formát YOLO labelů (normalized `cx,cy,w,h`, jedna třída 0 → model label 1).
- Stejná knihovna metrik: `torchmetrics.MeanAveragePrecision` pro mAP a vlastní greedy matcher pro P/R/F1.
- Stejné operační práva: score 0.25, IoU 0.5, jedna třída, prázdné labely tolerovány.
- Stejný `scripts/evaluate_model.py` a stejné vstupní SHA checkpointů/konfigurací v eval JSON.

### 3.2 Co se liší

- Zdroj predikcí pro mAP: CF001 low-confidence pass 0.001; CF003 všechny predikce (bez explicitního filtru). JSON může uvádět 0.001 pro oba, ale implementace není bitově identická.
- `max_det`: CF001 ultralytics default 300; CF003 torchmetrics default None; interní trénink CF003 používal 100. Eval JSON `max_det` neobsahuje.
- Barvy a normalizace: BGR/0–1 vs RGB/−1–1; letterbox implementace se liší.
- Trénink augmentace a efektivní batch: 8 vs 2; latency/FPS nejsou čistě model metriky.
- Měření latence/VRAM: CF001 timing zahrnuje jen operating pass, CF003 per-batch forward; data loading a low-confidence pass se liší. Jednotná evidence existuje, ale přímé porovnání je potenciálně zavádějící.

### 3.3 Doporučení

- Pro finální srovnání použít existující val-only eval JSONY a jejich `config_sha256`/`weights_sha256`; nezapínat test.
- Pokud bude potřeba nová běžící evaluace, použít přesně stejné příkazy níže, zapsat nový JSON, do něj zahesarovat config/weights a poznamenat `max_det`/environment.
- Pro srovnání „ve stejném pipeline“ je nutný společný eval adapter s dokumentovaným preprocessingem; nezměňte to v rámci PHASE 2.4 a nepropojujte s tréninkem.
- Pro testovací split teprve po schválení finalistů v samostatné fázi; nezměňte `evaluate_model.py` tak, aby `test` přestal být odepřený, bez explicitního povolení a samostatného guardu.

## 4. Testovací split – přísný zákaz (detail)

Toto je opakovaně doložené potvrzení:

1. `scripts/evaluate_model.py` odmítá `--split test` (řádky 497–498) s explicitním note „use val until finalists are approved“.
2. Trénovací/evaluace používají `train`/`val`; nebyla spuštěna inference nad testovacími snímky.
3. Nebyly vypočítány žádné testovací metriky; nebyly připraveny testovací výsledky ani odhady.
4. Testovací soubory nebyly upraveny; `git status` je čistý, `test.txt` SHA zůstává `f366f4205163f51a1d760ae97a17152d7034678fa6917508993c43b6b3bea364`.
5. Jediný test-related read je integritní hash/list count; `_dataset_lists_sha256` zahesaruje bajty listů včetně `test.txt`, ale neparsuje anotace ani nepoužije je pro model/metric.
6. `phase23_audit.json` má `test_split_used: false`; `tests/test_splits.py` a `tests/test_configs.py` procházely.

Tím je testovací split v PHASE 2.4 považován za nedotčený. Jakmile budou finalisty schváleny, testovací evaluace musí být samostatná fáze s vlastním povolením a bez zasahu do tohoto preflightu.

## 5. Dokumentace, DONE podmínky a známé problémy

### 5.1 DONE checklist

| # | Podmínka | Stav | Doložení |
|---:|---|---|---|
| 1 | Oba checkpointy a konfigurace ověřené | ✅ | SHA256, strict load/architecture, config SHA, val eval JSON |
| 2 | Evaluace reprodukovatelná a zdokumentovaná | ✅ s gaps | `evaluate_model.py`, přesné příkazy, eval JSONY; mezery v `max_det`/env v JSON |
| 3 | Neznámé údaje jasně označené | ✅ | checkpoint metadata, eval JSON metadata, provenance gaps |
| 4 | Testovací split nedotčen | ✅ | `test_split_used: false`, skript odmítá `test`, čistý git, SHA `test.txt` |
| 5 | Dokumentace commitnutá a pushnutá | ✅ | `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8` na `origin/main`; pracovní strom čistý |
| 6 | GitHub Actions pro nový commit úspěšné | ✅ | run `50095293431` – `training smoke` i `static config/manifest tests` success |

Tabulka je aktuální po finálním CI: 5–6 splněny pro `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8` / run `50095293431`. Tato sekce je doplnění po CI; finální commit SHA a run ID budou v reportu.

### 5.2 Známé problémy a chybějící podklady

- **Checkpoint metadata**: CF001 `best.pt`/`last.pt` mají `epoch=-1`, `best_fitness=None`; CF003 best je čistý `state_dict` bez tréninkových metadat. `best_epoch` (14/20) je z training JSON. Checkpoint self-description je `UNKNOWN`.
- **Provenance commitu**: `git_commit c1a95ca` obsahuje pouze `PHASE2_REPORT.md`; config/result soubory byly přidány později. Content SHA odpovídá, ale přesný dirty-worktree stav není plně rekonstruovatelný.
- **Raw train logy**: `CF001 train.log` a `CF003 train.log/results.csv` neexistují; `CF001 results.csv` existuje. JSON history je primární evidence.
- **Eval JSON metadata**: `max_det` a environment nejsou v eval JSONY. Kódové defaulty jsou doložené (`torchmetrics max_det=None`; ultralytics default 300), ale ne v JSON.
- **Duplicitní/starší CF001 eval**: `cf_yolo26n_long_eval.json` má base config `eb4a4b79...` a jinou latency; finální je `cf001_yolo26n_eval.json` s override `c9443d...`. CF003 má dvě identické eval JSONY.
- **Preprocessing rozdíly**: BGR/RGB, 0–1 vs −1–1, různá letterbox implementace, mAP zdroj predikcí, `max_det`.
- **Latency/VRAM**: měření nejsou plně srovnatelné; používat jako indicative evidence, ne jako jediný kritérium.
- **Trénink vs eval interní metriky**: CF003 interní `max_det=100` a jiný režim nejsou přímě srovnatelné s eval; CF001 interní ultralytics metrics také ne.

Žádný z těchto bodů není blokátorem samotného preflightu; blokují plnou reprodukovatelnost bez doplnění metadat nebo bez nového eval běhu s explicitním `max_det`/environment.

### 5.3 Doporučené příkazy pro budoucí val-only evaluaci

CF001:

```bash
cd /home/hacktor/Projects/GitHub-Hacktor1/AI-Detection-System
.venv/bin/python scripts/evaluate_model.py \
  --impl ultralytics \
  --config experiments/configs/cf_yolo26n_long_override.yaml \
  --weights runs/experiments/cf001_yolo26n/weights/best.pt \
  --split val \
  --score-threshold 0.25 \
  --iou-threshold 0.5 \
  --batch 8 \
  --device 0 \
  --out experiments/results/cf001_yolo26n_eval.json
```

CF003:

```bash
cd /home/hacktor/Projects/GitHub-Hacktor1/AI-Detection-System
.venv/bin/python scripts/evaluate_model.py \
  --impl torchvision \
  --config experiments/configs/cf_retinanet_r50_fpn_long_override.yaml \
  --weights runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt \
  --split val \
  --score-threshold 0.25 \
  --iou-threshold 0.5 \
  --batch 2 \
  --device 0 \
  --out experiments/results/cf003_retinanet_r50_fpn_eval.json
```

Poznámky:

- Nepoužívat `--split test`; skript odmítne. Pokud budou finalisty schváleny, testovací evaluace musí být samostatná fáze s explicitním povolením a vlastním guardem.
- Přidat `--no-viz`, pokud nejsou potřeba vizualizace; JSON pak nebude obsahovat `visualizations_summary`.
- Po běhu zapsat/ověřit `config_sha256`, `weights_sha256`, `split`, `images_evaluated`, `imgsz`, `batch`, score/IoU, `max_det` (explicitně), environment a GPU. Aktuální eval JSON `max_det`/env neobsahuje.
- Pro opakovatelnost zaznamenat, zda běželo s vizualizacemi, `--limit` (pro final ne) a přesným GPU/CUDA stavem.
- Pro nový srovnávací běh obou modelů použít stejný val seznam a stejné score/IoU; nezapomenout na dokumentaci preprocessing rozdílů a `max_det`.

### 5.4 Git/CI finální postup

1. Tento dokument commitnout samostatně, např. `docs(phase24): add final evaluation preflight`.
2. Push standardně: `git push origin main`. Žádný force/reset/clean.
3. Ověřit shodu: `git fetch origin && git rev-parse HEAD origin/main && git ls-remote origin`.
4. Ověřit GitHub Actions pro nový commit: `gh run list --commit <new-sha> --limit 5` a počkat na dokončení; obě joby musí být `success`.
5. Pokud CI selže, opravit v samostatném commitu a pushnout znovu; nezakazovat historii a nepoužívat force.
6. Finální report uvést nový commit SHA, `origin/main` SHA, run ID a job conclusions; případně blokující problém.

Tento dokument obsahuje výsledky commit/push/CI pro `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8`; finální doplnění je následující commit.

### 5.5 Finální stav

- Dokumentace byla commitnutá jako `b65cb8f30bda3361f3e453f4c58f1b9df8fac6a8` a pushnutá na `origin/main`.
- GitHub Actions run `50095293431` pro tenhle commit byl zakončený `success`; obě joby (`training smoke`, `static config/manifest tests`) prošly.
- Tato sekce je doplnění po CI; tímto doplněním bude ještě jeden commit a jeho CI musí být `success` také. Finální commit SHA a run ID budou v reportu.

## 6. Souhrnné potvrzení

- **Testovací split nebyl použit**: 2 154 obrázků zůstaly nedotčené; žádná inference, metriky, úpravy ani výsledky. Jediný integritní read je hash/list count; `_dataset_lists_sha256` je commitment, ne trénovací/evaluací vstup.
- **Oba modely jsou auditovány**: checkpoints, SHA256, konfigurace, architektury, třídy, vstupní formát, preprocessing, normalizace, thresholds, eval skript, závislosti a val-only výsledky jsou doloženy výše.
- **Reprodukovatelnost**: stejný skript a val formát, ale rozdíly v barvách/normalizaci/`max_det`/mAP zdroji predikcí jsou výslovně dokumentovány. Není uměle vynucena identická pipeline.
- **Neznámé**: checkpoint self-description metadata, evaluační JSON `max_det`/environment a plná rekonstrukce dirty-worktree provenance; vše označené výslovně.
- **Blokátory**: pro PHASE 2.4 žádný. Pro plnou reprodukovatelnost/testovací fázi je nutno doplnit `max_det`/environment a provést samostatnou schválenou testovací fázi; to není součástí tohoto preflightu.
