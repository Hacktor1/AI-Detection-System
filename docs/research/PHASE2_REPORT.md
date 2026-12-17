# PHASE 2 report — thermal person detection pilots and Phase 2.3 audit

Status: pilotní fáze P000–P006 je ověřena; PHASE 2.2 (bezpečné re-runy,
smoke testy, CF001–CF003 a výběr finalistů) je dokončena. PHASE 2.3 byla
provedena jako konečný audit, validace a synchronizace. Výsledky jsou omezené
krátkým tréninkem (piloty 5 epok, potvrzení 20 epok) a nejsou průkazem
produkční kvality. Testovací split zůstává nedotčený; žádná finální
testovací evaluace ani testovací ladění byla nevykonána.

**PHASE 2.2/2.3 jsou uzavřeny jako audit; finální testovací evaluace,
produkční nasazení a licence/hardware review zůstávají otevřené.**

## 1. Data a splity

Hlavní dataset: `data/datasets/derived/person_combined/dataset.yaml`
(jedna třída `person`, pouze termální data; LLVIP není použit).

| Split | Obrázky | Person boxy | Prázdné labeli |
|---|---:|---:|---:|
| train | 9 494 | 22 576 | — |
| val | 1 596 | 3 710 | — |
| test | 2 154 | 5 473 | — |
| celkem | 13 244 | 31 759 | 1 484 |

Splity jsou clustrované podle obsahu (union-find + pHash 8×8 DCT ≤ 4), aby
stejné/zhášené scény nebyly v více splitech. Výsledek: 6 902 clusterů, max
velikost clusteru 306, **0 cross-split near-duplicate pairs**. Zdrojové seznamy
`flir_adas` a `thermal_person_detector` jsou jen provenance, ne rozhodující
split.

Ověření: `aidet validate-data --dataset combined` → PASS;
`aidet validate-data --dataset data/datasets/derived/person_combined/dataset.yaml`
→ PASS (prázdné labeli jsou validní background, ne chyba);
`pytest` → 53 passed.

## 1a. Phase 2.1 — dataset audit, runner fixes and reruns

Audit `person_combined` a `combined` ukázal, že počet obrázků zůstává 13 244
(9 494/1 596/2 154), ale počet person boxů se změnil z 29 582 na 31 759.
Příčina není přidání obrázků nebo nový split, ale label lookup v původním
`build_person`: starý kód hledal label pouze v kanonickém splitu a 847 FLIR
snímků přiřazených do val/test s labelem ve zdrojovém train označil jako
prázdné. Nový `find_label` hledá ve všech zdrojových splitech. Výsledek:

- 29 582 → 31 759 person boxů (+2 177);
- 54 863 → 59 525 všech boxů (+4 662); 25 281 → 27 766 ne-osobních (+2 485);
- 2 331 → 1 484 prázdných labelů (−847); 847 obrázků mělo skutečné anotace;
- 13 244 obrázků se neměnilo; train/val/test zůstávají 9 494/1 596/2 154;
- `combined`: stejná množina obrázků, 59 525 boxů, 0 prázdných, 0 chybných
  řádků; pozorované třídy 0–3, `nc: 5` v YAML, třída 4 se v snapshotu
  nevyskytuje.

Clusterace: 6 902 clusterů, max. 306, 6 186 TPD-only / 665 FLIR-only / 51
smíšených; 0 cross-split clusterů, 0 cross-split near-duplicit (pHash ≤ 4),
nejblížící se cross-split páry mají pHash 6 (23 dvojic), 0 přesných SHA
duplicit; 8 TPD duplicit bylo odebráno zdrojově. 1 484 prázdných labelů je
1 074 train / 166 val / 244 test, vše FLIR; jsou validní negativy. 31 759
boxů je třída 0, normalizované, kladné w/h; 1 duplicitní přesný box v
`test/flir_adas__FLIR_09055_PreviewData.txt` je pozorování, ne zásah do dat.
Sekvenční leakage není dokázán absencí: pHash 8×8 DCT a FLIR frame id
nezachytí všechny podobné scény; test zůstává nedotčený. Podrobně v
`DATASET_METHODOLOGY.md` §1a/1b.

Runner fixes: `_precision_recall_at_threshold` vracela `NaN`, protože
`_metrics_from_predictions` dělilo `tp/(tp+fp)` a `tp/(tp+fn)` bez ochrany
pro prázdné TP/FP/FN. Nyní jsou explicitní `tp/fp/fn`, bezpečné případy a
P/R/F1/thresholdy; přidány `initial_weights`, `validation`, `git_commit`,
`config_sha256`, `dataset_lists_sha256`, `checkpoints`/`checkpoint_dir` a
sha256 checkpointů. Prázdný target s detekcí na pozadí už nezvyšuje FP před
vyhodnocením IoU. Testy `test_precision_recall_threshold_perfect_and_false_positive`
a `test_precision_recall_threshold_empty_target_and_empty_prediction` to
pokryjí; celý pytest po posledních změnách **53 passed**.

Smoke re-runy s novým runnerem: P004 1 epoch/1 batch, 54.9 s, 1.45 GB,
P 0.0004917524560897128 / R 0.012398921832884097, tp 46 / fp 93 497 /
fn 3 664; P005 45.1 s, 1.40 GB, P 9.804722608056214e-05 /
R 0.003234501347708895, tp 12 / fp 122 378 / fn 3 698. První epoch je
očekávaně špatná; důležité je, že P/R nejsou NaN a checkpointy mají sha256.
Skutečné 5-epoch re-runy P004/P005 jsou dokončeny a ověřeny; jejich výsledky
jsou oddělené od starých běhů a nebudou s nimi slehány. P004: best epoch 4,
samostatná evaluace `best.pt` na plném val dala mAP@0.5 0,4472 / mAP@0.5:0.95
0,1794 / P 0,2106 / R 0,6561 / F1 0,3189 (TP 2 434 / FP 9 121 / FN 1 276).
P005: best epoch 5, mAP@0.5 0,5459 / mAP@0.5:0.95 0,2291 / P 0,4238 /
R 0,6871 / F1 0,5243 (TP 2 549 / FP 3 465 / FN 1 161). Oba mají `best.pt`/`last.pt`
se SHA256, `status: ok` a bez NaN. P005 zůstává referencoi; staré výsledky
P004/P005 zachovány a označeny jako pre-fix.

Phase 2.3 navíc aktualizoval dokumentaci, vytvořil
`experiments/results/phase23_audit.json` (checkpoint SHA256, missing evidence,
komparaci), 6 grafy a 10 validačních contact sheetů; P006 má eval mAP50
0.162323 / mAP 0.057362. CI zůstává statické + train-arg smoke, kompletní
suite je lokální (53 testů).

## 2. Prostředí

- RTX 3070 Ti, 8192 MiB, driver 620.85.02, CUDA 12.6.
- `.venv`: Python 3.11.17, torch 2.14.0+cu126, torchvision 0.29.0+cu126,
  ultralytics 8.4.242, torchmetrics 1.9.0, pycocotools 2.x.

## 3. Piloti a bezpečné re-runy (evaluace na val)

Všechny běhy používají seed 42 a stejný `person_combined` train/val split.
P000 je 1-iterace technický smoke; P001–P003 jsou 5-epoch piloty, P004–P006
5-epoch re-runy (P004/P005 před jejich re-runem měly originální běhy bez
checkpointů a P004 měl NaN P/R). Testovací split nebyl použit. `mAP` znamená
mAP50:95; `mAP50` je mAP@0.5. P/R/F1 jsou při score 0.25 / IoU 0.5.

| P | Model | Role | mAP50 | mAP | mAP75 | P / R / F1 | Čas tréninku (s) | VRAM (GB) | Checkpoint |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| P000 | YOLOv8n smoke | technický 1-iterace | 0.1781 | 0.0725 | — | — | 58.3 | 0.97 | technický smoke |
| P001 | YOLO26n | 5-epoch pilot | 0.553440 | 0.249762 | 0.180839 | 0.5993 / 0.5221 / 0.5581 | 476.9 | 0.22 | ano |
| P002 | YOLO11n | 5-epoch pilot | 0.526229 | 0.233932 | 0.172860 | 0.6147 / 0.4911 / 0.5460 | 333.9 | 0.25 | ano |
| P003 | RT-DETR-L | 5-epoch pilot | 0.405243 | 0.188564 | 0.145338 | 0.2732 / 0.6809 / 0.3899 | 2669.6 | 0.78 | ano |
| P004 | Faster R-CNN R50-FPN-v2 | 5-epoch re-run, best ep. 4 | 0.447221 | 0.179355 | 0.105824 | 0.2106 / 0.6561 / 0.3189 | 3396.5 | 0.68 | ano (best/last) |
| P005 | RetinaNet R50-FPN-v2 | 5-epoch re-run, best ep. 5 | 0.545895 | 0.229061 | 0.145330 | 0.4238 / 0.6871 / 0.5243 | 2391.8 | 0.34 | ano (best/last) |
| P006 | SSDLite320-MobileNetV3 | 5-epoch slabá konfigurace | 0.162323 | 0.057362 | 0.028556 | 0.1608 / 0.3720 / 0.2245 | 544.0 | 0.05 | ano (mimo Git) |

Poznámky:

- P001–P003 jsou pilotní 5-epoch běhy; jejich training JSON má legacy schéma
  bez per-epoch metriek/checkpointů, eval JSON je autoritativní. Nejsou
  přímo srovnatelné s 20-epoch CF běhy.
- P004/P005 jsou bezpečné re-runy s checkpointy a opraveným P/R matching;
  původní P004 měl NaN precision/recall ve všech epochách a **není** úspěšný.
  Původní P005 měl validní metriky, ale žádné checkpointy; zůstal jako
  historický referenční běh. Původní hodnoty (P004 0.4115/0.1653; P005
  0.4536/0.1813) zůstávají v `experiments/results/p004_*.json` /
  `p005_*.json` a jsou zakomentovány jako pre-fix.
- P006 je slabá negativní konfigurace: eval mAP50 0.162323 / mAP 0.057362,
  zatímco tréninkový final epoch dával 0.083528 / 0.021278. Není verdiktem
  o SSDLite obecně, ale o této konfiguraci (lr 1e-3, 320 px, 5 epok).
- P006 má checkpointy; P004/P005 re-runy mají `best.pt`/`last.pt` s SHA256.
  Původní P004/P005 checkpointy nebyly uloženy.
- Všechny evaluace vizualizací jsou na val; vizualizace a contact sheety
  obsahují model, experiment ID, threshold 0.25 a použitý eval JSON.

## 4. Co z toho plyne

1. 20-epoch běhy CF001 (YOLO26n) a CF002 (YOLO11n) mají mAP50 **0.598394** a
   **0.581321**; CF003 (RetinaNet R50-FPN-v2) **0.757766**. CF001 je
   nejrychlejší a nejmenší finalist; CF003 má nejlepší mAP, ale je ~11×
   pomalejší a větší. CF002 je architektonický kontrolní běh.
2. 5-epoch piloty P001 (YOLO26n) a P002 (YOLO11n) mají na nezávislé eval
   mAP50 **0.553440** a **0.526229** (R2 průběh: 0.5682/0.5453; P003:
   0.405243/0.188564). Jsou podloženy eval JSONy; zrychlení 5× proti CF003
   není ze dvou o 5 epok kratších běhů vyložené, protože řádový rozdíl
   (14×) je v rychlosti, ne v metrikách.
3. Torchvision rodina: RetinaNet (P005) 0.545895/0.229061 > Faster R-CNN
   (P004) 0.447221/0.179355 > SSDLite (P006) 0.162323/0.057362 v mAP@0.5;
   i tak jsou pod YOLO. P005 je prakticky nejlepší torchvision variantou,
   ale ~16× pomalejší než P001.
4. Zisk z přechodu na torchvision není v kvalitě; pokud potřebujete konkrétní
   architekturu z tohoto sady, je RetinaNet R50-FPN-v2 rozumná druhá volba.
5. P004/P005 originaile neměly checkpointy; P004 měl NaN P/R. Přesto jsou
   staré a nové výsledky zachovány odděleně. Výsledky CF001–CF003 jsou
   potvrzovací; P001–P003 pilotní.
6. **Žádný z těchto běhů není produkční model ani finální testový výsledek.**
   Původní plán měl produktizovat CF001/CF003, ale do ní nedošlo. Přesto
   není možné tvrdit, že CF003 je objektivně lepší: srovnání má
   metodologické hranice (vlastní trénink, snížená augmentace, různá
   tréninková doba, inference pro FAH s bossem; viz. PHASE2_REPORT §6).

## 5. Omezení

- 5 epok je pilotní rozpočet; finální kvalita vyžaduje delší trénink a
  validaci na hold-outu. CF001–CF003 byly potvrzeny 20 epokami, ale zůstávají
  výzkumné srovnání, ne produkční výběr.
- Testový split nebyl použit pro výběr; finální čísla na testu je třeba udělat
  jednou, až bude model/výběr stabilní a až po samostatném schválení.
- P004/P005 originální běhy nemají checkpointy (start před fixem); smoke
  re-runy mají `best.pt`/`last.pt` se sha256, skutečné 5-epoch re-runy také.
  P006 má checkpoint, ale jeho konfigurace nebyla laděna.
- P000 je technický smoke, ne důkaz kvality.
- CF001/CF002/CF003 train logy (a CF003 `results.csv`) nebyly k dispozici;
  JSON historie a eval logy jsou dostupné. Chybějící logy jsou zdokumentovány
  v `experiments/logs/README.md`, ne doplněny synteticky.
- Žádná integrace dronu, Jetsonu, MAVLinku, mobilní aplikace ani externího
  hardwaru nebyla prováděna.

## 6. Artefakty a Git

- Konfigurace, skripty, JSON metriky a dokumentace v Gitu (`c925e87`,
  `77f8e4c`, `6e8fec6`, `4cd89ca`, …).
- Checkpointy a data mimo Git; P006 zálohován v
  `/home/hacktor/backups/checkpoints/p006_ssdlite_best.pt`.
- PHASE 2.3 vytvořil `experiments/results/phase23_audit.json`,
  `experiments/logs/README.md`, vizualizace/contact sheety a grafy; záloha
  `/home/hacktor/backups/AIDet-phase2.3-20261217T130437Z.bundle` + worktree
  tar.gz byla vytvořena před merge/push. Požadované `AIDet-phase2.1-20261217T062210Z.*`
  na začátku neexistovaly.
- Žádný push v této sekci; finalizace přichází po ověření a commitování.

## 7. Doporučený další krok

Po Phase 2.2 jsou finalisté **CF003 (kvalita/recall)** a **CF001
(rychlost/edge)**; CF002 zůstává jako architekturní kontrola. P004/P005 jsou
reprodukovatelné re-runy a P005 je torchvision reference, ale ne finalisté.
Phase 2.3 dokončil audit, dataset validaci a synchronizaci; finální testovací
evaluace a produkční nasazení zůstávají otevřené. Další krok: jednou
vyhodnotit finalisty na testu po schválení výběru; případně přidat oddělené
FLIR/TPD robustnostní experimenty.
## 8. Phase 2.2 — smoke testy potvrzovacích konfigurací

Smoke testy (1 epoka, plný train/val, seed 42, stejný `person_combined`) ověřily
načtení konfigurace a vah, train/val pipeline, checkpointy se sha256, JSON,
VRAM a dobu běhu. Nejsou srovnatelné s 20-epoch CF běhy; jedna epoka je
očekávaně slabá.

| Smoke | Config / runner | Čas (s) | VRAM (GB) | mAP@0.5 | mAP@0.5:0.95 | P / R | Checkpointy |
|---|---|---|---:|---:|---:|---:|---|
| `cf_smoke_yolo26n` | `cf_yolo26n_long.yaml` / Ultralytics | 125,1 | 1,26 | 0,2627 | 0,09924 | 0,3855 / 0,2941 | `best.pt` + `last.pt`, 5 452 677 B |
| `cf_smoke_yolo11n` | `cf_yolo11n_long.yaml` / Ultralytics | 104,2 | 1,13 | 0,1647 | 0,06426 | 0,2974 / 0,2113 | `best.pt` + `last.pt` |
| `cf_smoke_retinanet` | `cf_retinanet_r50_fpn_long.yaml` / torchvision | 481,9 | 1,80 | 0,2066 | 0,06645 | 0,2261 / 0,3671 | `best.pt` + `last.pt`, 145 731 355 B |

Všechny smoke JSONy jsou v `experiments/results/`, checkpointy v
`runs/experiments/cf_smoke_*/weights/`, výsledky `status: ok`, bez NaN a bez
chyby. RetinaNet smoke měla pevný batch 2 (1,80 GB); YOLO26n/11n batch 8
(1,26/1,13 GB) — na 8 GB VRAM to je bezpečné a nemusel se měnit batch.
RetinaNet smoke měla stejný režim jako P005 (batch 2, 640, seed 42, 1 epoka),
takže je přímým smoke cvičením té konfigurace.

Poznámka k JSONu P005 re-runu: `config_file` ukazuje na
`p005_rerun_override.yaml`, který má obsahově stejné parametry jako
`p005_rerun.yaml` (5 epok, batch 2, seed 42, 640), ale hash je jiný. Pro
čistou reprodukovatelnost je nutné v JSONu uvést base config nebo výslovně
dokumentovat override; toto je vedené jako omezení, ne jako výsledek.

CF001/CF002 (20 epok; CF001 early stop po 14, CF002 bez early stoppingu) a
CF003 (RetinaNet, 20 epok) jsou dokončeny a vyhodnoceny na val (viz sekce 9
a 10); test split zůstává nedotčený. `PHASE 2.3` navíc vytvořil
`experiments/results/phase23_audit.json` s checkpoint SHA256, missing evidence
a komparaci všech modelů.

### 9. CF001–CF002 — potvrzovací běhy (val)

CF001 (YOLO26n) a CF002 (YOLO11n) běžely 20 epok, seed 42, batch 8, 640×640,
stejný `person_combined` train/val. `best.pt` z každého běhu byl znovu
vyhodnocen přes `scripts/evaluate_model.py` na plném val (1 596 obrázků,
batch 8, GPU); výsledky jsou čistě validační, test split nebyl použit.
CF001/CF002/CF003 jsou tři kandidáti; finální výběr je v sekci 10.

| Experiment | Model | Epok | Best epoch | Trénink mAP@0.5 / mAP@0.5:0.95 / P / R | Eval mAP@0.5 / mAP@0.5:0.95 / mAP@0.75 / P / R / F1 | TP/FP/FN | Lat. (ms) | FPS | VRAM (GB) | Checkpoint |
|---|---|---|---:|---|---|---:|---|---:|---:|---:|---|
| CF001 | YOLO26n | 20 (early stop 14) | 14 | 0,6347 / 0,3074 / 0,5925 / 0,6356 | 0,5984 / 0,2860 / 0,2296 / 0,5922 / 0,6119 / 0,6019 | 2 270 / 1 563 / 1 440 | 3,30 | 128,02 | 0,22 | `best.pt` 5 455 109 B, SHA256 `927a3ee0…` |
| CF002 | YOLO11n | 20 | 20 | 0,6063 / 0,2934 / 0,5539 / 0,6523 | 0,5813 / 0,2765 / 0,2254 / 0,5730 / 0,6105 / 0,5912 | 2 265 / 1 688 / 1 445 | 3,43 | 122,94 | 0,25 | `best.pt` 5 505 050 B, SHA256 `8aa9409a…` |
| CF003 | RetinaNet R50-FPN-v2 | 20 | 20* | 0,5963 / 0,2712 / 0,4977 / 0,7016 (interní) | 0,7578 / 0,3805 / 0,3351 / 0,5671 / 0,7995 / 0,6635 | 2 966 / 2 264 / 744 | 38,24 | 51,2 | 0,34 | `best.pt` 145 731 355 B, SHA256 `1725e16a…` |

\* CF003 `best_epoch` je 20 podle interního mAP@0.5:0.95; nezávislá evaluace
`best.pt` dala výše uvedené metriky. Interní validace runneru používá
`max_det=100` a odlišný koordinační/preprocessing režim, proto není přímě
srovnatelná s nezávislou evaluací.
Poznámky:

- CF001 vyhrává na všech evaluačních metrikách proti CF002 (mAP, P, R, F1)
  i na latenci; CF002 není rychlejší (3,43 ms vs 3,30 ms), takže její role je
  alternativní architektura/implementace, ne doložené zrychlení.
- CF003 má nejvyšší val mAP@0.5, mAP, mAP@0.75 a výrazně vyšší R/F1 než YOLO
  kandidáti, ale je ~11,6× pomalejší než CF001 (38,24 ms vs 3,30 ms) a ~27×
  větší checkpoint (145,7 MB vs 5,46 MB). Je to kvalitní/recall kandidát,
  ne real-time kandidát.
- Tréninková validace je odlišná od samostatné evaluace (průchod, batch,
  predikce pro mAP/P-R-F1); pro srovnání modelů je primární samostatná
  evaluace přes `evaluate_model.py`.
- CF001/CF002 používají name-specific override konfigurace
  (`cf_yolo26n_long_override.yaml`, `cf_yolo11n_long_override.yaml`); obsahově
  jde o stejné architektury a parametry jako base configy, jen jiné `name`.
  SHA256 override konfigurací jsou v JSONu (`c9443d28…` / `fb4e1ca7…`).
- Oba běhy mají `status: ok`, bez NaN, `best.pt`/`last.pt` se SHA256 a
  `experiments/visualizations/cf001_yolo26n` / `cf002_yolo11n`.

Reprodukce:

```bash
.venv/bin/python scripts/evaluate_model.py \
  --impl ultralytics \
  --config experiments/configs/cf_yolo26n_long.yaml \
  --weights runs/experiments/cf001_yolo26n/weights/best.pt \
  --batch 8 --device cuda --viz-dir experiments/visualizations/cf001_yolo26n
```

### 10. CF003 — RetinaNet potvrzení a finální výběr

CF003 (RetinaNet R50-FPN-v2, torchvision, batch 2, 640, seed 42) dokońčil 20
epok bez early stoppingu (best epoch 20 podle interního mAP@0.5:0.95), s
`status: ok`, `best.pt`/`last.pt` a SHA256:
`best.pt` `1725e16aa4a73b53eda4cb5d8edcba7eb0b984970becaf59a5689bea5ad506f0`,
`last.pt` `0ab0230010f4f8bb31b2bdfdbeed93f7a7575f3644ad61aebdd6160487ce2bf1`
(oba 145 731 355 B). Trénink 9 793,7 s, VRAM 1,80 GB.

Nedávná interní validace runneru dávala mAP@0.5 0,5963 a mAP 0,2712; toto
číslo **není** použité pro finální srovnání. Samostatná evaluace `best.pt`
přes `scripts/evaluate_model.py` na plném val (1 596 obrázků, batch 2, GPU)
dala:

| Metrika | Hodnota |
|---|---:|
| mAP | 0,38046 |
| mAP@0.5 | 0,75777 |
| mAP@0.75 | 0,33507 |
| Precision | 0,56711 |
| Recall | 0,79946 |
| F1 | 0,66353 |
| TP / FP / FN | 2 966 / 2 264 / 744 |
| Latencia (mean / p95) | 38,24 / 38,77 ms |
| FPS (wall) | 51,19 |
| VRAM / RAM | 0,34 GB / 2 206,3 MB |
| Čas evaluace | 31,2 s |

Vizuálizace: `experiments/visualizations/cf003_retinanet_r50_fpn` (1197 obrázků,
12 na kategorii + difficult background). JSON:
`experiments/results/cf003_retinanet_r50_fpn_eval.json`; tréninkový JSON:
`experiments/results/cf003_retinanet_r50_fpn.json`.

Reprodukce:

```bash
.venv/bin/python scripts/evaluate_model.py \
  --impl torchvision \
  --config experiments/configs/cf_retinanet_r50_fpn_long_override.yaml \
  --weights runs/experiments/cf003_retinanet_r50_fpn/weights/best.pt \
  --batch 2 --device cuda \
  --viz-dir experiments/visualizations/cf003_retinanet_r50_fpn
```

#### Finální výběr po PHASE 2.4.2 / PHASE 2.5

**CF001 (YOLO26n) je primární model; CF003 (RetinaNet R50-FPN-v2) je recall-oriented
fallback / second opinion, ne co-equal primary.** PHASE 2.4.2 final test (2,154 images, identical
unclipped GT, 5,473 boxes) gives:

| Model | mAP50:95 | mAP50 | mAP75 | P | R | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| CF001 | **0.307842** | **0.634483** | **0.263477** | **0.626657** | 0.630550 | **0.628597** | 3 451/2 056/2 022 |
| CF003 | 0.278037 | 0.615945 | 0.210116 | 0.509336 | **0.697789** | 0.588852 | **3 819**/3 679/**1 654** |

CF001 wins 5 of 6 quality metrics and is much faster/smaller (3.24 vs 38.06 ms; 134.31 vs
51.16 FPS; 5.46 MB vs 145.73 MB checkpoint). CF003 wins Recall/TP but has 1,623 more FP.
CF001 is the default real-time/edge choice; CF003 is a budgeted recall fallback/second opinion.
A two-tier use is defensible, but not both as co-equal primaries. CF002 remains a control.

The old clipped CF003 row (0.371361/0.748673/0.316370/0.568285/0.778549/0.657004;
4,261/3,237/1,212) is invalid for comparison (660 images / 1,079 boxes / 320.0 px GT diff).
The diagnostic CF001-clipped row is historical context only. Full details and hashes are in
`PHASE2_FINAL_REPORT.md` and `MODEL_SELECTION.md`.

Test split was not used before PHASE 2.4.2; the final test evaluation is now complete and is
not re-run. PHASE 2.2/2.3 history remains as documented. Open items are production deployment,
licence/hardware review and PHASE 3 (not started).
