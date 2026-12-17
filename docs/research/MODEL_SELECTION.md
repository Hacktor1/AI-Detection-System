# Model selection — potvrzovací běhy CF001–CF003

Doporučení po Phase 2.2: **CF003 (RetinaNet R50-FPN-v2)** jako primární
kandidát podle kvality/recallu a **CF001 (YOLO26n)** jako rychlostní/edge
kandidát. **CF002 (YOLO11n)** není v tomto měření doloženě lepší než CF001 a
není mezi finalisty; zůstává jako architekturní kontrola.

Všechny čísla evaluací jsou na plném val (1 596 obrázků; batch 8 pro
Ultralytics, batch 2 pro torchvision, GPU). Test split nebyl použit.

## Tabulka

| Experiment | Model | Epok / best | Trénink mAP@0.5 / mAP@0.5:0.95 / P / R | Eval mAP / mAP@0.5 / mAP@0.75 / P / R / F1 | TP/FP/FN | Lat. ms / FPS | VRAM GB | Checkpoint |
|---|---|---|---:|---|---:|---|---:|---|
|| CF001 | YOLO26n | 20 / 14 (early stop) | 0,63468 / 0,30744 / 0,59248 / 0,63558 | 0,59839 / 0,28595 / 0,22965 / 0,59223 / 0,61186 / 0,60188 | 2 270 / 1 563 / 1 440 | 3,30 / 128,02 | 0,22 | 5 455 109 B, `927a3ee0…` |
|| CF002 | YOLO11n | 20 / 20 | 0,60625 / 0,29344 / 0,55390 / 0,65229 | 0,58132 / 0,27653 / 0,22540 / 0,57298 / 0,61051 / 0,59115 | 2 265 / 1 688 / 1 445 | 3,43 / 122,94 | 0,25 | 5 505 050 B, `8aa9409a…` |
| CF003 | RetinaNet R50-FPN-v2 | 20 / 20* | 0,59626 / 0,27122 / 0,49771 / 0,70162 (interní) | 0,38046 / 0,75777 / 0,33507 / 0,56711 / 0,79946 / 0,66353 | 2 966 / 2 264 / 744 | 38,24 / 51,2 | 0,34 | 145 731 355 B, `1725e16a…` |

\* CF003 `best_epoch` 20 je podle interního mAP@0.5:0.95; nezávislá evaluace
`best.pt` dala výše uvedené metriky. Interní validace runneru používá
`max_det=100` a odlišný koordinační/preprocessing režim, takže není přímě
srovnatelná s nezávislou evaluací; pro výběr je primární evaluační JSON.

Pro srovnání s piloty a re-runy:

| P | Model | Trénink mAP@0.5 / mAP@0.5:0.95 | Eval mAP@0.5 / mAP@0.5:0.95 | Poznámka |
|---|---|---|---:|---|
| P001 | YOLO26n (5 ep) | 0,56819 / 0,26329 | 0,55344 / 0,24976 | pilot, 5 epok |
| P002 | YOLO11n (5 ep) | 0,54533 / 0,24977 | 0,52623 / 0,23393 | pilot, 5 epok |
| P003 | RT-DETR-L (5 ep) | 0,37343 / 0,17261 | 0,40524 / 0,18856 | pilot, 5 epok |
| P004 | Faster R-CNN (5 ep) | 0,42842 / 0,17111 | 0,44722 / 0,17936 | re-run, best epoch 4 |
| P005 | RetinaNet (5 ep) | 0,45360 / 0,18130 | 0,54590 / 0,22906 | re-run, best epoch 5; starý pilot 0,4536/0,1813 |
| P006 | SSDLite320 (5 ep) | 0,08350 / 0,02130 | 0,16232 / 0,05736 | špatná konverze; checkpoint mimo Git (existuje) |

P001–P003 jsou pilotní 5-epoch běhy; P004/P005 jsou 5-epoch re-runy.
CF001/CF002/CF003 jsou 20-epoch potvrzovací běhy. P004/P005 jsou
reprodukovatelné re-runy, ale jejich val výsledky (mAP@0.5 0,4472 / 0,5459)
jsou pod CF003/CF001; P004 nemá vyšší R ani F1. P006 konvergoval špatně a
není kandidát.

## Důvod

1. **CF003** má nejvyšší val mAP@0.5 (0,7578), mAP (0,3805),
   mAP@0.75 (0,3351), R (0,7995) a F1 (0,6635); P (0,5671) je nižší než u
   CF001, ale recall/F1 výrazně. Je to kvalitní/recall kandidát; cena je
   38,24 ms, 51,19 FPS, 0,34 GB a 145,7 MB checkpoint.
2. **CF001** vyhrává na val mAP@0.5 proti CF002 (0,5984 vs 0,5813), na
   mAP@0.5:0.95 (0,2860 vs 0,2765), na P (0,5922 vs 0,5730) a je ~11,6×
   rychlejší než CF003 a ~0,96× rychlejší než CF002 (3,30 vs 3,43 ms);
   má nejmenší VRAM (0,22 GB) a checkpoint (5,46 MB). Je to rychlostní/edge
   kandidát, ne kvalitní leader.
3. **CF002** je druhý YOLO kandidát, ale v tomto měření je pod CF001 na
   mAP@0.5, mAP@0.5:0.95, P i latenci a pod CF003 na všech kvalitních
   metrikách; není rychlejší než CF001. Není doložená výhoda, která by
   ospořečila jeho místo mezi finalisty.
4. **P004/P005** jsou reprodukovatelné re-runy, ale jejich val výsledky
   (mAP@0.5 0,4472 / 0,5459) jsou pod CF001/CF002/CF003; P005 je torchvision
   reference, ne primární kandidát. P006 konvergoval špatně a není kandidát.

## Zvažované kriteria

- **Recall / false negatives:** CF003 R 0,7995 a 744 FN; CF001 R 0,6119 a
  1 440 FN; CF002 R 0,6105 a 1 445 FN. CF003 má výrazně nejnižší FN.
- **Precision / false positives:** CF001 P 0,5922 a 1 563 FP; CF002 0,5730 a
  1 688 FP; CF003 0,5671 a 2 264 FP. CF001 má nejvyšší P a nejméně FP;
  CF003 za to přichází na úkor recallu.
- **Robustnost na FLIR/TPD:** dataset je termální `person_combined`; RGB/LLVIP
  nejsou v trénování/evaluaci. Rozdíly mezi architekturami nelze přičíst
  k datové robustnosti bez oddělených FLIR/TPD experimentů.
- **Rychlost / paměť:** CF001 3,30 ms / 128,02 FPS / 0,22 GB / 5,46 MB;
  CF002 3,43 ms / 122,94 FPS / 0,25 GB / 5,51 MB; CF003 38,24 ms / 51,2 FPS /
  0,34 GB / 145,7 MB. CF001 je nejrychlejší a nejmenší; CF003 je ~11,6×
  pomalejší a ~27× větší než CF001.
- **Reprodukovatelnost:** všechny mají seed 42, fixovanou config, SHA256
  checkpointů a JSON/historii; CF001/CF002 používají override konfigurace se
  stejnými parametry jako base configy. CF003 má 20 historických epok a
  nezávislou evaluaci.
- **Licence:** YOLO26n/YOLO11n pod Ultralytics AGPL-3.0 (komerční použití
  vyžaduje posouzení/licenci); RetinaNet z torchvision má vlastní licence
  (kód BSD-3-Clause, váhy je nutné ověřit). To je rozhodovací kritérium pro
  produkční nasazení.

## Omezení volby

- Výběr je pouze na **val**; test split zůstává nedotčený a bude samostatný
  krok po schválení finalistů.
- 20 epok je maximální rozpočet; CF001 early stop po 14, CF002/CF003
  běžely 20 epok bez early stoppingu.
- P/R/F1 v `evaluate_model.py` jsou na prahu 0,25 a IoU 0,5; mAP používá
  nižší průchod predikcí (0,001) pro celý rozsah. To je explicitní metodika,
  ne skrytý rozdíl.
- CF001/CF002 používají name-specific override konfigurace; obsahově jde o
  stejné parametry jako base configy, ale hash se liší. P004/P005 re-runy mají
  podobnou poznámku k override.
- CF002 není rychlejší než CF001; pokud by příští měření ukázalo opačně,
  je třeba opravit měření/provoz, ne dosazovat očekávání.
- CF003 interní validace a nezávislá evaluace se liší (runner `max_det=100`
  a odlišný koordinační/preprocessing režim); finální čísla ber z
  `cf003_retinanet_r50_fpn_eval.json`, ne z tréninkové historie.
- CF003 je ~11,6× pomalejší a ~27× větší než CF001; pro real-time UAV nasazení
  je třeba explicitně zvážit hardware/batch, ne jen mAP.

## Následující krok

1. Finalisté: **CF003 + CF001**. CF002 zůstává jako architekturní kontrola.
2. Po schválení finalistů jednou provést test split a zapsat výsledky do
   `PHASE2_REPORT.md` a `EXPERIMENTS.md`.
3. Pro produkci ověřit licence konkrétních vah (Ultralytics AGPL; torchvision
   RetinaNet weights) a rozhodnout, zda kvalita (CF003), nebo rychlost
   (CF001) je priorita.
4. Případně přidat oddělené FLIR/TPD robustnostní experimenty; aktuální
   výběr platí pro `person_combined` val.
