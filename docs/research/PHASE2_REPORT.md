# PHASE 2 report — thermal person detection pilots

Status: pilotní fáze dokončena pro P000–P006. Výsledky jsou omezené krátkým
tréninkem (5 epok) a nejsou průkazem produkční kvality. Testovací split byl
použit až na konec a k výběru hyperparametrů/modelu nebyl využit.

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
`pytest` → 46 passed.

## 2. Prostředí

- RTX 3070 Ti, 8192 MiB, driver 620.85.02, CUDA 12.6.
- `.venv`: Python 3.11.17, torch 2.14.0+cu126, torchvision 0.29.0+cu126,
  ultralytics 8.4.242, torchmetrics 1.9.0, pycocotools 2.x.

## 3. Piloti

Všechny běhy používají 5 epok (P000 je 1-iterační technický smoke), seed 42,
stejný `person_combined` dataset. P001/P002/P003 jsou Ultralytics; P004–P006
torchvision. P000 neslouží k porovnání.

| P | Model | mAP@0.5 | mAP@0.5:0.95 | mAP@0.75 | P / R / F1 | čas (s) | VRAM (GB) | Checkpoint |
|---|---|---:|---:|---:|---|---:|---:|---|
| P000 | YOLOv8n smoke | 0.1781 | 0.0725 | — | — | 58.3 | 0.97 | technický smoke |
| P001 | YOLO26n | 0.5682 | 0.2633 | — | 0.5424 / 0.6043 / — | 476.9 | 1.27 | ano (Ultralytics) |
| P002 | YOLO11n | 0.5453 | 0.2498 | — | 0.5420 / 0.5563 / — | 333.9 | 1.13 | ano (Ultralytics) |
| P003 | RT-DETR-L | 0.3734 | 0.1726 | — | 0.4288 / 0.4779 / — | 2669.6 | 2.13 | ano (Ultralytics) |
| P004 | Faster R-CNN R50-FPN-v2 | 0.4115 | 0.1653 | 0.0975 | N/A (starý runner) | 3380.7 | 1.73 | **ne** |
| P005 | RetinaNet R50-FPN-v2 | 0.4536 | 0.1813 | 0.1090 | 0.3686 / 0.5976 / 0.4560 | 2392.0 | 1.80 | **ne** (starý runner) |
| P006 | SSDLite320-MobileNetV3 | 0.0835 | 0.0213 | 0.0036 | 0.1113 / 0.3208 / 0.1652 | 544.0 | 0.25 | ano (mimo Git) |

Poznámky:

- P000 je 1 iterace / 1 epoka, takže není srovnatelný.
- P004/P005 běžely před fixem checkpointování; jejich metriky jsou platné,
  ale modelů nelze znovu spustit bez retrainu. P004 navíc nemá P/R z důvodu
  staré verze runneru (torchmetrics 1.9 neuměl tyto klíče); mAP zůstává.
- P006 konvergoval špatně (konečný train loss 3.83); je to validní negativní
  výsledek této konfigurace, ne absolutní vlastnost SSDLite. Checkpointy jsou
  zálohovány mimo Git v `/home/hacktor/backups/checkpoints/`.
- P001/P002/P003/P006 mají checkpointy; P004/P005 ne.

## 4. Co z toho plyne

1. YOLO26n (P001) je v tomto pilotním režimu nejlepší: nejvyšší val mAP@0.5
   (0.5682) i mAP@0.5:0.95 (0.2633), kratší čas než RT-DETR-L a přiměřený
   VRAM. YOLO11n (P002) je téměř shodný a ~30 % rychlejší, ale o málo nižší
   v mAP.
2. RT-DETR-L (P003) je ~5,6× pomalejší než P001/P002 a má nižší mAP; při
   tomto rozpočtu není objektivně zlepšením.
3. Torchvision rodina: RetinaNet (P005) > Faster R-CNN (P004) > SSDLite (P006)
   v mAP@0.5; i tak jsou pod YOLO. P005 je prakticky nejlepší torchvision
   variantou, ale ~1,6× pomalejší než P002.
4. Zisk z přechodu na torchvision není v kvalitě; pokud potřebujete konkrétní
   architekturu z tohoto sady, je RetinaNet R50-FPN-v2 rozumná druhá volba.

## 5. Omezení

- 5 epok je pilotní rozpočet; finální kvalita vyžaduje delší trénink a
  validaci na hold-outu.
- Testový split nebyl použit pro výběr; finální čísla na testu je třeba udělat
  jednou, až bude model/výběr stabilní.
- P004/P005 nemají checkpointy; P006 má, ale jeho konfigurace nebyla laděna.
- P000 je technický smoke, ne důkaz kvality.
- Žádná integrace dronu, Jetsonu, MAVLinku, mobilní aplikace ani externího
  hardwaru nebyla prováděna.

## 6. Artefakty a Git

- Konfigurace, skripty, JSON metriky a dokumentace v Gitu (`c925e87`,
  `77f8e4c`, `6e8fec6`, `4cd89ca`, …).
- Checkpointy a data mimo Git; P006 zálohován v
  `/home/hacktor/backups/checkpoints/p006_ssdlite_best.pt`.
- Žádný push; vše na `main` lokálně.

## 7. Doporučený další krok

Trénovat P001 (YOLO26n) déle s pevným rozpočtem, přidat ablaci grayscale/
replikace a augmentací, pak jednou zhodnotit vybraný model na testu. Druhým
kandidátem je P002. P005 je zajímavá torchvision reference, ale ne primární
kandidát.