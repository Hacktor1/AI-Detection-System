# Model selection — pilotní kandidáti

Doporučení pro další výzkum: **P001 YOLO26n** jako primární kandidát,
**P002 YOLO11n** jako rychlejší alternativa. P005 RetinaNet je zajímavá
torchvision reference; P003/P004/P006 nejsou pro další krok objektivně
vhodné bez dalšího ladění.

## Důvod

| P | Model | mAP@0.5 | mAP@0.5:0.95 | čas (s) | VRAM (GB) | Poznámka |
|---|---|---:|---:|---:|---:|---|
| P001 | YOLO26n | 0.5682 | 0.2633 | 476.9 | 1.27 | nejlepší kvalita a rozumná rychlost |
| P002 | YOLO11n | 0.5453 | 0.2498 | 333.9 | 1.13 | ~30 % rychlejší, mírně nižší mAP |
| P005 | RetinaNet R50-FPN-v2 | 0.4536 | 0.1813 | 2392.0 | 1.80 | nejlepší torchvision, ~5× pomalé |
| P004 | Faster R-CNN R50-FPN-v2 | 0.4115 | 0.1653 | 3380.7 | 1.73 | bez checkpointu, P/R N/A |
| P003 | RT-DETR-L | 0.3734 | 0.1726 | 2669.6 | 2.13 | ~5,6× pomalejší, nižší mAP |
| P006 | SSDLite320-MobileNetV3 | 0.0835 | 0.0213 | 544.0 | 0.25 | špatná konvergence, ne primární |
| P000 | YOLOv8n smoke | 0.1781 | 0.0725 | 58.3 | 0.97 | technický smoke, 1 iterace |

P001 vyhrává na obou metrikách valu i na čase proti RT-DETR-L; P002 je
rychlejší a s vysokou pravděpodobností dobrým kompromisem, ale mírně nižší
mAP. P005 dosahoval lepší výsledek než P004/P003, ale za ~5× čas P001. P006
nebyl laděn pro 320 px a jeho konverze byla špatná; nesmí se z toho vyvodit
absolutní verdikt o SSDLite.

## Omezení volby

- Všechny běhy jsou 5 epok (P000 1 iterace); vybraný model ještě není
  finálně trénovaný.
- Testový split nebyl použit pro výběr; finální evaluace na testu bude až po
  stabilizaci konfigurace.
- P004/P005 nemají checkpointy (start před fixem ukládání); P004 navíc nemá
  P/R. P006 má checkpoint, ale jeho konfigurace není optimalizovaná.
- P001/P002/P003 jsou Ultralytics mAP; P005/P006 mají torchmetrics mAP plus
  vlastní P/R/F1 nad score 0.25. P/R u Ultralytics v JSONu připadají z
  Ultralytics eval, takže mezi toolkity jsou P/R přibližně srovnatelné, ale
  přesně ne identické metodiky.
- Vše je na termálním `person_combined` datasetu; žádné RGB/LLVIP data.

## Následující krok

1. P001 přetrénovat delším rozpočtem (např. 30–50 epok) s pevným seedem a
   validačním monitoringem; zvážit augmentaci/rozlišení podle ablaci.
2. P002 provést stejný delší trénink jako kontrolu rychlosti/kvality.
3. P005 jen jako reference torchvision; pokud bude potřeba více architektur,
   ladit ji samostatně (lr, augmentace, rozlišení), ne přidávat další modely.
4. Jednou vybraný model zhodnotit na testu; výsledek zaznamenat do
   `docs/research/EXPERIMENTS.md` a `PHASE2_REPORT.md`.

Doporučený primární model pro další výzkum je proto **P001 YOLO26n**, s
P002 jako rychlou kontrolou; P005 je druhá rodina, P003/P004/P006 nejsou
primární kandidáti.