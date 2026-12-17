# Review architektur pro detekci osob z termálních snímků

**Fáze:** 2 – výzkum architektur  
**Datum:** 2026-12-16  
**Repozitář:** `Hacktor1/AI-Detection-System`, větev `main`  
**Cíl:** vybrat reprezentativní kandidáty pro reálné experimenty na termálním datasetu `person_combined`.

## 1. Rámec hodnocení

Model hodnotíme podle:

1. původní publikace a rok,
2. oficiální repozitář a dostupnost předtrénovaných vah,
3. licenci kódu i vah (pro výzkum i případnou redeployaci),
4. požadavků na GPU/VRAM a reálnou provozní cenu,
5. podpoří trénování i inference (Python, export),
6. kompatibilitou s jednoklasovou detekcí `person`,
7. schopností rozumně trénovat na našich datech (13,244 termálních obrázků, 31,759 person boxů),
8. výhodách/omezeních pro termální snímky (grayscale/LWIR, malé objekty, statické kamera).

Nezahrnuju populárnost ani reklamní tvrzení. Modely bez dostupné implementace/vah se dokumentují jako „nepošlo“ s náhradou.

**Pevná pravidla fáze 2:**

- vstupem modelu jsou výhradně termální obrazová data;
- LLVIP (RGB) nesmí být použit pro trénink, validaci ani test;
- RGB předtrénované váhy jsou povolené jen inicializace; finální model musí být dotrénován a vyhodnocen na termálních datech;
- hlavní úloha je jednoklasová detekce `person`;
- testová data se použijí jednou, až na závěrečné porovnání finalistů.

## 2. Přehled podle rodin

### 2.1 YOLO

| Model | Rok | Oficiální repo | Předtrénované váhy | Licence kódu/vah | Požadavky GPU/VRAM | Poznámky |
|---|---:|---|---|---|---|---|
| YOLOv5 | 2020 | `ultralytics/yolov5` | `yolov5n/s/m/l/x.pt` (COCO) | AGPL-3.0 / Enterprise | low–mid; 640 px, batch 8–32 na 8 GB | klasika, stabilní, silný ekosystém; AGPL pro uzavřený produkt |
| YOLOv8 | 2023 | `ultralytics/ultralytics` | `yolov8n/s/m/l/x.pt` (COCO) | AGPL-3.0 / Enterprise | low–mid; 640 px | anchor-free, head/tail, jednoduchý API; AGPL |
| YOLO11 | 2024 | `ultralytics/ultralytics` | `yolo11n/s/m/l/x.pt` (COCO) | AGPL-3.0 / Enterprise | low–mid; 640 px | novější architektura, efektivnější než v8; AGPL |
| YOLO26 | 2026-01 | `ultralytics/ultralytics` | `yolo26n/s/m/l/x.pt` (COCO/detection) | AGPL-3.0 / Enterprise | low–mid; 640 px | end-to-end, NMS-free, edge-first; no P2/P6 weights; AGPL |
| YOLO12 | 2025/2026 | `ultralytics/ultralytics` (community release) | detekční varianty | AGPL-3.0 / Enterprise | low–mid | attention-centric; detekce, bez segmentace; ověřit verzi/váhy |

YOLO je pro tento projekt primární kandidát: jednoduchý trénink, export ONNX/TensorRT, slučitelnost s 1 třídou a dostupné váhy. RGB COCO váhy lze použít jako inicializaci; trénink na termálních datech je povinný. Pro termální data je vhodná replikace grayscale na 3 kanály nebo úprava první konvoluce; normalizace musí být konzistentní.

### 2.2 Transformer / DETR

| Model | Rok | Oficiální repo | Předtrénované váhy | Licence kódu/vah | Požadavky GPU/VRAM | Poznámky |
|---|---:|---|---|---|---|---|
| DETR | 2020 | `facebookresearch/detr` | DETR-R50/ResNet-101 (COCO) | Apache-2.0 | high; 8–24 GB, 640+ | end-to-end, bez NMS, výpočetně náročný; pro 8 GB jen malá varianta/rozlišení |
| Deformable DETR | 2021 (ICLR) | `facebookresearch/deformable-detr` / `fundamentalvision/Deformable-DETR` | R50/ R50-DC5 (COCO) | Apache-2.0 | high–mid; 8–24 GB | deformable attention, lepší malé objekty; pomalejší trénink |
| DINO | 2023 (ICLR) | `IDEA-Research/DINO` | DINO-DETR (COCO) | Apache-2.0 | high; 16–24 GB | denoising anchors, silná výkonost; náročný trénink |
| RT-DETR | 2024 (CVPR) | `lyuwenyu/RT-DETR` | RT-DETR-R18/R50/R101 (COCO/Objects365) | Apache-2.0 (kód i váhy) | low–mid; R18 2–6 GB, R50 8–16 GB | real-time DETR, NMS-free, dobrý poměr výkon/rychlost; R18 hlavní kandidát |
| RT-DETRv2 | 2024 | `lyuwenyu/RT-DETR` | RT-DETRv2 (COCO) | Apache-2.0 | low–mid | vylepšený RT-DETR; stejná license |
| RT-DETRv4 | 2025 | `RT-DETRs/RT-DETRv4` | S–X (COCO) | Apache-2.0 | mid–high; viz README | využívá vision foundation model (DINOv3); license vah/modelu ověřit |

DETR/Deformable/DINO jsou přínosné jako protiklad „transformer end-to-end“, ale na 8 GB GPU jsou náročné. RT-DETR-R18 je praktický transformer kandidát; větší varianty pouze pilotně/ s menším batch a nižším rozlišením.

### 2.3 CNN dvoustupňové

| Model | Rok | Oficiální repo | Předtrénované váhy | Licence kódu/vah | Požadavky GPU/VRAM | Poznámky |
|---|---:|---|---|---|---|---|
| Faster R-CNN (ResNet-50-FPN) | 2015 / torchvision 2021 | `pytorch/vision` | `fasterrcnn_resnet50_fpn_v2` (COCO) | BSD-3-Clause (torchvision); váhy podle model zoo/licence checkpointu | mid–high; 4–12 GB, 640 px, batch 1–4 | dvoustupňový region proposal + classification; silná přesnost, vyšší latence; vhodný jako jeden dvoustupňový kandidát |
| Faster R-CNN (MobileNet-V3-FPN) | 2021 | `pytorch/vision` | `fasterrcnn_mobilenet_v3_large_fpn` (COCO) | jako výše | low–mid; 2–6 GB | lehčí varianta pro edge/nízké VRAM; nižší mAP |

Faster R-CNN vyžaduje konverzi YOLO labels na COCO/pytorch format a vlastní trénovací loop nebo adapters; není to „zadní platba“ jako Ultralytics. Pro pilot použít `torchvision` detekci s `num_classes=2` (background + person) a stejným datasetem.

### 2.4 CNN jednoduché (one-stage)

| Model | Rok | Oficiální repo | Předtrénované váhy | Licence kódu/vah | Požadavky GPU/VRAM | Poznámky |
|---|---:|---|---|---|---|---|
| RetinaNet (ResNet-50-FPN) | 2017 / torchvision 2019 | `pytorch/vision` | `retinanet_resnet50_fpn_v2` (COCO) | BSD-3-Clause; váhy podle checkpointu | mid; 4–10 GB, 640 px | focal loss, FPN, anchor-based; solidná one-stage alternativa |
| FCOS (ResNet-50-FPN) | 2019 (ICCV) | `pytorch/vision` | `fcos_resnet50_fpn` (COCO) | BSD-3-Clause; váhy podle checkpointu | mid; 4–10 GB | anchor-free, centre-sampling; dobrý pro malé objekty |
| SSD300/SSDlite (VGG16/MobileNet) | 2016 (ECCV) | `pytorch/vision` | `ssd300_vgg16`, `ssdlite320_mobilenet_v3_large` (COCO) | BSD-3-Clause; váhy podle checkpointu | low–mid; 1–4 GB | rychlý/lehčí, nižší přesnost; vhodný pro baseline/edge |
| EfficientDet-D0–D4 | 2020 (ICCV) | Google `google/automl`; PyTorch `rwightman/efficientdet-pytorch` | D0–D4 (COCO) | Apache-2.0 (kód i váhy u oficiálního/PyTorch portu) | low–mid; 1–8 GB podle scale | bi-directional FPN, scalable; PyTorch port nutné ověřit |

Jednoduché CNN detektory jsou užitečné pro srovnání s YOLO/DETR a pro nízké VRAM. SSD/SSDlite jsou nejlevnější, ale nižší přesnost; RetinaNet/FCOS/EfficientDet jsou kompromis.

### 2.5 Termálně specializované a malé detektory

- **Grayscale/LWIR input:** modely zpracovávají 3 kanály; grayscale lze replikovat do 3 kanálů nebo upravit první vrstvu. Termální intenzita není RGB; barevně paletované TPD snímky jsou paletové, ne fotografické RGB.
- **Normalizace:** konzistentní normalizace intenzity (dataset statistiky nebo per-image) musí být stejná v tréninku/validaci/inference; dokumentovat.
- **Malé/vzdálené osoby:** vyšší rozlišení, P2/stride 4, FPN, anchor-free/centrem, data augmentation (scale/translate/flip) bez ohrození termálního kontrastu.
- **Specializované implementace:** NanoDet-Plus, PP-YOLOE, Tiny-DETR, některé thermal person detection repozitáře. Mají různé licence a váhy; použít pouze po ověření. Nejsou základním srovnáním, ale náhradou, pokud ultralight YOLO/DETR nesedne.
- **Doménová adaptace:** trénink na termálních datech, případně prudší augmentace kontrastu/šumu; nepoužívat RGB LLVIP.

## 3. Srovnávací tabulka kandidátů

| Kandidát | Rodina | Licence | Očekávaná přesnost (COCO, orient.) | VRAM 640 (8 GB GPU) | Pilot? | Důvod |
|---|---|---|---:|---|---|---|
| YOLO26n/s | YOLO | AGPL/Enterprise | vysoká | 2–6 GB | ano | nejnovější, edge-first, snadný trénink/export |
| YOLO11n/s | YOLO | AGPL/Enterprise | vysoká | 2–6 GB | ano | stabilní, široká podpora |
| YOLOv8n/s | YOLO | AGPL/Enterprise | vysoká | 2–6 GB | ano | referenční baseline |
| RT-DETR-R18 | DETR | Apache-2.0 | vysoká | 2–6 GB | ano | transformer end-to-end, real-time, permissivní licence |
| RT-DETR-L | DETR | Apache-2.0 | velmi vysoká | 8–16 GB | jen pokud zvládne | vyšší přesnost, možné přes 8 GB |
| Faster R-CNN R50-FPN | two-stage CNN | BSD/weight check | vysoká | 4–12 GB | ano | dvoustupňový protiklad |
| RetinaNet R50-FPN | one-stage CNN | BSD/weight check | vysoká | 4–10 GB | ano | jednoduchý one-stage baseline |
| FCOS R50-FPN | one-stage CNN | BSD/weight check | vysoká | 4–10 GB | náhrada | anchor-free alternativa |
| SSDlite MobileNet | one-stage CNN | BSD/weight check | nižší | 1–4 GB | ano | lehký baseline/edge |
| EfficientDet-D0–D4 | one-stage CNN | Apache-2.0 | vysoká | 1–8 GB | náhrada | škálovatelný, PyTorch port ověřit |
| DETR/Deformable/DINO | transformer | Apache-2.0 | velmi vysoká | 8–24 GB | ne (případně malá varianta) | příliš náročné na 8 GB pro srovnání; dokumentovat |

Čísla VRAM jsou odhady pro 640×640, batch 2–8 s AMP; skutečná spotřeba závisí na rozlišení, batch, resolve a PyTorch/Ultralytics verzi. Měřit ji přímo v každém běhu.

## 4. Doporučené pilotní sada

1. **YOLO26n** a **YOLO11n** (nebo YOLOv8n jako stabilní reference) – rychlé pilotní běhy, stejný split/augmentace.
2. **RT-DETR-R18** – transformer protiklad, Apache-2.0, real-time.
3. **Faster R-CNN ResNet-50-FPN** – dvoustupňový CNN protiklad (torchvision).
4. **RetinaNet nebo FCOS ResNet-50-FPN** – jednoduchý one-stage CNN protiklad.
5. **SSDlite MobileNet** – lehký/edge baseline.

Každý pilot: krátký trénink (např. 3–10 epok), ověření načtení vah, konverze anotací, VRAM/latence; podle výsledků rozhodnout o rozpočtu. Testová data se použijí až po výběru finalistů.

## 5. Legislativa/licence a rizika

- **Ultralytics YOLO (5/8/11/26, YOLO12):** AGPL-3.0 pro kód i modely; uzavřený/produkční použití vyžaduje Enterprise licenci. Pro výzkumný, open-source výstup je AGPL použitelné, ale dokumentovat.
- **RT-DETR (lyuwenyu), DETR, Deformable DETR, DINO:** Apache-2.0; pozor na Ultralytics implementaci RT-DETR (AGPL/Enterprise) a na RT-DETRv4/DINOv3 deriváty (ověřit licenci vah).
- **Torchvision detektory:** kód BSD-3-Clause; předtrénované váhy distribuje PyTorch/model zoo – před redeployací ověřit licenci konkrétního checkpointu.
- **EfficientDet:** Apache-2.0 (oficiální Google/automl a PyTorch port); ověřit konkrétní váhy.
- **TPD/FLIR/LLVIP:** TPD CC-BY-4.0; FLIR/legacy indexy neověřené; LLVIP pouze referenčně, nikdy trénink/validace/test termálního modelu.

## 6. Závěr

Pro reálné experimenty doporučuji kombinaci: YOLO26n/YOLO11n (rychlý a silný baseline), RT-DETR-R18 (transformer), Faster R-CNN R50 (two-stage), RetinaNet/FCOS (one-stage) a SSDlite (lehký). Modely DETR/Deformable/DINO dokumentovat jako náročné na VRAM; použít jen malé varianty nebo náhradu. Všechny běhy provádět na termálním `person_combined`, s pevným seedem, stejným splitem a měřením VRAM/latence.

## 7. Termálně specializované přístupy a ověřené zdroje (2026-12-17)

Obecné architektury výše jsou pořád hlavní srovnávací sadou. Níže jsou reprezentativní prací zaměřené přímo na termální/pasivní IR person detection a tracking; slouží jako kontext a návrhový podklad, ne jako „hotový“ trénovaný model pro náš test.

| Přístup / publikace (rok) | Co zaměření dělá | Repozitář / váhy | Licence | GPU/VRAM | Hodnocení pro single-class thermal |
|---|---|---|---|---|---|
| Shariff et al., „Object Detection in Thermal Spectrum for ADAS“ (IEEE Access, 2020; arXiv:2109.09854) | YOLOv5 na FLIR ADAS, více tříd, ADC 8-bit; důkaz doménové adaptace YOLOv5 na termálních datech | oficiální repo/weights neuváděny; pouze popis pipeline | článek open; žádné repo/weights | low–mid; 640 px, 8 GB pohodlně | dobrý precedens YOLOv5 + FLIR; pro nás pouze referenční, ne zdroj vah |
| Krišto & Ivašić-Kos, „Thermal Imaging Dataset for Person Detection“ (MIPRO, 2019) | originální datová sada 7 412 termálních snímků osob; detekce RGB-CNN | dataset/článek; veřejné detekční váhy neuváděny | dataset/článek; weights není | low–mid; malé mřížky | dobrý person-only benchmark a důkaz, že termální data mají vlastní distribuci; ne naše data |
| TP-MOT, CVPRW 2025 review/challenge | termální pedestrian tracking, odhalení/detekce + tracking; srovnání YOLO/DeepSORT a dalších | benchmark/paper; ne jedna modelová váha | CVPRW paper; repo benchmark | low–mid; tracking | užitečný kontext trackingu; pro detekci není trénovaný model, nemělo by se míchat s naším mAP |
| „Human detection in UAV imagery using deep learning: a review“ (Neural Comput. Appl., 2025) | přehled detekce osob v UAV, malé objekty a evaluace | review; žádné weights | review | n/a | dobrý kontext pro UAV/small-object; ne model |
| „A systematic literature review on object detection using near infrared and thermal images“ (Neurocomputing, 2023) | systematický přehled NIR/thermal detekce, fúze a metriky | review; žádné weights | review | n/a | široký kontext, ne model |
| „Searching a Lightweight Network Architecture for Thermal Infrared Pedestrian Tracking“ (arXiv:2402.16570, 2024) | NAS/mikro-architektura pro thermal pedestrian tracking; nízký nárok | paper; žádné oficiální weights | paper/code repo | mid; závisí na prohledávání | použitelný návrhový signal pro lehké architektury; tracking, ne detekce; ne naše vaha |
| FCOS based human detection using thermal imaging for UAV surveillance (2020) | FCOS na termálním UAV datasetu; anchor-free, malé objekty | paper; oficiální FCOS repo/vah neuváděno | článek; weights není | low–mid; 640 px | konkrétní FCOS + thermal precedens; pro nás náhrada, ne zdroj vah |
| „Using Deep Learning with Thermal Imaging for Human Detection in Heavy Smoke Scenarios“ (2022, PMC9320030) | termální detekce osob v tlustém kouři, kombinace FLIR/AAU/Fluke | článek; veřejné váhy neuváděny | článek | low–mid; 640 px | robustnost/těžké podmínky; ne model |

Další technický kontext: pro lehké modely jsou vhodné NanoDet-Plus, PP-YOLOE, Tiny-DETR a podobné, ale každá má vlastní licence a váhy; v tomto review jsou jen náhrady, ne základní srovnání. Pro termální data je klíčová grayscale/LWIR vstupní normalizace, vysoké rozlišení pro malé osoby a absolutní trénink na našich datech.

### 7.1 Veřejné termálně trénované váhy (třetí strany, ne v našem repo)

Existují public GitHub/Hugging Face modeláře na thermal person detection; jsou to třetí strany a můžou mít různé licences, inicializaci i data. Příklady k výzkumnému posouzení (ne automatické použití):

- `pitangent-ds/YOLOv8-human-detection-thermal` — YOLOv8 fine-tuned na thermal; HF licence AGPL-3.0; vyžaduje ověřit přesné data/verzi.
- `KissTheHabit/yolov8n-hituav-thermal-finetune` — YOLOv8n fine-tuned na HIT-UAV infrared thermal (CC0 1.0); HF AGPL-3.0.
- `banghyunmin/thermal-people-yolov11n` — YOLO11n na Roboflow People Detection Thermal; HF CC BY 4.0; jedna třída person.
- `morexulo/uav-thermal-person-detector` — YOLOv8s/m na UAV thermal; repo MIT, ale základ YOLOv8 AGPL a část dat RGB; použít po opravě data/licence.
- `NexusDwin/sailswarm-yolo-thermal` — „other“ licence; zahrnuje **LLVIP RGB + MassMIND**, takže není vhodné pro naše pravidlo „žádné RGB/LLVIP“; použít jen jako negativní příklad.
- `stephansturges/HOT` — YOLOv8n thermal person, repo MIT, ale základ Ultralytics AGPL; ověřit data/licenci vah.

Pravidlo: **COCO předtrénované váhy jsou inicializace, ne termální model**. Veřejné thermal váhy jsou použitelné jen po ověření licencí, původu dat a skutečného tréninku na termálních datech; žádná z nich není náhradou za náš retraining a nesmí se v reportu označit jako „náš model“.

## 8. Legislativa/licence a rizika

- **Ultralytics YOLO (5/8/11/26, YOLO12):** AGPL-3.0 pro kód i modely; uzavřený/produkční použití vyžaduje Enterprise licenci. Pro výzkumný, open-source výstup je AGPL použitelné, ale dokumentovat.
- **RT-DETR (lyuwenyu), DETR, Deformable DETR, DINO:** Apache-2.0; pozor na Ultralytics implementaci RT-DETR (AGPL/Enterprise) a na RT-DETRv4/DINOv3 deriváty (ověřit licenci vah).
- **Torchvision detektory:** kód BSD-3-Clause; předtrénované váhy distribuje PyTorch/model zoo – před redeployací ověřit licenci konkrétního checkpointu.
- **EfficientDet:** Apache-2.0 (oficiální Google/automl a PyTorch port); ověřit konkrétní váhy.
- **TPD/FLIR/LLVIP:** TPD CC-BY-4.0; FLIR/legacy indexy neověřené; LLVIP pouze referenčně, nikdy trénink/validace/test termálního modelu.
- **Třetí thermal modeláře:** jsou-li k dispozici, ověřit licenci kódu i vah, zda weights nejsou odvozeny z LLVIP/RGB dat a zda je trénink na našich termálních datech skutečně dokumentován.

## 9. Závěr

Pro reálné experimenty doporučuji kombinaci: YOLO26n/YOLO11n (rychlý a silný baseline), RT-DETR-R18 (transformer), Faster R-CNN R50 (two-stage), RetinaNet/FCOS (one-stage) a SSDlite (lehký). Modely DETR/Deformable/DINO dokumentovat jako náročné na VRAM; použít jen malé varianty nebo náhradu. Všechny běhy provádět na termálním `person_combined`, s pevným seedem, stejným splitem a měřením VRAM/latence. Termálně specializované práce jsou kontextem/referenčními precedenty; bez ověřených vah a licence je nepoužívat jako hotové řešení.

## Zdroje a ověření (2026-12-16/17)

- Ultralytics YOLO26 docs: https://docs.ultralytics.com/models/yolo26 (AGPL-3.0/Enterprise, January 2026)
- Ultralytics YOLO models/license: https://docs.ultralytics.com/models
- RT-DETR official: https://github.com/lyuwenyu/RT-DETR (Apache-2.0)
- DETR: https://github.com/facebookresearch/detr (Apache-2.0)
- Deformable DETR: https://github.com/fundamentalvision/Deformable-DETR (Apache-2.0)
- DINO: https://github.com/IDEA-Research/DINO (Apache-2.0)
- Torchvision detection models: https://docs.pytorch.org/vision/latest/models.html#object-detection
- EfficientDet: https://github.com/google/automl, https://github.com/xuannianz/EfficientDet (Apache-2.0)
- Shariff et al., Object Detection in Thermal Spectrum for ADAS (2020): https://arxiv.org/abs/2109.09854
- Krišto & Ivašić-Kos, Thermal Imaging Dataset for Person Detection (2019): DOI 10.23919/MIPRO.2019.8757208
- TP-MOT, Thermal Pedestrian Multiple Object Tracking Challenge (CVPRW 2025): https://openaccess.thecvf.com/content/CVPR2025W/PBVS/papers/Ahmar_Thermal_Pedestrian_Multiple_Object_Tracking_Challenge_TP-MOT_CVPRW_2025_paper.pdf
- Human detection in UAV imagery using deep learning: a review (2025): https://dl.acm.org/doi/10.1007/s00521-025-11446-5
- A systematic literature review on object detection using near infrared and thermal images (Neurocomputing, 2023): https://dl.acm.org/doi/10.1016/j.neucom.2023.126804
- Searching a Lightweight Network Architecture for Thermal Infrared Pedestrian Tracking (arXiv:2402.16570, 2024): https://arxiv.org/abs/2402.16570
- FCOS based human detection using thermal imaging for UAV surveillance (2020): search/cite from review; no stable public repo/weights.
- Using Deep Learning with Thermal Imaging for Human Detection in Heavy Smoke Scenarios (2022): https://pmc.ncbi.nlm.nih.gov/articles/PMC9320030/