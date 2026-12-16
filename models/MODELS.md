# Modely — přehled, původ a ověření

Ověřeno na 2026-12-16: načtení formátu, velikost, SHA-256 (začátek hashu),
propojení s checkpointem a zjištění, že žádný model není trénován na
termálních datech.

## Soubory v `models/`

| Soubor | Formát | Velikost | Architektura | Původ | Trénování | Stav |
|---|---|---|---|---|---|---|
| `yolov8n.pt` | PyTorch | 6.25 MB | YOLOv8n (COCO) | Ultralytics assets | epoch -1, `data=coco.yaml` | načitelné |
| `yolov8s.pt` | PyTorch | 21.54 MB | YOLOv8s (COCO) | Ultralytics assets | epoch -1, `data=coco.yaml` | načitelné |
| `yolov8m.pt` | PyTorch | 49.72 MB | YOLOv8m (COCO) | Ultralytics assets | epoch -1, `data=coco.yaml` | načitelné |
| `yolov8x.pt` | PyTorch | 130.55 MB | YOLOv8x (COCO) | Ultralytics assets | epoch -1, `data=coco.yaml` | načitelné |
| `yolo26x.pt` | PyTorch | 113.17 MB | YOLO26x (COCO) | Ultralytics assets | epoch -1, COCO | načitelné |
| `rtdetr-x.pt` | PyTorch | 129.47 MB | RT-DETR x (COCO) | Ultralytics assets | epoch -1, COCO | načitelné |
| `yolov8s.onnx` | ONNX | 21.43 MB | YOLOv8s, 640×640, opset 14 | export z `yolov8s.pt` | nástupce COCO modelu | načitelné |

SHA-256 (prvních 16 znaků):

```
yolov8n.pt   f59b3d833e2ff32e
yolov8s.pt   1f47a78bf100391c
yolov8s.onnx d1ba0c333d5e80dd
yolov8m.pt   5d4a90cdc7a21786
yolov8x.pt   3df4ada6b4dad6d6
yolo26x.pt   9fdd44a31c504547
rtdetr-x.pt  81071ffee0986edf
```

## Důležité zjištění

1. **Žádný model není trénovaný na termálním datasetu.** Všechny `.pt`
   mají `epoch = -1` a `train_args.data = coco.yaml` (kromě `rtdetr-x.pt`,
   kde je `data=None`, ale pořád jde o COCO předtrénovaný weights).
2. Původní commit messages zmiňují „retrain na FLIR ADAS“, ale v repozitáři
   nebyl nalezen žádný tréninkový výstup (`best.pt` s epoch >= 0). Případný
   tréninkový artefakt nebo přepsaná váha nebyla dorazena; není tedy
   možné prokázat vlastní trénink. Tyto váhy se **neuvádějí** jako vlastní
   natrénované modely.
3. `yolov8s.pt` a `yolov8s.onnx` jsou dvě forme toho samého COCO modelu. ONNX
   má vstup 1×3×640×640, opset 14, jeden výstup; velikost odpovídá FP32
   exportu (ne FP16 — původní `optimized_models/best_fp16_dynamic.onnx`
   měl stejný SHA-256 jako tento soubor, takže nešlo o samostatný FP16 model).
4. `optimized_models/best_fp16_dynamic.onnx` měl stejný SHA-256 jako
   `models/yolov8s.onnx`, takže byl odstráněn jako duplicita.
5. `models/archive/yolo26x-best-run-1` a `-2` mají oba 113.03 MB a stejnou
   velikost `data.pkl`; původ a obsah nejsou prokázány (torch checkpoint
   s vlastním persistent id, nelze načíst standardním `torch.load`). Byly
   zachovány v archive, ale nejsou použité a neslouží jako důkaz tréninku.

## Co chybí

- Tréninkový termální model (`best.pt` s epoch >= 0 na FLIR/TPD).
- Validační/testem velké modelové porovnání (fáze 2).
- Metadata tréninku (hyperparametry, dataset hash, hardware) — chybí.

## Pohled do budoucna

PHASE 2: trénink na `data/datasets/processed/combined` (termální, 13,252
obrázků), uložení do `models/` s jménem např. `yolov8s-thermal-YYYYMMDD.pt`,
a doplnění řádku do této tabulky včetně trénovací konfigurace a metrik.
Do té doby by měly být používány pouze COCO váhy jako baseline, s vědomím,
že jejich třídy jsou COCO (80), ne unifikované 5 tříd.
