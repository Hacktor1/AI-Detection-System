# Historické výsledky — co tam je a proč to není aktuální

`results/historical/` obsahuje staré výstupy z původního plánu (Jetson/dron/
dual-camera). Byly přeneseny sem, aby se neztratily, ale jsou výslovně
označeny jako **nekaktuální**. Nejsou měřením přesnosti a neodpovídají
aktuálnímu repozitáři (jiné kódy, jiné modely, jiné prostředí).

## Co obsahuje

| Soubor | Co měřilo | Proč není aktuální |
|---|---|---|
| `benchmarks/benchmark_baseline.json` | rychlost PyTorch vs ONNX Runtime na `test_thermal.mp4` (30 R, 640×640, `sim_jetson=false`) | starý pipeline/kód; měření jen rychlosti, bez přesnosti; video není nezávislý test |
| `benchmarks/benchmark_phase2.json`, `benchmark_phase3.json` | stejné, ale `sim_jetson=true` | simulace Jetson, ne reálný hardware |
| `pipeline_engineer/benchmark_*.json` | latence/FPS pipeline (capture/inference/render) | starý dual-camera/kódu; simulace/hardware |
| `edge_specialist/benchmark_results.json`, `profile_results.json` | profiling backendů, `sim_jetson` | starý Edge/TensorRT workflow |
| `benchmarks/benchmark_100_models.json`, `single_photo_100_models.json`, `yolo_benchmark_*.json` | srovnání mnoha modelů | pravděpodobně rychlost/syntetika; není to accuracy na termálním testu |
| `benchmarks/sim_summary_*.json`, `sim_detections_*.json` | simulace detekcí | simulace, ne reálné měření |
| `benchmarks/final_benchmark_table.{json,txt}` | agregovaná tabulka | stará suma, neověřená v aktuálním kódu |

Hlavní limity těchto záznamů:

1. **Rychlost ≠ přesnost.** Žádný z nich neuvádí mAP/precision/recall na
   holdout termálním datasetu s modelem trénovaným na tomto datasu.
2. **`sim_jetson=true`** znamená simulované prostředí (počet CPU vláken/
   syntetická latence), ne reálný Jetson.
3. Některé měření používaly syntetická/náhodná snímky nebo video z
   předchozího experimentu; nejsou nezávislým testem.
4. Modely v nich zmíněné nemusí odpovídat souborům v `models/` (např.
   chybí trénovaný termální `best.pt`).

## Jak vznikají aktuální čísla

Rychlost (s explicitním uvedením, že jde o rychlost):

```bash
aidet benchmark --model models/yolov8s.pt --model models/yolov8s.onnx \
              --source data/samples/test_thermal.mp4 --frames 30 --input real
```

Výsledek se uloží do `results/benchmark_<čas>.json` s `input_kind: real`
a poznámkou, že jde o rychlost. Syntetické měření použije
`--input synthetic` a bude takto označené.

Přesnost (PHASE 2) bude mít samostatný skript/testem na holdout datasetu
s metrikami mAP@0.5, precision/recall a uvedením modelu, datasetu a
rozdělení (train/val/test) — dosud žádné takové číslo v repozitáři neexistuje.

## Co zůstalo ve repo

Pouze JSON/TXT soubory v `results/historical/`. Odstraněny byly staré
PDF prezentace, demo videa, screenshoty Flask/MJPEG aplikace a data pro
dual-camera simulační běhy — nejsou součástí termálního detekčního systému
a mohly zavádět starý plán.
