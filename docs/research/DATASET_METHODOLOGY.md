# Metodika dat a experimentu (person_combined)

**Fáze:** 2  
**Datum:** 2026-12-16  
**Hlavní dataset:** `data/datasets/derived/person_combined/dataset.yaml`  
**Konfigurace:** `configs/model.yaml` (`data: data/datasets/derived/person_combined/dataset.yaml`)

## 1. Sklad dat

| Veličina | Hodnota |
|---|---:|
| Obrázky v `person_combined` | 13,244 |
| Person boxů | 31,759 |
| Všech boxů před filtrováním | 59,525 |
| Odhozených ne-osobních boxů | 27,766 |
| Prázdných labelů (jen person nebo prázdné) | 1,484 |
| Třídy | 1 (`person`, id 0) |
| Zdroje | FLIR ADAS (5,142) + Thermal Person Detector (8,110) |
| TPD přesné duplicity odstraněny z tréninku | 8 (zdrojové soubory nedotčené) |

Prázdné labelů jsou validní negativy (FLIR rámce bez osoby), ne chyba; validátor
je hlásí, ale na seznam přidávání třídy je neovlivňují.

### 1a. Audit Phase 2.1 — 29 582 vs. 31 759 person boxů

Předchozí report `cbd80c6` uváděl 13 244 obrázků, 29 582 person boxů, 54 863
všech boxů a 2 331 prázdných labelů. Aktuální report po `a55f3e9` uvádí
13 244 obrázků, 31 759 person boxů, 59 525 všech boxů a 1 484 prázdných
labelů. **Počet obrázků se nezměnil** (13 244; train/val/test 9 494/1 596/2 154
zůstává), změnil se počet nalezených anotací.

Příčina není re-split ani přidání obrázků, ale label lookup v původním
`build_person`: starý kód hledal pouze `labels/<kanonický split>/<image>.txt`.
Pro FLIR snímky přiřazené do kanonického val/test, které mají label ve
zdrojovém train (a obdobně u TPD), kód label našel ne a počítal celý obrázek
jako prázdný. Nový `find_label` hledá label ve všech zdrojových splitech.
Tím se z 847 obrázků, které starý kód označil jako prázdné, staly obrázky s
anotacemi. Odtud přesně:

| Veličina | Staré (`cbd80c6`) | Nové (`a55f3e9`) | Diference |
|---|---:|---:|---:|
| Obrázky | 13 244 | 13 244 | 0 |
| Person boxů | 29 582 | 31 759 | **+2 177** |
| Všech boxů | 54 863 | 59 525 | +4 662 |
| Ne-osobních boxů | 25 281 | 27 766 | +2 485 |
| Prázdných labelů | 2 331 | 1 484 | −847 |

847 obrázků, které starý kód počítal jako prázdné, nový najde s anotacemi;
proto 2 331 − 847 = 1 484 skutečných prázdných labelů. Rozdíl všech boxů
4 662 = 2 177 person + 2 485 ne-osobních. Obsah těchto 847 obrázků se
tedy neměnil, jen se dopočítaly jejich label files, které starý lookup
přeskočil. Content clustering z `a55f3e9` mění přiřazení/skladbu clusterů
mezi splity, ne celkový počet anotací.

Audit `combined` (5 tříd, stejný sadu obrázků jako `person_combined`, jiný
pořádek seznamů): 13 244 obrázků, 59 525 boxů, 0 prázdných labelů, 0
chybějících/orphan labelů, 0 chybných řádků. Pozorované třídy jsou 0–3
(person/car/bicycle/dog); třída 4 (`other_vehicle`) v tomto snapshotu není
přítomna. YAML uvádí `nc: 5`; chybějící třída není chyba, jen se v datech
nevyskytuje. `combined` je full 5-class kontejner, `person_combined` je
jednoklasová deriváta filtrovaná na třídu 0.

### 1b. Clusterace, top clustery a leakage

Klíčové vlastnosti aktuálního `person_combined`:

- 6 902 clusterů, max. velikost 306 obrázků;
- 6 186 clusterů jen z TPD, 665 jen z FLIR, 51 smíšených FLIR+TPD;
- žádný cluster není rozdělen mezi splity (0 cross-split clusterů);
- 0 přesných duplicit v derivátu (SHA-256); 8 TPD duplicit bylo odebráno
  zdrojově a nejsou v žádném splitu;
- 0 chybějících/orphan labelů; 31 759 boxů všech v `person_combined` je
  třída 0, normalizované, s kladným w/h; 1 duplicitní přesný box v
  `test/flir_adas__FLIR_09055_PreviewData.txt` (pozorování, ne zásah do
  dat; rozhodnout, zda je to opravdová překrývající se anotace nebo duplikační artefakt);
- 1 484 prázdných labelů: 1 074 train / 166 val / 244 test, vše FLIR; TPD
  neobsahuje prázdné labeli; validátor je bere jako negativy.

Největší clustery (velikost / person boxů / prázdné / split / zdroje):

| Cluster | Obrázků | Boxů | Prázdné | Split | Zdroje |
|---|---:|---:|---:|---|---|
| 1 | 306 | 1 462 | 15 | test | 229 FLIR + 77 TPD |
| 2 | 238 | 1 195 | 12 | train | 211 FLIR + 27 TPD |
| 3 | 232 | 495 | 38 | train | 170 FLIR + 62 TPD |
| 4 | 214 | 545 | 0 | train | 86 FLIR + 128 TPD |
| 5 | 204 | 678 | 15 | train | 154 FLIR + 50 TPD |
| 6 | 198 | 570 | 16 | test | 154 FLIR + 44 TPD |
| 7 | 190 | 228 | 27 | train | 144 FLIR + 46 TPD |
| 8 | 156 | 614 | 12 | train | 132 FLIR + 24 TPD |
| 9 | 151 | 481 | 0 | train | 35 FLIR + 116 TPD |
| 10 | 151 | 316 | 27 | train | 131 FLIR + 20 TPD |

Největší cluster je testový řetěz/podmnožina s 229 FLIR a 77 TPD snímků
(1 462 boxů, 15 prázdných); dva další velké train clustery jsou podobně
smíšené. Nejsou to tedy „jiné datové domény“, ale velké sekvence/near-duplicitní
shluky, které clustering správně drží ve jednom splitu.

Leakage kontrola:

- sousední FLIR id: 0 párů napříč splity;
- TPD skupin podle `video-...-frame-...`/scene: 130 klíčů, 0 napříč splity;
- cross-split pHash <= 4: 0 dvojic;
- nejblížící se cross-split pHash má vzdálenost 6 (23 dvojic), pak 8;
  prah 4 tedy není porušen, ale hranice není „ideální“;
- 0 přesných SHA duplicit napříč splity.

To je dobrý výsledek, ale **nedokazuje** absolutní absence sekvenčního/
semantic leakage: pHash 8×8 DCT a id skupiny nezachytí všechny podobné scény,
a FLIR id jsou frame indexy, ne originální sequence id. Před finálním testem
doporučuji ruční revizi reprezentativních případů a/u úzkou kontrolu s nižším
prahem; test zůstává nedotčený.

Ověření:

```bash
.venv/bin/aidet validate-data --dataset data/datasets/derived/person_combined/dataset.yaml
.venv/bin/aidet validate-data --dataset combined
.venv/bin/python -m pytest -q
```

Obě validace PASS (13 244 obrázků; person 1 třída, combined 5 tříd).


Rozdělení (kanonické, obsahově clustrované):

| Split | Obrázky | Person boxů |
|---|---:|---:|
| train | 9,494 | 22,576 |
| val | 1,596 | 3,710 |
| test | 2,154 | 5,473 |
| **celkem** | **13,244** | **31,759** |

Samostatné seznamy `flir_adas` (3,716/1,013/413) a `thermal_person_detector`
(5,778/583/1,741) jsou splits podle zdroje pro provenance. Hlavní
`combined`/`person_combined` nejsou jen koncatentací těchto seznamů; používají
obsahové clustery (viz níže).

## 2. Audit leakage a splitu

Nalezeno a opraveno:

- sousední FLIR rámečky (`FLIR_<n>`) mohly být v různých splitech;
- TPD video/scene snímky a FLIR snímky téhož obsahu mohly být v různých
  splitech, protože se zdroje dělily odděleně;
- 8 přesných TPD duplicit v tréninku byly odstraněny (SHA-256).

Oprava: `scripts/prepare/make_person_combined_split.py` vytvoří clustery pomocí
union-find:

1. sousední FLIR id (temporální skupina),
2. TPD `video-...-frame-...` a scene-prefixed čísla (video/scene skupina),
3. cross-source i within-source páry s pHash (8×8 DCT) Hamming <= 4.

Celé clustery se přiřazují do train/val/test subset-summ přesně na
9,494/1,596/2,154 (seed 42). Klíčové vlastnosti:

- 6,902 clustery, max. 306 obrázků v clustere;
- **0** dvojic na prahu pHash <= 4 napříč splity;
- žádný cluster neleží ve dvou splitech;
- přesná zachování počtů bez zásahu do zdrojových dat;
- deterministické (seed 42), přepisovatelné.

Ověření:

```bash
.venv/bin/python scripts/prepare/make_person_combined_split.py
.venv/bin/python -m pytest tests/test_splits.py -q
.venv/bin/aidet validate-data --dataset combined
```

Výsledek: 9 testů `test_splits.py` pass; `combined` validace PASS
(13,244 obrázků, 5 tříd, 9,494/1,596/2,154).

**Omezení:** pHash <= 4 nechává mimo semantically stejné, ale výrazně jinak
vzhledující snímky; FLIR id jsou frame indexy, ne původní sequence id (mezery
mohou oddělit rámce jednoho záznamu). Před závěrečným testem doporučuji
ruční revizi reprezentativních případů a/u úzkou kontrolu s nižším prahem
pHash. Toto není důvod k trénování na testu, ale k dokumentaci rizika.

## 3. Zdroje a rozdíly

- **FLIR ADAS:** 640×512, grayscale (1 kanál), 5 tříd; po filtrování jen person.
  Původní train/val, test vykopírovaný z tréninku; id `FLIR_<n>` jsou frame indexy.
- **Thermal Person Detector:** 640×640, barevně paletované (3 kanály), 1 třída
  person; originální test zachován, val vytčený z tréninku videem. Paletové
  snímky nejsou RGB fotografie; při tréninku je konzistentně zpracovat jako
  termální data.
- **combined:** 5 tříd, metadata-only kontejner (obrázky v zdrojových
  datasetech).
- **person_combined:** jednoklasá deriváta, jen třída 0, odhlučněné ne-osobní
  boxy; symlinky na zdrojové obrázky a filtrovaných labelů.

Licence: TPD CC-BY-4.0; FLIR/legacy indexy neověřené; LLVIP je RGB
viditelné dataset a **není** použit pro trénink/validaci/test termálního modelu.
Předpublikační použití ověřit FLIR podmínky.

## 4. Předzpracování (komparativně)

Zkoumané varianty (každá jako samostatná konfigurace, stejný split):

1. **Původní grayscale:** FLIR 1 kanál; TPD paletové 3 kanály převést na
   grayscale/termální intenzitu podle zdroje; 3 kanály pro model.
2. **Konzistentní normalizace intenzity:** dataset-statistiky nebo per-image
   normalization; dokumentovat, zda je per-image deterministické.
3. **Kanály:** grayscale replikován na 3 kanály, nebo úprava první konvoluce
   na 1 kanál; pokud 3 kanály, zvolit konzistentní replikaci.
4. **Resize:** 640×640 (nebo letterbox) s dokumentovaným škálováním; malé
   objekty sledovat při nižším rozlišení.

Pravidla: stejné transformace v tréninku/validaci/inference (augmentation
jen v tréninku); seed a verze augmentací v konfiguraci; žádná informace z
testu v tréninku/validaci. TPD paletové barvy nesmí být interpretovány jako
RGB foto.

## 5. Metodika experimentů

- **Train:** pouze trénink; žádná volba hyperparametrizací.
- **Val:** výběr modelů/hyperparametrů; každý kandidát hodnocen na stejném val.
- **Test:** jednorázově pro finále; žádné ladění na testu.
- **Reprodukovatelnost:** unikátní ID experimentu, config, seed, verze
  frameworků/hardwaru, přesný příkaz, log, checkpoint, metriky, VRAM/doba.
- **Srovnatelnost:** stejný split, rozlišení, augmentace (kromě záměrných
  ablaci), stejná měření latence/FPS/model size/VRAM.
- **Médiary:** Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, FP/FN,
  confusion/detection summary, latence, FPS, model size, VRAM/RAM; doplnit
  malé/vzdálené, zakryté, podobné pozadí, těžké termální podmienky a FP
  podobné lidem.
- **Vizualizace:** predikce a chyboví případy; malé reprezentativní snímky
  do Gitu pouze pokud licence dovoluje.

## 6. Reprodukce a výstupy

```bash
# sestavit/selit split (make_splits deleguje na content-cluster skript)
.venv/bin/python scripts/prepare/make_splits.py

# samostatně přepočítat obsahové clustery a přepisat seznamy
.venv/bin/python scripts/prepare/make_person_combined_split.py

# testy
.venv/bin/python -m pytest -q
```

Výsledky viz `experiments/results/`, konfigurace `experiments/configs/`,
skripty `scripts/experiments/`, vizualizace `experiments/visualizations/`.
Velké checkpointy/datasy nesmit se do Gitu; v Gitu konfigurace, skripty,
metriky, manifesty a malé licenčně povolené vizualizace. Manifesty uvedou,
kde jsou skutečné váhy a jak je získat.