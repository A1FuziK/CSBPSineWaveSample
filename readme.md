# CSBPSineWaveSample – BP Neurális Háló Szinuszhullám Előrejelzéshez

## 1. A feladat: Szinuszhullám megtanulása – és az LLM kapcsolat

Ez a projekt bemutatja, hogyan tanul meg egy neurális háló időbeli mintázatot előrejelezni:

```
f(sin[t], sin[t+1], sin[t+2], sin[t+3]) = sin[t+4]
```

Ez a **következő érték előrejelzése** egy sorozatból: ha ismerjük az előző 4 szinusz-értéket, megjósoljuk a következőt.

Ez matematikailag pontosan ugyanaz a feladat, amit a **nagy nyelvi modellek (LLM-ek)** végeznek – csak ott szavak (tokenek) helyett szinusz-értékekkel dolgozunk:

```
LLM:        [szó1, szó2, szó3, szó4] → [szó5?]
Ez a projekt: [sin[t], sin[t+1], sin[t+2], sin[t+3]] → [sin[t+4]?]
```

A háló **nem kapja meg a szinusz képletét** – a példák alapján kell felfedeznie a szabályszerűséget. Ugyanígy az LLM sem kapja meg a nyelvtant: a minták alapján tanulja meg a nyelv struktúráját.

---

## 2. Hálózati architektúra

```
Bemenet           Rejtett réteg         Kimenet
(4 neuron)        (8 neuron, tanh)      (1 neuron, lineáris)

[sin[t]  ]  ─w──►  [h1]
[sin[t+1]]  ─w──►  [h2]
[sin[t+2]]  ─w──►  [h3]  ─W──►  [sin[t+4]?]
[sin[t+3]]  ─w──►  [h4]
            ─w──►  [h5]
            ─w──►  [h6]
            ─w──►  [h7]
            ─w──►  [h8]

+ bias minden neuronhoz
```

**Rétegek:**
- **Bemeneti réteg**: 4 neuron – a kontextus ablak (4 egymást követő szinusz-érték)
- **Rejtett réteg**: 8 neuron – tanh aktivációval, a [-1, 1] tartomány kezeléséhez
- **Kimeneti réteg**: 1 neuron – lineáris aktiváció (nincs aktivációs függvény)

**Összeköttetések:**
- 4→8: 4×8 súly + 8 bias = **40 paraméter** (bemenet → rejtett)
- 8→1: 8×1 súly + 1 bias = **9 paraméter** (rejtett → kimenet)
- **Összesen: 49 paraméter** (súly + bias)

**Hiperparaméterek:**
- `learnRate = 0.01` – stabil, lassú konvergencia
- `momentum = 0.9` – gyorsabb haladás, lokális minimumok elkerülése
- `maxIterations = 50 000`, `convergenceThreshold = 0.0001`

---

## 3. Tanítási adatok és a csúszóablak

### Szinusz adatok generálása

```
N = 32 pont/ciklus, 3 teljes ciklus → 96 adatpont

sineData[i] = sin(2π · i / 32)     i = 0, 1, ..., 95
```

Az értékek a [-1, 1] tartományban mozognak, egy teljes ciklus 32 lépésből áll:

```
i =  0: sin(0°)   =  0.0000
i =  8: sin(90°)  =  1.0000
i = 16: sin(180°) =  0.0000
i = 24: sin(270°) = -1.0000
i = 32: sin(360°) =  0.0000  (következő ciklus kezdete)
```

### Csúszóablak (sliding window) párok

A **csúszóablak** technika pontosan az LLM tokenizálási logikáját tükrözi: egy fix méretű ablakot végigcsúsztatunk az adatsoron.

```
contextSize = 4

i = 0: input = [sin[0], sin[1], sin[2], sin[3]]  →  target = [sin[4]]
i = 1: input = [sin[1], sin[2], sin[3], sin[4]]  →  target = [sin[5]]
i = 2: input = [sin[2], sin[3], sin[4], sin[5]]  →  target = [sin[6]]
...
i = 91: input = [sin[91], sin[92], sin[93], sin[94]]  →  target = [sin[95]]

Összesen: 96 - 4 = 92 tanítási pár
```

| LLM fogalom | Szinusz-analógia |
|-------------|-----------------|
| Token | Egy szinusz-érték (pl. 0.7071) |
| Kontextus ablak | 4 egymást követő érték |
| Következő token előrejelzés | sin[t+4] megjóslása |
| Tanítóhalmaz | 92 csúszóablak-pár |

---

## 4. A tanh aktivációs függvény

### Képlet

```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```

### Tartomány: (-1, 1)

A szinusz-értékek a [-1, 1] intervallumban mozognak – a tanh pontosan ezt a tartományt fedi le. A rejtett neuronok tanh aktivációval tudják kódolni a pozitív és negatív értékeket egyaránt.

```
  1.0 │                          ╭──────────
      │                      ╭──╯
  0.5 │                   ╭──╯
      │                ╭──╯
  0.0 │────────────────╯────────────────────
      │            ╭──╯
 -0.5 │        ╭──╯
      │    ╭──╯
 -1.0 │────╯
      └─────────────────────────────────────
       -3   -2   -1    0    1    2    3
```

### Derivált és szerepe a tanulásban

```
d/dx [tanh(x)] = 1 - tanh²(x) = 1 - y²    (ahol y = tanh(x))
```

Ha már kiszámítottuk az outputot (`y = tanh(x)`), a derivált egyszerűen `1 - y²` – ezt használja a backpropagation.

### Miért lineáris a kimenet?

A kimeneti réteg aktivációs függvénye **lineáris** (nincs aktiváció):

```
output[2][0] = sum    (nincs szaturáció)
```

- A tanh soha nem éri el pontosan az ±1.0 értékeket (aszimptotikusan közelít hozzájuk)
- A lineáris kimenet korlátlan tartományon dolgozik → pontos szinusz-értékek kiadhatók
- Ha sigmoid lenne a kimenet, a negatív szinusz-értékek (-1 közelében) elérhetetlenek lennének

---

## 5. A tanítási folyamat lépései

### 5.1 FeedForward (előre irányított számítás)

**1. lépés – Bemenet fogadása (4 érték):**
```
output[0][0] = sin[t]
output[0][1] = sin[t+1]
output[0][2] = sin[t+2]
output[0][3] = sin[t+3]
```

**2. lépés – Rejtett réteg számítása (8 neuron, tanh):**
```
sum_j = Σ(output[0][k] · weight[1][j][k]) + bias[1][j]    k = 0..3
output[1][j] = tanh(sum_j)    j = 0..7
```

**3. lépés – Kimeneti réteg számítása (1 neuron, lineáris):**
```
sum = Σ(output[1][k] · weight[2][0][k]) + bias[2][0]    k = 0..7
output[2][0] = sum    (lineáris: nincs aktiváció)
```

### 5.2 Hiba számítás (MSE)

```
MSE = (target - output)² / 1

Példa: target = 0.7071, output = 0.7132
MSE = (0.7071 - 0.7132)² = 0.0000372
```

Az egy iteráción belüli átlag MSE:
```
átlagMSE = Σ MSE(i) / 92    (mind a 92 tanítási párra)
```

### 5.3 BackPropagation – delta számítás rétegenkét

**Kimeneti réteg delta:**
```
delta_output = TransferDerivative(output, isOutput=true) · (target - output)
             = 1.0 · (target - output)    (lineáris derivált = 1)
```

**Rejtett réteg delta (visszaterjesztés):**
```
sum_j = Σ(delta_output[k] · weight[output_layer][k][j])
delta_hidden[j] = TransferDerivative(output[1][j], isOutput=false) · sum_j
               = (1 - output[1][j]²) · sum_j    (tanh derivált)
```

### 5.4 Súlyfrissítés (learning rate + momentum)

**Momentum alkalmazása (először):**
```
weight[i][j][k] += momentum · weightChange[i][j][k]
```

**Súlyváltozás és frissítés:**
```
weightChange[i][j][k] = learnRate · delta[i][j] · output[i-1][k]
weight[i][j][k] += weightChange[i][j][k]
```

**Bias frissítése:**
```
weightChange[i][j][bias] = learnRate · delta[i][j]
weight[i][j][bias] += weightChange[i][j][bias]
```

---

## 6. Autoregresszív generálás és a drift jelenség

### Mi az autoregresszív generálás?

A tanítás után a háló önállóan "folytatja" a szinuszhullámot. A trükk: **a háló saját előrejelzéseit használja következő bemenetként**.

```
Kezdeti kontextus: [sin[0], sin[1], sin[2], sin[3]]   (valódi értékek)

Lépés 0: FeedForward([sin[0], sin[1], sin[2], sin[3]]) → predicted[0]
Lépés 1: FeedForward([sin[1], sin[2], sin[3], predicted[0]]) → predicted[1]
Lépés 2: FeedForward([sin[2], sin[3], predicted[0], predicted[1]]) → predicted[2]
...
```

Ez **pontosan az LLM szövegalkotása**: minden új token az előzőek alapján születik, és maga is bemenetté válik.

### A drift jelenség – mi az LLM "hallucinációja"?

Az autoregresszív generálásnál az előrejelzési hiba **fokozatosan halmozódik**:

```
Lépés |    Valódi |    Jósolt |   Eltérés
     0 |    0.7071 |    0.7132 |    0.0061   ← kis hiba
     4 |    1.0000 |    0.9582 |    0.0418   ← hiba nő
     8 |    0.7071 |    0.6179 |    0.0892   ← hiba tovább nő
    20 |   -1.0000 |   -0.9995 |    0.0005   ← "visszatalál"
    30 |    0.3827 |    0.2941 |    0.0886   ← újabb drift
```

**A mechanizmus:**
1. Az első előrejelzés tartalmaz egy kis hibát (ε₁)
2. Ez a hibás érték bekerül a következő kontextusba
3. A következő előrejelzés már a hibás kontextusra épül → hiba nő (ε₂ > ε₁)
4. A hiba kumulálódik: ε₁ → ε₂ → ε₃ → ...

**Ez matematikailag azonos az LLM hallucináció mechanizmusával:**

| Szinusz-generálás | LLM szövegalkotás |
|-------------------|-------------------|
| Kis hiba a jósolt sin-értékben | Nem teljesen pontos következő szó |
| Hibás érték bekerül a kontextusba | Hibás szó bekerül a promptba |
| Következő jóslás a hibás kontextusra épül | Következő token a hibás szövegre épül |
| Drift: egyre távolabb kerül a valódi hullámtól | Hallucináció: egyre messzebb a valóságtól |
| Hosszú generálásnál szétesik | Hosszú szövegnél elkalandozik |

---

## 7. Futtatás és eredmény értelmezése

### Fordítás és futtatás

```bash
cd CSBPSineWaveSample
dotnet build
dotnet run
```

### Várható kimenet

```
==========================================================
  Szinuszhullám előrejelzés – Neurális háló demo
==========================================================

Mit csinálnak a nagy nyelvi modellek (LLM-ek), mint a ChatGPT?
Egyszerűen fogalmazva: az előző N szóból megjósolják a következőt.

  [szó1, szó2, szó3, szó4] --> [szó5?]

Ez a program ugyanezt teszi, csak szavak helyett szinusz-értékekkel:

  [sin(t), sin(t+1), sin(t+2), sin(t+3)] --> [sin(t+4)?]

Tanítási adatok: 96 szinusz-pont, 92 tanítási pár
Kontextus ablak: 4 előző értékből jósolja a következőt

Tanítás indul...
Max iteráció: 50000, Konvergencia küszöb: 0,0001

  Iteráció      0 | MSE: 0,345628
  Iteráció   1000 | MSE: 0,012453
Konvergált! Iteráció: 118, MSE: 0,000100

==========================================================
  Autoregresszív generálás (mint az LLM szövegalkotás)
==========================================================

 Lépés |    Valódi |    Jósolt |   Eltérés
--------------------------------------------
     0 |    0,7071 |    0,7132 |    0,0061
     1 |    0,8315 |    0,8345 |    0,0030
     ...
    49 |   -0,3827 |   -0,2941 |    0,0886
```

### Eredmény értelmezése

| Jelenség | Magyarázat |
|----------|------------|
| Gyors konvergencia (100–200 iteráció) | A szinusz szabályos mintázata könnyen megtanulható |
| Kis eltérés az elején (< 0.01) | A háló jól generalizált a tanítóhalmaz alapján |
| Növekvő drift 20+ lépés után | Hibák kumulálódása – a kontextus fokozatosan torzul |
| Időnkénti "visszatalálás" | A szinusz periodikus – a háló néha visszakerül a helyes fázisba |
| 5 mp alatt ~50 sor | 100ms-enkénti kimenet, összesen ~50 autoregresszív lépés |

---

## 8. Kapcsolat a CSBPNegationSample projekttel

| Tulajdonság | CSBPNegationSample | CSBPSineWaveSample |
|-------------|-------------------|-------------------|
| Architektúra | [1, 4, 1] | [4, 8, 1] |
| Rejtett aktiváció | tanh | tanh |
| Kimeneti aktiváció | Lineáris | Lineáris |
| Feladat | Negáció (f(x) = -x) | Sorozat-előrejelzés |
| Tanítási minták | 9 (egyenletes mintavétel) | 92 (csúszóablak) |
| Paraméterek száma | 13 | 49 |
| LLM analógia | Nincs | Közvetlen (következő token jóslás) |
| Generálás | Egylépéses kiértékelés | Autoregresszív (5 mp) |
| Új fogalom | tanh + lineáris kimenet | Csúszóablak, drift, hallucináció |
