// CSBPSineWaveSample – Szinuszhullám előrejelzés neurális hálóval
// Kapcsolat az LLM-ekkel: "következő token előrejelzés"

// ============================================================
// 1. BEVEZETŐ – Az LLM és a szinuszhullám kapcsolata
// ============================================================

Console.WriteLine("==========================================================");
Console.WriteLine("  Szinuszhullám előrejelzés – Neurális háló demo");
Console.WriteLine("==========================================================");
Console.WriteLine();
Console.WriteLine("Mit csinálnak a nagy nyelvi modellek (LLM-ek), mint a ChatGPT?");
Console.WriteLine("Egyszerűen fogalmazva: az előző N szóból megjósolják a következőt.");
Console.WriteLine();
Console.WriteLine("  [szó1, szó2, szó3, szó4] --> [szó5?]");
Console.WriteLine();
Console.WriteLine("Ez a program ugyanezt teszi, csak szavak helyett szinusz-értékekkel:");
Console.WriteLine();
Console.WriteLine("  [sin(t), sin(t+1), sin(t+2), sin(t+3)] --> [sin(t+4)?]");
Console.WriteLine();
Console.WriteLine("A neurális háló megtanulja a szinuszhullám mintázatát,");
Console.WriteLine("majd autoregresszívan generál – mint az LLM szöveget.");
Console.WriteLine();
Console.WriteLine("Architektúra: 4 bemenet → 8 rejtett neuron (tanh) → 1 kimenet (lineáris)");
Console.WriteLine("==========================================================");
Console.WriteLine();

// ============================================================
// 2. ADATGENERÁLÁS – Szinusz adatok + csúszóablak párok
// ============================================================

const int pointsPerCycle = 32;
const int cycles = 3;
const int totalPoints = pointsPerCycle * cycles; // 96 pont
const int contextSize = 4;

// Szinusz értékek generálása: 96 pont, 3 teljes ciklus
double[] sineData = new double[totalPoints];
for (int i = 0; i < totalPoints; i++)
{
    sineData[i] = Math.Sin(2.0 * Math.PI * i / pointsPerCycle);
}

// Csúszóablak párok: input = [sin[i]..sin[i+3]], target = [sin[i+4]]
int pairCount = totalPoints - contextSize; // 92 pár
double[][] inputs = new double[pairCount][];
double[][] targets = new double[pairCount][];

for (int i = 0; i < pairCount; i++)
{
    inputs[i] = new double[contextSize];
    for (int j = 0; j < contextSize; j++)
    {
        inputs[i][j] = sineData[i + j];
    }
    targets[i] = new double[] { sineData[i + contextSize] };
}

Console.WriteLine($"Tanítási adatok: {totalPoints} szinusz-pont, {pairCount} tanítási pár");
Console.WriteLine($"Kontextus ablak: {contextSize} előző értékből jósolja a következőt");
Console.WriteLine();

// ============================================================
// 3. TANÍTÁS – BackPropagate loop
// ============================================================

var network = new CSBPSineWaveSample.BPNeuralNetwork(
    learnRate: 0.01,
    momentum: 0.9,
    layers: 3,
    layerSpec: new int[] { 4, 8, 1 }
);

const int maxIterations = 50000;
const double convergenceThreshold = 0.0001;

Console.WriteLine("Tanítás indul...");
Console.WriteLine($"Max iteráció: {maxIterations}, Konvergencia küszöb: {convergenceThreshold}");
Console.WriteLine();

int iteration = 0;
double mse = double.MaxValue;

while (iteration < maxIterations && mse > convergenceThreshold)
{
    mse = 0.0;
    for (int i = 0; i < pairCount; i++)
    {
        network.BackPropagate(inputs[i], targets[i]);
        network.FeedForward(inputs[i]);
        mse += network.MeanSquareError(targets[i]);
    }
    mse /= pairCount;

    if (iteration % 1000 == 0)
    {
        Console.WriteLine($"  Iteráció {iteration,6} | MSE: {mse:F6}");
    }

    iteration++;
}

Console.WriteLine();
if (mse <= convergenceThreshold)
{
    Console.WriteLine($"Konvergált! Iteráció: {iteration}, MSE: {mse:F6}");
}
else
{
    Console.WriteLine($"Max iteráció elérve. Végső MSE: {mse:F6}");
}
Console.WriteLine();

// ============================================================
// 4. AUTOREGRESSZÍV GENERÁLÁS – 5 másodpercig, 100ms-enként
// ============================================================

Console.WriteLine("==========================================================");
Console.WriteLine("  Autoregresszív generálás (mint az LLM szövegalkotás)");
Console.WriteLine("==========================================================");
Console.WriteLine();
Console.WriteLine("A háló a saját előrejelzéseit használja következő bemenetként.");
Console.WriteLine("Ez pontosan az LLM működése: minden új token az előzőek alapján.");
Console.WriteLine();
Console.WriteLine($"{"Lépés",6} | {"Valódi",9} | {"Jósolt",9} | {"Eltérés",9}");
Console.WriteLine(new string('-', 44));

// Kezdeti kontextus: a sineData első 4 értéke
double[] context = new double[contextSize];
for (int i = 0; i < contextSize; i++)
{
    context[i] = sineData[i];
}

var endTime = DateTime.Now.AddSeconds(5);
int step = 0;

while (DateTime.Now < endTime)
{
    // Előrejelzés
    network.FeedForward(context);
    double predicted = network.OutValue(0);

    // Valódi érték (ha van még adatunk)
    int realIndex = contextSize + step;
    double real = realIndex < totalPoints
        ? sineData[realIndex]
        : Math.Sin(2.0 * Math.PI * realIndex / pointsPerCycle);

    double diff = Math.Abs(real - predicted);

    Console.WriteLine($"{step,6} | {real,9:F4} | {predicted,9:F4} | {diff,9:F4}");

    // Kontextus ablak tolása: eltoljuk és a jósolt értéket tesszük a végére
    for (int i = 0; i < contextSize - 1; i++)
    {
        context[i] = context[i + 1];
    }
    context[contextSize - 1] = predicted;

    step++;
    Thread.Sleep(100);
}

// ============================================================
// 5. ÖSSZEFOGLALÁS – LLM analógia és drift magyarázat
// ============================================================

Console.WriteLine();
Console.WriteLine("==========================================================");
Console.WriteLine("  Összefoglalás – Mit tanultunk?");
Console.WriteLine("==========================================================");
Console.WriteLine();
Console.WriteLine("1. A neurális háló megtanulta a szinuszhullám mintázatát.");
Console.WriteLine("   Ugyanígy tanulnak az LLM-ek nyelvi mintázatokat.");
Console.WriteLine();
Console.WriteLine("2. Az autoregresszív generálásnál az eltérés (drift) nő.");
Console.WriteLine("   Ez az LLM 'hallucináció' mechanizmusa:");
Console.WriteLine("   - Kezdetben: kis hibák, pontos előrejelzés");
Console.WriteLine("   - Később: a hibák összegyűlnek, a kontextus 'eltorzul'");
Console.WriteLine("   - A háló saját hibás kimenetét használja következő bemenetként");
Console.WriteLine();
Console.WriteLine("3. Az LLM-ek is elveszíthetik a 'fonalat' hosszú generálásnál –");
Console.WriteLine("   ez matematikailag ugyanaz a drift jelenség!");
Console.WriteLine();
Console.WriteLine("Analógia:");
Console.WriteLine("  sin(t) értékek  ≈  szavak/tokenek a szövegben");
Console.WriteLine("  kontextus ablak ≈  az LLM 'emlékezete' (context window)");
Console.WriteLine("  drift növekedés ≈  hallucináció, tévedés hosszú szövegnél");
Console.WriteLine("==========================================================");
