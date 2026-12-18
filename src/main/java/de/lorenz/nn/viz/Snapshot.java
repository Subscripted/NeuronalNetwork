package de.lorenz.nn.viz;

import java.util.List;
import java.util.Map;

/**
 * Eine unveränderliche Kopie von allem, was in einem Trainingsschritt passiert ist.
 * Wird vom Trainer-Thread gebaut und von der Oberfläche nur gelesen.
 *
 * values/gradients/shapes haben einen Eintrag pro Spalte im Trace:
 * Index 0 ist die Eingabe, Index i die Ausgabe von Modul i-1.
 * Werte und Gradienten stammen aus der Zeit VOR optimizer.step().
 */
public record Snapshot(
        int step,
        int epoch,                            // aktuelle Epoche, ab 1
        int stepInEpoch,                      // Schritt innerhalb der Epoche, ab 1
        int stepsPerEpoch,
        float loss,
        float[] newLosses,                    // alle Losses seit dem letzten Snapshot (für die Kurve)
        List<String> layerNames,              // "Eingabe", "Linear", "Tanh", ...
        List<float[]> values,
        List<float[]> gradients,
        List<int[]> shapes,
        Map<String, float[]> weights,         // "0.weight" -> Daten
        Map<String, float[]> weightGradients,
        Map<String, int[]> weightShapes,
        int[] labels,                         // MNIST: Ziffern des Batches, sonst null
        float[] targets                       // XOR: Zielwerte des Batches, sonst null
) {

    /** Zwischenstand zwischen zwei Snapshots (t = 0: from, t = 1: to). Nur Werte und Gradienten werden gemischt. */
    public static Snapshot blend(Snapshot from, Snapshot to, float t) {
        if (from == null || t >= 1 || from.columns() != to.columns()) {
            return to;
        }
        return new Snapshot(to.step, to.epoch, to.stepInEpoch, to.stepsPerEpoch, to.loss, new float[0],
                to.layerNames, lerpAll(from.values, to.values, t), lerpAll(from.gradients, to.gradients, t),
                to.shapes, to.weights, to.weightGradients, to.weightShapes, to.labels, to.targets);
    }

    private static List<float[]> lerpAll(List<float[]> a, List<float[]> b, float t) {
        List<float[]> result = new java.util.ArrayList<>();
        for (int i = 0; i < b.size(); i++) {
            float[] x = a.get(i), y = b.get(i);
            if (x.length != y.length) {
                result.add(y);
                continue;
            }
            float[] mixed = new float[y.length];
            for (int j = 0; j < y.length; j++) {
                mixed[j] = x[j] + (y[j] - x[j]) * t;
            }
            result.add(mixed);
        }
        return result;
    }

    public int columns() {
        return values.size();
    }

    public int batchSize() {
        return shapes.get(0)[0];
    }

    /** Anzahl Neuronen in Spalte col. */
    public int width(int col) {
        return shapes.get(col)[1];
    }

    public float value(int col, int sample, int neuron) {
        return values.get(col)[sample * width(col) + neuron];
    }

    public float gradient(int col, int sample, int neuron) {
        return gradients.get(col)[sample * width(col) + neuron];
    }

    /** Eine Zeile (ein Beispiel) aus Spalte col. */
    public float[] row(List<float[]> source, int col, int sample) {
        int w = width(col);
        float[] result = new float[w];
        System.arraycopy(source.get(col), sample * w, result, 0, w);
        return result;
    }
}
