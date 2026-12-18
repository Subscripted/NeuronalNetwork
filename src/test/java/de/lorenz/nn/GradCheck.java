package de.lorenz.nn;

import de.lorenz.nn.tensor.Tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Vergleicht die Gradienten aus backward() mit einer numerischen Näherung.
 *
 * Für jeden einzelnen Eingabewert x wird gerechnet:
 *     (f(x + eps) − f(x − eps)) / (2 · eps)
 * Das ist die Steigung von f an dieser Stelle, also genau das, was der
 * Gradient sein soll. Stimmen beide überein, ist die Rückwärtsregel richtig.
 */
public final class GradCheck {

    private static final float EPS = 1e-2f;
    private static final float ABS_TOL = 1e-2f;
    private static final float REL_TOL = 2e-2f;

    private GradCheck() {
    }

    /**
     * @param name   Name für die Fehlermeldung
     * @param f      Rechnung, die aus den Eingaben einen Tensor mit genau einem Wert macht
     * @param inputs Eingabe-Tensoren (werden nicht verändert)
     */
    public static void check(String name, Function<List<Tensor>, Tensor> f, Tensor... inputs) {
        // 1. Analytische Gradienten über backward()
        List<Tensor> fresh = copies(inputs, -1, -1, 0);
        Tensor loss = f.apply(fresh);
        loss.backward();

        for (int k = 0; k < inputs.length; k++) {
            float[] analytic = fresh.get(k).getGradient();

            // 2. Numerische Gradienten, Wert für Wert
            for (int i = 0; i < inputs[k].size(); i++) {
                float plus = f.apply(copies(inputs, k, i, +EPS)).item();
                float minus = f.apply(copies(inputs, k, i, -EPS)).item();
                float numeric = (plus - minus) / (2 * EPS);

                float diff = Math.abs(analytic[i] - numeric);
                float scale = Math.max(Math.abs(analytic[i]), Math.abs(numeric));
                if (diff > ABS_TOL + REL_TOL * scale) {
                    fail(String.format(
                            "%s: Gradient von Eingabe %d an Position %d stimmt nicht.%n"
                                    + "  backward(): %.6f%n  numerisch:  %.6f%n  Eingabe: %s",
                            name, k, i, analytic[i], numeric, Arrays.toString(inputs[k].getData())));
                }
            }
        }
    }

    /** Frische Kopien aller Eingaben; bei Eingabe k wird Wert i um delta verschoben. */
    private static List<Tensor> copies(Tensor[] inputs, int k, int i, float delta) {
        List<Tensor> result = new ArrayList<>();
        for (int j = 0; j < inputs.length; j++) {
            float[] data = inputs[j].getData();
            if (j == k) {
                data[i] += delta;
            }
            result.add(new Tensor(data, inputs[j].getShape()));
        }
        return result;
    }
}
