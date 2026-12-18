package de.lorenz.nn.backend;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Prüft, ob ein Backend richtig rechnet, indem es mit einer einfachen, langsamen Referenz verglichen wird.
 * Für jedes neue Backend (z. B. später TornadoBackend) eine kleine Unterklasse anlegen,
 * die nur backend() überschreibt – alle Tests hier laufen dann automatisch auch dafür.
 */
abstract class BackendContractTest {

    /** Größen [m, k, n]: winzig, ungerade, eine Seite 1, und die echte MNIST-Schicht. */
    private static final int[][] SIZES = {
            {1, 1, 1}, {2, 3, 4}, {7, 13, 5}, {1, 50, 1}, {33, 1, 17}, {64, 784, 128}, {1000, 128, 10}
    };

    protected abstract Backend backend();

    // ---------- Referenz: die einfachste mögliche Rechnung, drei Schleifen ----------

    private static float[] referenceMatmul(float[] a, float[] b, int m, int k, int n) {
        float[] out = new float[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int p = 0; p < k; p++) sum += (double) a[i * k + p] * b[p * n + j];
                out[i * n + j] = (float) sum;
            }
        return out;
    }

    /** gradA = gradOut · bᵀ */
    private static float[] referenceGradA(float[] gradOut, float[] b, int m, int k, int n) {
        float[] gradA = new float[m * k];
        for (int i = 0; i < m; i++)
            for (int p = 0; p < k; p++) {
                double sum = 0;
                for (int j = 0; j < n; j++) sum += (double) gradOut[i * n + j] * b[p * n + j];
                gradA[i * k + p] = (float) sum;
            }
        return gradA;
    }

    /** gradB = aᵀ · gradOut */
    private static float[] referenceGradB(float[] a, float[] gradOut, int m, int k, int n) {
        float[] gradB = new float[k * n];
        for (int p = 0; p < k; p++)
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int i = 0; i < m; i++) sum += (double) a[i * k + p] * gradOut[i * n + j];
                gradB[p * n + j] = (float) sum;
            }
        return gradB;
    }

    // ---------- Tests ----------

    @Test
    @DisplayName("matmul stimmt für alle Größen mit der Referenz überein")
    void matmul() {
        Random random = new Random(1);
        for (int[] s : SIZES) {
            int m = s[0], k = s[1], n = s[2];
            float[] a = random(random, m * k);
            float[] b = random(random, k * n);
            float[] out = new float[m * n];
            backend().matmul(a, b, out, m, k, n);
            assertClose(referenceMatmul(a, b, m, k, n), out, "matmul " + m + "x" + k + "x" + n);
        }
    }

    @Test
    @DisplayName("matmulGradA stimmt für alle Größen mit der Referenz überein")
    void gradA() {
        Random random = new Random(2);
        for (int[] s : SIZES) {
            int m = s[0], k = s[1], n = s[2];
            float[] gradOut = random(random, m * n);
            float[] b = random(random, k * n);
            float[] gradA = new float[m * k];
            backend().matmulGradA(gradOut, b, gradA, m, k, n);
            assertClose(referenceGradA(gradOut, b, m, k, n), gradA, "gradA " + m + "x" + k + "x" + n);
        }
    }

    @Test
    @DisplayName("matmulGradB stimmt für alle Größen mit der Referenz überein")
    void gradB() {
        Random random = new Random(3);
        for (int[] s : SIZES) {
            int m = s[0], k = s[1], n = s[2];
            float[] a = random(random, m * k);
            float[] gradOut = random(random, m * n);
            float[] gradB = new float[k * n];
            backend().matmulGradB(a, gradOut, gradB, m, k, n);
            assertClose(referenceGradB(a, gradOut, m, k, n), gradB, "gradB " + m + "x" + k + "x" + n);
        }
    }

    @Test
    @DisplayName("Gradienten werden aufaddiert (+=), nicht überschrieben")
    void gradientsAccumulate() {
        Random random = new Random(4);
        int m = 5, k = 6, n = 7;
        float[] a = random(random, m * k);
        float[] b = random(random, k * n);
        float[] gradOut = random(random, m * n);

        float[] gradA = filled(m * k, 1f);
        float[] gradB = filled(k * n, 1f);
        backend().matmulGradA(gradOut, b, gradA, m, k, n);
        backend().matmulGradB(a, gradOut, gradB, m, k, n);

        assertClose(plusOne(referenceGradA(gradOut, b, m, k, n)), gradA, "gradA += ");
        assertClose(plusOne(referenceGradB(a, gradOut, m, k, n)), gradB, "gradB += ");
    }

    @Test
    @DisplayName("Eingaben werden nicht verändert")
    void inputsUnchanged() {
        Random random = new Random(5);
        int m = 8, k = 9, n = 10;
        float[] a = random(random, m * k);
        float[] b = random(random, k * n);
        float[] gradOut = random(random, m * n);
        float[] aCopy = a.clone(), bCopy = b.clone(), gradOutCopy = gradOut.clone();

        backend().matmul(a, b, new float[m * n], m, k, n);
        backend().matmulGradA(gradOut, b, new float[m * k], m, k, n);
        backend().matmulGradB(a, gradOut, new float[k * n], m, k, n);

        assertArrayEquals(aCopy, a);
        assertArrayEquals(bCopy, b);
        assertArrayEquals(gradOutCopy, gradOut);
    }

    @Test
    @DisplayName("Ergebnis ist bei mehrfacher Ausführung gleich (keine Race Condition)")
    void deterministic() {
        Random random = new Random(6);
        int m = 64, k = 784, n = 128;
        float[] a = random(random, m * k);
        float[] gradOut = random(random, m * n);
        float[] first = new float[k * n];
        backend().matmulGradB(a, gradOut, first, m, k, n);
        for (int run = 0; run < 5; run++) {
            float[] again = new float[k * n];
            backend().matmulGradB(a, gradOut, again, m, k, n);
            assertArrayEquals(first, again, "Lauf " + run + " weicht ab");
        }
    }

    // ---------- Hilfen ----------

    private static float[] random(Random random, int size) {
        float[] values = new float[size];
        for (int i = 0; i < size; i++) values[i] = random.nextFloat() * 2 - 1;
        return values;
    }

    private static float[] filled(int size, float value) {
        float[] values = new float[size];
        java.util.Arrays.fill(values, value);
        return values;
    }

    private static float[] plusOne(float[] values) {
        for (int i = 0; i < values.length; i++) values[i] += 1;
        return values;
    }

    /**
     * Floats mit Toleranz vergleichen: Ein anderes Backend darf in anderer Reihenfolge summieren
     * und dadurch in den letzten Stellen abweichen. Die Toleranz wächst mit dem Betrag des Werts.
     */
    private static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": Länge");
        for (int i = 0; i < expected.length; i++) {
            float tolerance = 1e-4f + 1e-4f * Math.abs(expected[i]);
            if (Math.abs(expected[i] - actual[i]) > tolerance) {
                fail(what + ": Position " + i + " erwartet " + expected[i] + ", war " + actual[i]);
            }
        }
    }
}
