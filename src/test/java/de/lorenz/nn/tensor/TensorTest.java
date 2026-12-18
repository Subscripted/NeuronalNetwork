package de.lorenz.nn.tensor;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Prüft die Vorwärtsrechnung und die Grundfunktionen des Tensors. */
class TensorTest {

    private static final float TOL = 1e-5f;

    private static Tensor t(float[][] values) {
        return Tensor.of(values);
    }

    @Nested
    @DisplayName("Erzeugen und Grundlagen")
    class Basics {

        @Test
        void ofSetsShapeAndValues() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}});
            assertArrayEquals(new int[]{2, 3}, x.getShape());
            assertEquals(2, x.rows());
            assertEquals(3, x.columns());
            assertEquals(6, x.size());
            assertEquals(6f, x.get(1, 2));
            assertArrayEquals(new float[]{1, 2, 3, 4, 5, 6}, x.getData());
        }

        @Test
        void constructorRejectsWrongLength() {
            assertThrows(IllegalArgumentException.class, () -> new Tensor(new float[5], 2, 3));
        }

        @Test
        void constructorRejectsNonPositiveDimension() {
            assertThrows(IllegalArgumentException.class, () -> new Tensor(new float[0], 0, 3));
        }

        @Test
        void ofRejectsRaggedRows() {
            assertThrows(IllegalArgumentException.class, () -> t(new float[][]{{1, 2}, {3}}));
        }

        @Test
        void getRejectsOutOfBounds() {
            Tensor x = t(new float[][]{{1, 2}, {3, 4}});
            assertThrows(IndexOutOfBoundsException.class, () -> x.get(2, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> x.get(0, -1));
        }

        @Test
        void zerosIsAllZero() {
            Tensor z = Tensor.zeros(3, 4);
            assertArrayEquals(new int[]{3, 4}, z.getShape());
            for (float v : z.getData()) assertEquals(0f, v);
        }

        @Test
        void randStaysInRange() {
            Tensor r = Tensor.rand(-0.5f, 0.5f, 50, 50);
            for (float v : r.getData()) {
                assertTrue(v >= -0.5f && v < 0.5f, "Wert außerhalb des Bereichs: " + v);
            }
        }

        @Test
        @DisplayName("Getter geben Kopien zurück")
        void gettersReturnCopies() {
            Tensor x = t(new float[][]{{1, 2}});
            x.getData()[0] = 99;
            x.getShape()[0] = 99;
            assertEquals(1f, x.get(0, 0));
            assertArrayEquals(new int[]{1, 2}, x.getShape());
        }

        @Test
        @DisplayName("Konstruktor kopiert das übergebene Array")
        void constructorCopiesInput() {
            float[] data = {1, 2};
            Tensor x = new Tensor(data, 1, 2);
            data[0] = 99;
            assertEquals(1f, x.get(0, 0));
        }

        @Test
        void itemReturnsSingleValue() {
            assertEquals(7f, t(new float[][]{{7}}).item());
        }

        @Test
        void itemRejectsMultipleValues() {
            assertThrows(IllegalArgumentException.class, () -> t(new float[][]{{1, 2}}).item());
        }

        @Test
        void copyFromOverwritesValues() {
            Tensor x = Tensor.zeros(1, 3);
            x.copyFrom(new float[]{4, 5, 6});
            assertArrayEquals(new float[]{4, 5, 6}, x.getData());
            assertThrows(IllegalArgumentException.class, () -> x.copyFrom(new float[2]));
        }
    }

    @Nested
    @DisplayName("Vorwärtsrechnung")
    class Forward {

        @Test
        void addMulSub() {
            Tensor a = t(new float[][]{{1, 2}, {3, 4}});
            Tensor b = t(new float[][]{{5, 6}, {7, 8}});
            assertArrayEquals(new float[]{6, 8, 10, 12}, a.add(b).getData());
            assertArrayEquals(new float[]{5, 12, 21, 32}, a.mul(b).getData());
            assertArrayEquals(new float[]{-4, -4, -4, -4}, a.sub(b).getData());
            assertArrayEquals(new float[]{-1, -2, -3, -4}, a.neg().getData());
        }

        @Test
        void elementwiseRejectsDifferentShapes() {
            Tensor a = t(new float[][]{{1, 2, 3}});
            Tensor b = t(new float[][]{{1}, {2}, {3}});
            assertThrows(IllegalArgumentException.class, () -> a.add(b));
            assertThrows(IllegalArgumentException.class, () -> a.mul(b));
        }

        @Test
        void matmul() {
            Tensor a = t(new float[][]{{1, 2}, {3, 4}});
            Tensor b = t(new float[][]{{5, 6}, {7, 8}});
            assertArrayEquals(new float[]{19, 22, 43, 50}, a.matmul(b).getData());
        }

        @Test
        void matmulNonSquare() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}});          // [2, 3]
            Tensor w = t(new float[][]{{1, 0}, {0, 1}, {1, 1}});        // [3, 2]
            Tensor y = x.matmul(w);
            assertArrayEquals(new int[]{2, 2}, y.getShape());
            assertArrayEquals(new float[]{4, 5, 10, 11}, y.getData());
        }

        @Test
        void matmulRejectsWrongInnerSize() {
            Tensor a = t(new float[][]{{1, 2, 3}});
            assertThrows(IllegalArgumentException.class, () -> a.matmul(a));
        }

        @Test
        void transpose() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}}).transpose();
            assertArrayEquals(new int[]{3, 2}, x.getShape());
            assertArrayEquals(new float[]{1, 4, 2, 5, 3, 6}, x.getData());
        }

        @Test
        @DisplayName("zweimal transponieren ergibt das Original")
        void transposeTwice() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}});
            assertArrayEquals(x.getData(), x.transpose().transpose().getData());
        }

        @Test
        void addRow() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}});
            Tensor b = t(new float[][]{{10, 20, 30}});
            assertArrayEquals(new float[]{11, 22, 33, 14, 25, 36}, x.addRow(b).getData());
        }

        @Test
        void addRowRejectsWrongBias() {
            Tensor x = t(new float[][]{{1, 2, 3}});
            assertThrows(IllegalArgumentException.class, () -> x.addRow(t(new float[][]{{1, 2}})));
        }

        @Test
        void sumAndMean() {
            Tensor x = t(new float[][]{{1, 2}, {3, 4}});
            assertEquals(10f, x.sum().item(), TOL);
            assertEquals(2.5f, x.mean().item(), TOL);
            assertArrayEquals(new int[]{1, 1}, x.sum().getShape());
        }

        @Test
        void activationsAtZero() {
            Tensor zero = t(new float[][]{{0}});
            assertEquals(0.5f, zero.sigmoid().item(), TOL);
            assertEquals(0f, zero.tanh().item(), TOL);
            assertEquals(0f, zero.relu().item(), TOL);
            assertEquals(1f, zero.exp().item(), TOL);
        }

        @Test
        void reluCutsNegatives() {
            assertArrayEquals(new float[]{0, 0, 2}, t(new float[][]{{-3, 0, 2}}).relu().getData());
        }

        @Test
        @DisplayName("softmax: jede Zeile ergibt 1")
        void softmaxRowsSumToOne() {
            Tensor p = t(new float[][]{{2f, 1f, 0.1f}, {0f, 0f, 0f}, {-5f, 3f, 1f}}).softmax();
            float[] d = p.getData();
            for (int r = 0; r < 3; r++) {
                assertEquals(1f, d[r * 3] + d[r * 3 + 1] + d[r * 3 + 2], TOL);
            }
            assertEquals(0.659f, d[0], 1e-3f);
            assertEquals(1f / 3, d[3], TOL);
        }

        @Test
        @DisplayName("softmax bleibt bei riesigen Werten stabil")
        void softmaxStable() {
            float[] d = t(new float[][]{{1000f, 999f, 998f}}).softmax().getData();
            for (float v : d) assertFalse(Float.isNaN(v) || Float.isInfinite(v));
        }

        @Test
        void argmaxRows() {
            Tensor x = t(new float[][]{{0.1f, 0.7f, 0.2f}, {0.9f, 0.05f, 0.05f}, {0.2f, 0.3f, 0.5f}});
            assertArrayEquals(new int[]{1, 0, 2}, x.argmaxRows());
        }
    }

    @Nested
    @DisplayName("Autograd")
    class Autograd {

        @Test
        void knownMatmulGradients() {
            Tensor a = t(new float[][]{{1, 2}, {3, 4}});
            Tensor b = t(new float[][]{{5, 6}, {7, 8}});
            a.matmul(b).sum().backward();
            assertArrayEquals(new float[]{11, 15, 11, 15}, a.getGradient());
            assertArrayEquals(new float[]{4, 4, 6, 6}, b.getGradient());
        }

        @Test
        @DisplayName("ein mehrfach verwendeter Tensor bekommt alle Beiträge")
        void sharedTensorAccumulates() {
            Tensor s = t(new float[][]{{3}});
            s.mul(s).sum().backward();
            assertEquals(6f, s.getGradient()[0], TOL);
        }

        @Test
        void addRowBiasCollectsAllRows() {
            Tensor x = t(new float[][]{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
            Tensor b = t(new float[][]{{10, 20, 30}});
            x.addRow(b).sum().backward();
            assertArrayEquals(new float[]{3, 3, 3}, b.getGradient());
        }

        @Test
        void zeroGradientResets() {
            Tensor a = t(new float[][]{{1, 2}});
            a.mul(a).sum().backward();
            a.zeroGradient();
            assertArrayEquals(new float[]{0, 0}, a.getGradient());
        }

        @Test
        @DisplayName("ohne zeroGradient addieren sich die Gradienten")
        void gradientsAccumulateWithoutReset() {
            Tensor a = t(new float[][]{{2}});
            a.sum().backward();
            a.sum().backward();
            assertEquals(2f, a.getGradient()[0], TOL);
        }

        @Test
        void applyGradient() {
            Tensor a = t(new float[][]{{1, 2}});
            a.mul(a).sum().backward();            // Gradient = 2a = [2, 4]
            a.applyGradient(0.5f);                 // a − 0.5 · [2, 4]
            assertArrayEquals(new float[]{0, 0}, a.getData());
        }
    }
}
