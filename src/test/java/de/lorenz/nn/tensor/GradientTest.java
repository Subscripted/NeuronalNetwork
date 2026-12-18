package de.lorenz.nn.tensor;

import de.lorenz.nn.GradCheck;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * Prüft jede Rückwärtsregel gegen die numerische Ableitung.
 * Jede Rechnung endet mit sum() oder mean(), weil backward() auf einem
 * einzelnen Wert gestartet wird.
 */
class GradientTest {

    private static final Tensor A = Tensor.of(new float[][]{{0.5f, -1.2f, 2.0f}, {1.5f, 0.3f, -0.7f}});
    private static final Tensor B = Tensor.of(new float[][]{{1.1f, 0.4f, -0.9f}, {-0.6f, 2.2f, 0.8f}});
    private static final Tensor POSITIVE = Tensor.of(new float[][]{{0.5f, 1.2f, 2.0f}, {3.1f, 0.8f, 1.7f}});

    @Test
    void add() {
        GradCheck.check("add", in -> in.get(0).add(in.get(1)).mul(in.get(1)).sum(), A, B);
    }

    @Test
    void mul() {
        GradCheck.check("mul", in -> in.get(0).mul(in.get(1)).sum(), A, B);
    }

    @Test
    void sub() {
        GradCheck.check("sub", in -> in.get(0).sub(in.get(1)).pow(2).sum(), A, B);
    }

    @Test
    @DisplayName("mul mit sich selbst (Tensor wird zweimal verwendet)")
    void mulSelf() {
        GradCheck.check("a·a", in -> in.get(0).mul(in.get(0)).sum(), A);
    }

    @Test
    void scalarOverloads() {
        GradCheck.check("add(float)/mul(float)", in -> in.get(0).mul(3f).add(2f).pow(2).sum(), A);
    }

    @Test
    void pow() {
        GradCheck.check("pow(3)", in -> in.get(0).pow(3).sum(), A);
    }

    @Test
    void exp() {
        GradCheck.check("exp", in -> in.get(0).exp().sum(), A);
    }

    @Test
    void log() {
        GradCheck.check("log", in -> in.get(0).log().sum(), POSITIVE);
    }

    @Test
    void relu() {
        // keine Werte nahe 0, dort ist ReLU nicht ableitbar
        GradCheck.check("relu", in -> in.get(0).relu().mul(in.get(0)).sum(), A);
    }

    @Test
    void sigmoid() {
        GradCheck.check("sigmoid", in -> in.get(0).sigmoid().sum(), A);
    }

    @Test
    void tanh() {
        GradCheck.check("tanh", in -> in.get(0).tanh().sum(), A);
    }

    @Test
    void mean() {
        GradCheck.check("mean", in -> in.get(0).pow(2).mean(), A);
    }

    @Test
    void matmul() {
        Tensor w = Tensor.of(new float[][]{{0.2f, -0.5f}, {1.0f, 0.7f}, {-0.3f, 0.4f}});   // [3, 2]
        GradCheck.check("matmul", in -> in.get(0).matmul(in.get(1)).pow(2).sum(), A, w);
    }

    @Test
    void transpose() {
        Tensor w = Tensor.of(new float[][]{{1f, 2f}, {3f, 4f}, {5f, 6f}});                 // [3, 2]
        GradCheck.check("transpose", in -> in.get(0).transpose().mul(in.get(1)).sum(), A, w);
    }

    @Test
    void addRow() {
        Tensor bias = Tensor.of(new float[][]{{0.1f, -0.2f, 0.3f}});
        GradCheck.check("addRow", in -> in.get(0).addRow(in.get(1)).pow(2).sum(), A, bias);
    }

    @Test
    void softmaxCrossEntropy() {
        int[] labels = {2, 0};
        GradCheck.check("softmaxCrossEntropy", in -> in.get(0).softmaxCrossEntropy(labels), A);
    }

    @Test
    @DisplayName("ganze Schicht: relu(x · W + b) → Cross-Entropy")
    void fullLayer() {
        Tensor w = Tensor.of(new float[][]{{0.2f, -0.5f, 0.1f}, {1.0f, 0.7f, -0.4f}, {-0.3f, 0.4f, 0.9f}});
        Tensor b = Tensor.of(new float[][]{{0.05f, -0.1f, 0.2f}});
        int[] labels = {1, 2};
        GradCheck.check("Schicht",
                in -> in.get(0).matmul(in.get(1)).addRow(in.get(2)).tanh().softmaxCrossEntropy(labels),
                A, w, b);
    }
}
