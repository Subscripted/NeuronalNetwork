package de.lorenz.nn.optim;

import de.lorenz.nn.loss.Loss;
import de.lorenz.nn.module.Linear;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.module.Sigmoid;
import de.lorenz.nn.module.Tanh;
import de.lorenz.nn.tensor.Tensor;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.RepeatedTest;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class OptimizerTest {

    private static final Tensor X = Tensor.of(new float[][]{{0, 0}, {0, 1}, {1, 0}, {1, 1}});
    private static final Tensor Y = Tensor.of(new float[][]{{0}, {1}, {1}, {0}});

    @Test
    @DisplayName("SGD: Wert − Lernrate · Gradient")
    void sgdStep() {
        Tensor p = Tensor.of(new float[][]{{1, 2}});
        Optimizer sgd = new SGD(List.of(p), 0.1f);
        p.mul(p).sum().backward();                 // Gradient = 2p = [2, 4]
        sgd.step();
        assertArrayEquals(new float[]{0.8f, 1.6f}, p.getData(), 1e-6f);
    }

    @Test
    @DisplayName("Adam: erster Schritt ist ungefähr Lernrate · Vorzeichen des Gradienten")
    void adamFirstStep() {
        // Nach der Startkorrektur ist im ersten Schritt mHat = g und vHat = g²,
        // also Schritt = lr · g / |g| = lr · Vorzeichen(g), unabhängig von der Größe des Gradienten.
        Tensor p = Tensor.of(new float[][]{{1f, -2f, 50f}});
        Optimizer adam = new Adam(List.of(p), 0.01f);
        p.mul(p).sum().backward();                 // Gradient = [2, −4, 100]
        adam.step();
        assertArrayEquals(new float[]{0.99f, -1.99f, 49.99f}, p.getData(), 1e-4f);
    }

    @Test
    void zeroGradientResetsParameters() {
        Tensor p = Tensor.of(new float[][]{{1, 2}});
        Optimizer adam = new Adam(List.of(p), 0.01f);
        p.mul(p).sum().backward();
        adam.zeroGradient();
        assertArrayEquals(new float[]{0, 0}, p.getGradient());
    }

    @Test
    void optimizerKeepsOwnCopyOfList() {
        Tensor p = Tensor.of(new float[][]{{1}});
        java.util.ArrayList<Tensor> list = new java.util.ArrayList<>(List.of(p));
        Optimizer sgd = new SGD(list, 0.1f);
        list.clear();                                 // darf den Optimierer nicht beeinflussen
        p.mul(p).sum().backward();
        sgd.step();
        assertEquals(0.8f, p.getData()[0], 1e-6f);
    }

    /** Lernt XOR; wird dreimal wiederholt, weil die Startgewichte zufällig sind. */
    @RepeatedTest(3)
    void adamLearnsXor() {
        Sequential model = new Sequential(new Linear(2, 8), new Tanh(), new Linear(8, 1), new Sigmoid());
        Optimizer adam = new Adam(model.parameters(), 0.05f);
        float loss = trainXor(model, adam, 1500);
        assertTrue(loss < 0.01f, "Adam hat XOR nicht gelernt, Loss: " + loss);
        assertXorPredictions(model);
    }

    @RepeatedTest(3)
    void sgdLearnsXor() {
        Sequential model = new Sequential(new Linear(2, 8), new Tanh(), new Linear(8, 1), new Sigmoid());
        Optimizer sgd = new SGD(model.parameters(), 1f);
        float loss = trainXor(model, sgd, 3000);
        assertTrue(loss < 0.02f, "SGD hat XOR nicht gelernt, Loss: " + loss);
        assertXorPredictions(model);
    }

    private static float trainXor(Sequential model, Optimizer optimizer, int epochs) {
        float last = Float.NaN;
        for (int epoch = 0; epoch < epochs; epoch++) {
            Tensor loss = Loss.mse(model.forward(X), Y);
            optimizer.zeroGradient();
            loss.backward();
            optimizer.step();
            last = loss.item();
        }
        return last;
    }

    private static void assertXorPredictions(Sequential model) {
        float[] p = model.forward(X).getData();
        assertTrue(p[0] < 0.5f && p[1] > 0.5f && p[2] > 0.5f && p[3] < 0.5f,
                "Falsche XOR-Vorhersagen: " + java.util.Arrays.toString(p));
    }
}
