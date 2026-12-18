package de.lorenz.nn.loss;

import de.lorenz.nn.tensor.Tensor;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LossTest {

    private static final float TOL = 1e-3f;

    @Test
    void mseKnownValue() {
        Tensor pred = Tensor.of(new float[][]{{1, 2}, {3, 4}});
        Tensor target = Tensor.of(new float[][]{{1, 1}, {1, 1}});
        // (0² + 1² + 2² + 3²) / 4 = 14 / 4 = 3.5
        assertEquals(3.5f, Loss.mse(pred, target).item(), TOL);
    }

    @Test
    void mseIsZeroForPerfectPrediction() {
        Tensor x = Tensor.of(new float[][]{{0.3f, 0.7f}});
        assertEquals(0f, Loss.mse(x, x).item(), TOL);
    }

    @Test
    void crossEntropyKnownValue() {
        Tensor logits = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}});
        Tensor loss = Loss.crossEntropy(logits, new int[]{0});
        assertEquals(0.417f, loss.item(), TOL);

        loss.backward();
        assertArrayEquals(new float[]{-0.341f, 0.242f, 0.099f}, logits.getGradient(), TOL);
    }

    @Test
    @DisplayName("Cross-Entropy ist ein Durchschnitt über die Zeilen")
    void crossEntropyAverages() {
        Tensor one = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}});
        Tensor two = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}, {2.0f, 1.0f, 0.1f}});
        assertEquals(Loss.crossEntropy(one, new int[]{0}).item(),
                Loss.crossEntropy(two, new int[]{0, 0}).item(), 1e-6f);
    }

    @Test
    void crossEntropyStableForHugeLogits() {
        float loss = Loss.crossEntropy(Tensor.of(new float[][]{{1000f, 999f, 998f}}), new int[]{0}).item();
        assertFalse(Float.isNaN(loss) || Float.isInfinite(loss));
        assertEquals(0.408f, loss, TOL);
    }

    @Test
    @DisplayName("sicher richtig → kleiner Loss, sicher falsch → großer Loss")
    void crossEntropyRewardsConfidence() {
        Tensor logits = Tensor.of(new float[][]{{10f, 0f, 0f}});
        assertTrue(Loss.crossEntropy(logits, new int[]{0}).item() < 0.001f);
        assertTrue(Loss.crossEntropy(logits, new int[]{1}).item() > 9f);
    }

    @Test
    void crossEntropyRejectsInvalidLabels() {
        Tensor logits = Tensor.of(new float[][]{{1f, 2f, 3f}});
        assertThrows(IllegalArgumentException.class, () -> Loss.crossEntropy(logits, new int[]{3}));
        assertThrows(IllegalArgumentException.class, () -> Loss.crossEntropy(logits, new int[]{-1}));
        assertThrows(IllegalArgumentException.class, () -> Loss.crossEntropy(logits, new int[]{0, 1}));
    }
}
