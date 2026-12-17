package de.lorenz.nn.loss;

import de.lorenz.nn.tensor.Tensor;

public class Loss {

    private Loss() {
    }

    public static Tensor mse(Tensor prediction, Tensor target) {
        return prediction.sub(target).pow(2).mean();
    }

    public static Tensor crossEntropy(Tensor logits, int[] labels) {
        return logits.softmaxCrossEntropy(labels);
    }
}
