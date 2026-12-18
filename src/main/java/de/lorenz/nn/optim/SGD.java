package de.lorenz.nn.optim;

import de.lorenz.nn.tensor.Tensor;

import java.util.List;

public class SGD extends Optimizer {

    private final float lr;

    public SGD(List<Tensor> params, float lr) {
        super(params);
        this.lr = lr;
    }

    @Override
    public void step() {
        for (Tensor tensor : params) {
            tensor.applyGradient(lr);
        }
    }
}
