package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;

public class ReLU extends Module {
    @Override
    public Tensor forward(Tensor input) {
        return input.relu();
    }
}
