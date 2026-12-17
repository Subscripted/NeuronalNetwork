package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;

import java.util.*;

public abstract class Module {
    public abstract Tensor forward(Tensor input);

    public Map<String, Tensor> namedParameters() {
        return new LinkedHashMap<>();
    }

    public List<Tensor> parameters() {
        return new ArrayList<>(namedParameters().values());
    }

    public void zeroGradient() {
        for (Tensor tensor : parameters()) {
            tensor.zeroGradient();
        }
    }
}
