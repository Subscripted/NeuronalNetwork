package de.lorenz.nn.optim;

import de.lorenz.nn.tensor.Tensor;

import java.util.List;

public abstract class Optimizer {
    protected final List<Tensor> params;

    public Optimizer(List<Tensor> params) {
        this.params = List.copyOf(params);
    }

    public void zeroGradient(){
        for(Tensor tensor : params){
            tensor.zeroGradient();
        }
    }

    public abstract void step();
}
