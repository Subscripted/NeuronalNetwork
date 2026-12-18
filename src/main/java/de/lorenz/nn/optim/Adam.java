package de.lorenz.nn.optim;

import de.lorenz.nn.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

public class Adam extends Optimizer {

    private final float lr, beta1, beta2, eps;
    private final List<Tensor> m;
    private final List<Tensor> v;
    private int t = 0;

    public Adam(List<Tensor> params, float lr) {
        this(params, lr, 0.9f, 0.999f, 1e-8f);
    }

    public Adam(List<Tensor> params, float lr, float beta1, float beta2, float eps) {
        super(params);
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;

        this.m = new ArrayList<>();
        this.v = new ArrayList<>();
        for (Tensor p : this.params) {
            m.add(Tensor.zeros(p.getShape()));
            v.add(Tensor.zeros(p.getShape()));
        }
    }

    @Override
    public void step() {
        t++;
        for (int i = 0; i < params.size(); i++) {
            params.get(i).adamStep(m.get(i), v.get(i), lr, beta1, beta2, eps, t);
        }
    }
}
