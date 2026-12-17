package de.lorenz.old.math;


public class Sigmoid implements Activation {
    @Override
    public double apply(double x) {
        return 1 / (1 + Math.exp(-x));
    }

    @Override
    public double derivative(double y) {
        return y * (1 - y);
    }
}
