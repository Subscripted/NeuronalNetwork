package de.lorenz;

import de.lorenz.math.autograd.Value;
import de.lorenz.nn.tensor.Tensor;

import java.util.Arrays;


public class Main {
    public static void main(String[] args) {
        Tensor t = Tensor.of(new float[][]{{0, 1, -2}});

        Tensor e = Tensor.of(new float[][]{{0, 1, -2}});
        e.sigmoid().sum().backward();
        System.out.println("sigmoid: " + Arrays.toString(e.getGradient()) + "  (erwartet ca. [0.25, 0.197, 0.105])");

        Tensor f = Tensor.of(new float[][]{{0, 1, -2}});
        f.tanh().sum().backward();
        System.out.println("tanh: " + Arrays.toString(f.getGradient()) + "  (erwartet ca. [1.0, 0.42, 0.071])");

        Tensor g = Tensor.of(new float[][]{{0, 1, -2}});
        g.relu().sum().backward();
        System.out.println("relu: " + Arrays.toString(g.getGradient()) + "  (erwartet [0, 1, 0])");

        Tensor h = Tensor.of(new float[][]{{0, 1, 2}});
        h.exp().sum().backward();
        System.out.println("exp: " + Arrays.toString(h.getGradient()) + "  (erwartet ca. [1.0, 2.718, 7.389])");

        Tensor k = Tensor.of(new float[][]{{1, 2, 4}});
        k.log().sum().backward();
        System.out.println("log: " + Arrays.toString(k.getGradient()) + "  (erwartet [1.0, 0.5, 0.25])");

        Tensor m = Tensor.of(new float[][]{{1, 2, 3}});
        m.pow(2).sum().backward();
        System.out.println("pow: " + Arrays.toString(m.getGradient()) + "  (erwartet [2, 4, 6])");
    }
}