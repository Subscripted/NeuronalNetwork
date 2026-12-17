package de.lorenz.old.math;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetwork {

    private List<Layer> layers;

    public NeuralNetwork(int[] layerSizes) {
        this.layers = new ArrayList<>();

        if (layerSizes.length < 2) {
            throw new IllegalArgumentException("Neural network layers must have the same length");
        }

        for (int i = 0; i < layerSizes.length - 1; i++) {
            layers.add(new Layer(layerSizes[i], layerSizes[i + 1], new Sigmoid()));
        }
    }

    public Matrix forward(Matrix input) {
        Matrix current = input;
        for (Layer layer : layers) {
            current = layer.forward(current);
        }
        return current;
    }

    public double train(Matrix input, Matrix target, double learningRate) {
        Matrix output = forward(input);
        Matrix error = target.subtract(output);

        double loss = error.map(x -> x * x).sum() / (error.getRows() * error.getCols());

        for (int i = layers.size() - 1; i >= 0; i--) {
            error = layers.get(i).backward(error, learningRate);
        }
        return loss;
    }
}
