package de.lorenz.math;

import lombok.AccessLevel;
import lombok.RequiredArgsConstructor;
import lombok.experimental.FieldDefaults;

import java.util.function.DoubleUnaryOperator;

@FieldDefaults(level = AccessLevel.PRIVATE)
public class Layer {

    final int inputSize;
    final int outputSize;

    Matrix weights;
    Matrix bias;
    final Activation activation;

    Matrix lastInput;
    Matrix lastOutput;


    public Layer(int inputSize, int outputSize, Activation activation) {
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.activation = activation;


        this.weights = Matrix.random(outputSize, inputSize);
        this.bias = Matrix.random(outputSize, 1);


    }


    public Matrix forward(Matrix input) {
        if (input.getRows() != inputSize) {
            throw new IllegalArgumentException(String.format("Input size %d != input size %d", inputSize, input.getRows()));
        }
        lastInput = input;
        Matrix result = weights.multipy(input)
                .addColumnVector(bias)
                .map(activation::apply);

        lastOutput = result;
        return result;
    }

    public Matrix backward(Matrix outputError, double learningRate) {
        Matrix gradient = outputError.hadamard(lastOutput.map(activation::derivative));
        Matrix weightDelta = gradient.multipy(lastInput.transpose());
        Matrix biasDelta = gradient.sumColumns();
        Matrix inputError = weights.transpose().multipy(gradient);
        double scale = learningRate / lastInput.getCols();
        weights = weights.add(weightDelta.map(x -> x * scale));
        bias = bias.add(biasDelta.map(x -> x * scale));
        return inputError;
    }
}
