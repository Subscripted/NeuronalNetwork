package de.lorenz;

import de.lorenz.math.*;
import de.lorenz.training.MnistLoader;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static de.lorenz.training.MnistLoader.oneHot;

public class Main {
    public static void main(String[] args) {

        List<Sample> train = MnistLoader.load("data/mnist_train.csv");
        NeuralNetwork network = new NeuralNetwork(new int[]{784, 64, 10});
        int batchSize = 32;
        for (int start = 0; start < train.size(); start += batchSize) {
            List<Sample> batch = train.subList(start, Math.min(start + batchSize, train.size()));

            List<double[]> pixels = new ArrayList<>();
            List<double[]> targetList = new ArrayList<>();

            for (Sample s : batch) {
               pixels.add(s.pixels());
               targetList.add(MnistLoader.oneHot(s.label(), 10));
            }

            Matrix input = Matrix.fromColumns(pixels);
            Matrix target = Matrix.fromColumns(targetList);

            double loss = network.train(input, target, 7.2);

            if (start % 3200 == 0) {
                System.out.println("Bild " + start + ": loss = " + loss);
            }
        }

        List<Sample> test = MnistLoader.load("data/mnist_test.csv");

        int correct = 0;
        int batchSizeTest = 1000;

        for (int start = 0; start < test.size(); start += batchSizeTest) {
            List<Sample> batch = test.subList(start, Math.min(start + batchSizeTest, test.size()));
            List<double[]> pixels = new ArrayList<>();
            for (Sample s : batch) {
                pixels.add(s.pixels());
            }
            Matrix input = Matrix.fromColumns(pixels);
            Matrix result = network.forward(input);
            int[] predictions = result.argmaxColumns();

            for (int i = 0; i < predictions.length; i++) {
                if (predictions[i] == batch.get(i).label()){
                    correct++;
                }
            }
        }
        System.out.printf("Trefferquote: %.2f %%%n", correct * 100.0 / test.size());
    }
}