package de.lorenz;

import de.lorenz.nn.data.Batch;
import de.lorenz.nn.data.DataLoader;
import de.lorenz.nn.io.SafeTensors;
import de.lorenz.nn.loss.Loss;
import de.lorenz.nn.module.*;
import de.lorenz.nn.optim.Adam;
import de.lorenz.nn.optim.Optimizer;
import de.lorenz.nn.optim.SGD;
import de.lorenz.nn.tensor.Tensor;
import de.lorenz.nn.util.Profiler;
import de.lorenz.nn.viz.VizApp;
import de.lorenz.old.math.Sample;
import de.lorenz.old.math.training.MnistLoader;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;


public class Main {
    public static void main(String[] args) throws IOException {
        // Öffnet das Fenster mit der Visualisierung.
        // Für das Training in der Konsole stattdessen trainMnistInConsole() aufrufen.
        VizApp.main(args);
    }

    /** Das bisherige Training: 5 Epochen MNIST mit Profiler-Ausgabe, speichert das Modell am Ende. */
    private static void trainMnistInConsole() throws IOException {
        List<Sample> train = MnistLoader.load("data/mnist_train.csv");
        List<Sample> test  = MnistLoader.load("data/mnist_test.csv");

        DataLoader trainLoader = new DataLoader(train, 64, true);
        DataLoader testLoader  = new DataLoader(test, 1000, false);

        Sequential model = new Sequential(
                new Linear(784, 128),
                new ReLU(),
                new Linear(128, 10)          // keine Aktivierung am Ende, Softmax steckt im Loss
        );
        Optimizer optimizer = new Adam(model.parameters(), 0.001f);

        for (int epoch = 1; epoch <= 5; epoch++) {
            long startTime = System.currentTimeMillis();
            float totalLoss = 0;
            int batchCount = 0;

            // Training
            for (Batch batch : trainLoader.batches()) {
                Tensor loss = Loss.crossEntropy(model.forward(batch.inputs()), batch.labels());
                optimizer.zeroGradient();
                loss.backward();
                optimizer.step();

                totalLoss += loss.item();
                batchCount++;
            }

            // Auswertung auf den Testdaten
            int correct = 0;
            for (Batch batch : testLoader.batches()) {
                int[] predictions = model.forward(batch.inputs()).argmaxRows();
                for (int i = 0; i < predictions.length; i++) {
                    if (predictions[i] == batch.labels()[i]) correct++;
                }
            }

            long seconds = (System.currentTimeMillis() - startTime) / 1000;
            System.out.printf("Epoche %d: Loss %.4f – Test %.2f %% – %d s%n",
                    epoch, totalLoss / batchCount, correct * 100.0 / test.size(), seconds);
            Profiler.print();
            Profiler.reset();
        }

        SafeTensors.save(model, Path.of("models/mnist.safetensors"));
    }
}