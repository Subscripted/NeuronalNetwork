package de.lorenz.nn.viz;

import de.lorenz.nn.data.Batch;
import de.lorenz.nn.data.DataLoader;
import de.lorenz.nn.loss.Loss;
import de.lorenz.nn.module.Linear;
import de.lorenz.nn.module.ReLU;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.optim.Adam;
import de.lorenz.nn.optim.Optimizer;
import de.lorenz.old.math.Sample;
import de.lorenz.old.math.training.MnistLoader;

import java.util.Iterator;
import java.util.List;

/** MNIST: 784 Pixel -> 128 versteckte Neuronen -> 10 Ziffern. */
public class MnistScenario implements Scenario {

    private static final String TRAIN_PATH = "data/mnist_train.csv";
    private static final String TEST_PATH = "data/mnist_test.csv";
    private static final int BATCH_SIZE = 64;
    private static List<Sample> trainCache;     // wird nur einmal geladen, auch beim Neustart
    private static List<Sample> testCache;

    private final Sequential model = new Sequential(
            new Linear(784, 128),
            new ReLU(),
            new Linear(128, 10)
    );
    private final Optimizer optimizer = new Adam(model.parameters(), 0.001f);

    private DataLoader loader;
    private DataLoader testLoader;
    private Iterator<Batch> batches;

    @Override
    public String name() {
        return "MNIST (784-128-10)";
    }

    @Override
    public void prepare() {
        synchronized (MnistScenario.class) {
            if (trainCache == null) {
                trainCache = MnistLoader.load(TRAIN_PATH);
                testCache = MnistLoader.load(TEST_PATH);
            }
        }
        loader = new DataLoader(trainCache, BATCH_SIZE, true);
        testLoader = new DataLoader(testCache, 1000, false);
        batches = loader.batches().iterator();
    }

    @Override
    public Sequential model() {
        return model;
    }

    @Override
    public Optimizer optimizer() {
        return optimizer;
    }

    @Override
    public int stepsPerEpoch() {
        return (trainCache.size() + BATCH_SIZE - 1) / BATCH_SIZE;   // 60000 / 64 aufgerundet = 938
    }

    @Override
    public int defaultEpochs() {
        return 5;
    }

    /** Genauigkeit auf den 10000 Testbildern, wie in Main. */
    @Override
    public double evaluate() {
        int correct = 0;
        for (Batch batch : testLoader.batches()) {
            int[] predictions = model.forward(batch.inputs()).argmaxRows();
            for (int i = 0; i < predictions.length; i++) {
                if (predictions[i] == batch.labels()[i]) {
                    correct++;
                }
            }
        }
        return correct * 100.0 / testCache.size();
    }

    @Override
    public Step single(float[] input, int label, float[] target) {
        int[] labels = {label};
        return new Step(new de.lorenz.nn.tensor.Tensor(input, 1, input.length),
                output -> Loss.crossEntropy(output, labels), labels, null);
    }

    @Override
    public Step nextStep() {
        if (!batches.hasNext()) {
            batches = loader.batches().iterator();   // neue Epoche, neu gemischt
        }
        Batch batch = batches.next();
        int[] labels = batch.labels();
        return new Step(batch.inputs(), output -> Loss.crossEntropy(output, labels), labels, null);
    }
}
