package de.lorenz.nn.viz;

import de.lorenz.nn.loss.Loss;
import de.lorenz.nn.module.Linear;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.module.Sigmoid;
import de.lorenz.nn.module.Tanh;
import de.lorenz.nn.optim.Adam;
import de.lorenz.nn.optim.Optimizer;
import de.lorenz.nn.tensor.Tensor;

/** XOR: 2 Eingaben, 4 versteckte Neuronen, 1 Ausgabe. Klein genug, um jedes Gewicht zu sehen. */
public class XorScenario implements Scenario {

    private static final float[][] INPUTS = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    private static final float[][] TARGETS = {{0}, {1}, {1}, {0}};

    private final Sequential model = new Sequential(
            new Linear(2, 4),
            new Tanh(),
            new Linear(4, 1),
            new Sigmoid()
    );
    private final Optimizer optimizer = new Adam(model.parameters(), 0.05f);

    @Override
    public String name() {
        return "XOR (2-4-1)";
    }

    @Override
    public Sequential model() {
        return model;
    }

    @Override
    public Optimizer optimizer() {
        return optimizer;
    }

    /** XOR hat nur 4 Beispiele, darum zählen hier 100 Schritte als eine Epoche. */
    @Override
    public int stepsPerEpoch() {
        return 100;
    }

    @Override
    public int defaultEpochs() {
        return 20;
    }

    /** Wie viele der 4 Beispiele auf die richtige Seite von 0,5 fallen. */
    @Override
    public double evaluate() {
        float[] predictions = model.forward(Tensor.of(INPUTS)).getData();
        int correct = 0;
        for (int i = 0; i < predictions.length; i++) {
            if ((predictions[i] >= 0.5f) == (TARGETS[i][0] >= 0.5f)) {
                correct++;
            }
        }
        return correct * 100.0 / predictions.length;
    }

    @Override
    public Step single(float[] input, int label, float[] target) {
        Tensor targetTensor = new Tensor(target, 1, target.length);
        return new Step(new Tensor(input, 1, input.length), output -> Loss.mse(output, targetTensor), null, target);
    }

    @Override
    public Step nextStep() {
        // jedes Mal neue Tensoren, sonst sammeln sich Gradienten in Eingabe und Ziel über die Schritte an
        Tensor input = Tensor.of(INPUTS);
        Tensor target = Tensor.of(TARGETS);
        return new Step(input, output -> Loss.mse(output, target), null, target.getData());
    }
}
