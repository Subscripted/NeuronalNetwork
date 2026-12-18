package de.lorenz.nn.viz;

import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.optim.Optimizer;
import de.lorenz.nn.tensor.Tensor;

import java.util.function.Function;

/** Was trainiert wird: Modell, Optimizer und woher die Daten kommen. */
public interface Scenario {

    String name();

    /** Wird einmal im Trainer-Thread aufgerufen, bevor es losgeht (z. B. Daten laden). */
    default void prepare() {
    }

    Sequential model();

    Optimizer optimizer();

    /** Liefert den nächsten Batch. */
    Step nextStep();

    /**
     * Ein einzelnes Beispiel als Step, für „Bild festhalten“.
     * label wird bei MNIST benutzt, target bei XOR.
     */
    Step single(float[] input, int label, float[] target);

    /** Wie viele Schritte eine Epoche hat. Erst nach prepare() gültig. */
    int stepsPerEpoch();

    /** Nach wie vielen Epochen standardmäßig angehalten wird. */
    int defaultEpochs();

    /** Genauigkeit in Prozent auf Daten, mit denen nicht trainiert wird (bei XOR: die 4 Beispiele). */
    double evaluate();

    /**
     * Ein Batch: die Eingabe und eine Funktion, die aus der Netzausgabe den Loss macht.
     * labels bzw. targets sind nur zum Anzeigen da.
     */
    record Step(Tensor input, Function<Tensor, Tensor> lossFunction, int[] labels, float[] targets) {
    }
}
