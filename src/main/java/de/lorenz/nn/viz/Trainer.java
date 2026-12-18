package de.lorenz.nn.viz;

import de.lorenz.nn.module.Module;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.tensor.Tensor;

import javax.swing.SwingUtilities;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/**
 * Trainiert in einem eigenen Thread und schickt nach jedem Schritt einen Snapshot an die Oberfläche.
 * Startet pausiert. Steuerung: play(), pause(), step().
 */
public class Trainer implements Runnable {

    /** Bei Dauer 0 höchstens so viele Snapshots pro Sekunde, sonst kommt Swing nicht hinterher. */
    private static final long MIN_SNAPSHOT_GAP_MS = 33;

    private final Scenario scenario;
    private final Consumer<Snapshot> snapshotListener;
    private final Consumer<String> statusListener;
    private final Consumer<EpochResult> epochListener;
    private final List<String> layerNames = new ArrayList<>();

    private Thread thread;
    private volatile boolean running = true;
    private volatile int delayMs;
    private volatile int maxEpochs;          // 0 = endlos
    private volatile Scenario.Step focus;    // festgehaltenes Beispiel, oder null

    private boolean paused = true;
    private int stepsAllowed = 0;

    private int step = 0;
    private int epoch = 1;
    private int stepInEpoch = 0;
    private float[] pendingLosses = new float[64];
    private int pendingCount = 0;
    private long lastSnapshotTime = 0;

    /** Ergebnis am Ende einer Epoche. finished = das eingestellte Epochen-Limit ist erreicht, Training pausiert. */
    public record EpochResult(int epoch, double accuracy, boolean finished) {
    }

    public Trainer(Scenario scenario, Consumer<Snapshot> snapshotListener, Consumer<String> statusListener,
                   Consumer<EpochResult> epochListener) {
        this.scenario = scenario;
        this.snapshotListener = snapshotListener;
        this.statusListener = statusListener;
        this.epochListener = epochListener;
    }

    public void start() {
        thread = new Thread(this, "trainer");
        thread.setDaemon(true);   // beendet sich mit dem Fenster
        thread.start();
    }

    public void stop() {
        running = false;
        if (thread != null) {
            thread.interrupt();
        }
    }

    public synchronized void play() {
        paused = false;
        notifyAll();
    }

    public synchronized void pause() {
        paused = true;
    }

    public synchronized void step() {
        stepsAllowed++;
        notifyAll();
    }

    public synchronized boolean isPaused() {
        return paused;
    }

    public int getMaxEpochs() {
        return maxEpochs;
    }

    /**
     * Immer dasselbe Beispiel anzeigen statt des aktuellen Batches. Trainiert wird weiter ganz normal.
     * null = wieder den Batch anzeigen.
     */
    public void setFocus(Scenario.Step focus) {
        this.focus = focus;
    }

    /** Nach so vielen Epochen pausieren. 0 = endlos. */
    public void setMaxEpochs(int maxEpochs) {
        this.maxEpochs = maxEpochs;
    }

    /** Wartezeit nach jedem Schritt im Play-Modus, damit die Animation Zeit hat. */
    public void setDelayMs(int delayMs) {
        this.delayMs = delayMs;
    }

    @Override
    public void run() {
        try {
            status("Bereite " + scenario.name() + " vor …");
            scenario.prepare();

            layerNames.add("Eingabe");
            for (Module module : scenario.model().modules()) {
                layerNames.add(module.getClass().getSimpleName());
            }
            status("Bereit – drück auf Play oder Schritt");

            while (running) {
                boolean manual = waitIfPaused();
                trainStep(manual);
                if (!manual && delayMs > 0) {
                    Thread.sleep(delayMs);
                }
            }
        } catch (InterruptedException e) {
            // stop() wurde aufgerufen
        } catch (Exception e) {
            status("Fehler: " + e);
            e.printStackTrace();
        }
    }

    /** Wartet, solange pausiert ist. Gibt true zurück, wenn ein einzelner Schritt angefordert wurde. */
    private synchronized boolean waitIfPaused() throws InterruptedException {
        while (paused && stepsAllowed == 0) {
            wait();
        }
        if (stepsAllowed > 0) {
            stepsAllowed--;
            return true;
        }
        return false;
    }

    private void trainStep(boolean manual) {
        Sequential model = scenario.model();
        Scenario.Step data = scenario.nextStep();

        long now = System.currentTimeMillis();
        boolean lastStepOfEpoch = stepInEpoch + 1 == scenario.stepsPerEpoch();
        boolean wantSnapshot = manual || delayMs > 0 || lastStepOfEpoch
                || now - lastSnapshotTime >= MIN_SNAPSHOT_GAP_MS;

        // Festgehaltenes Beispiel: zuerst mit den aktuellen Gewichten durchrechnen.
        // Sein backward() landet auch in den Gradienten der Gewichte, aber zeroGradient() weiter unten
        // löscht das wieder, bevor trainiert wird – das Training bleibt also unberührt.
        Scenario.Step shownData = data;
        List<Tensor> shownTrace = null;
        Scenario.Step focusStep = focus;
        if (wantSnapshot && focusStep != null) {
            Tensor focusInput = new Tensor(focusStep.input().getData(), focusStep.input().getShape());
            shownTrace = model.forwardWithTrace(focusInput);
            focusStep.lossFunction().apply(shownTrace.get(shownTrace.size() - 1)).backward();
            shownData = focusStep;
        }

        // Eingabe kopieren, damit ihr Gradient bei jedem Schritt frisch bei 0 anfängt
        Tensor input = new Tensor(data.input().getData(), data.input().getShape());

        List<Tensor> trace = model.forwardWithTrace(input);
        Tensor loss = data.lossFunction().apply(trace.get(trace.size() - 1));

        scenario.optimizer().zeroGradient();
        loss.backward();

        step++;
        addLoss(loss.item());

        if (wantSnapshot) {
            // WICHTIG: vor optimizer.step(), sonst passen Gewichte und Gradienten nicht mehr zusammen
            Snapshot snapshot = buildSnapshot(shownTrace != null ? shownTrace : trace, loss.item(), shownData);
            lastSnapshotTime = now;
            SwingUtilities.invokeLater(() -> snapshotListener.accept(snapshot));
        }

        scenario.optimizer().step();

        stepInEpoch++;
        if (stepInEpoch == scenario.stepsPerEpoch()) {
            finishEpoch();
        }
    }

    private void finishEpoch() {
        status("Epoche " + epoch + " fertig – teste …");
        double accuracy = scenario.evaluate();
        boolean finished = maxEpochs > 0 && epoch == maxEpochs;
        if (finished) {
            pause();
        }
        EpochResult result = new EpochResult(epoch, accuracy, finished);
        SwingUtilities.invokeLater(() -> epochListener.accept(result));
        epoch++;
        stepInEpoch = 0;
    }

    private Snapshot buildSnapshot(List<Tensor> trace, float loss, Scenario.Step data) {
        List<float[]> values = new ArrayList<>();
        List<float[]> gradients = new ArrayList<>();
        List<int[]> shapes = new ArrayList<>();
        for (Tensor t : trace) {
            values.add(t.getData());          // getData/getGradient liefern schon Kopien
            gradients.add(t.getGradient());
            shapes.add(t.getShape());
        }

        Map<String, float[]> weights = new LinkedHashMap<>();
        Map<String, float[]> weightGradients = new LinkedHashMap<>();
        Map<String, int[]> weightShapes = new LinkedHashMap<>();
        scenario.model().namedParameters().forEach((name, tensor) -> {
            weights.put(name, tensor.getData());
            weightGradients.put(name, tensor.getGradient());
            weightShapes.put(name, tensor.getShape());
        });

        float[] losses = Arrays.copyOf(pendingLosses, pendingCount);
        pendingCount = 0;

        return new Snapshot(step, epoch, stepInEpoch + 1, scenario.stepsPerEpoch(), loss, losses, List.copyOf(layerNames),
                values, gradients, shapes, weights, weightGradients, weightShapes,
                data.labels(), data.targets());
    }

    private void addLoss(float value) {
        if (pendingCount == pendingLosses.length) {
            pendingLosses = Arrays.copyOf(pendingLosses, pendingLosses.length * 2);
        }
        pendingLosses[pendingCount++] = value;
    }

    private void status(String text) {
        SwingUtilities.invokeLater(() -> statusListener.accept(text));
    }
}
