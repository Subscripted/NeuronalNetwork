package de.lorenz.nn.backend;

import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.annotations.Parallel;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Erster Test, ob TornadoVM die GPU findet: addiert zwei Arrays mit je 1 Million Werten auf der GPU.
 * Starten mit den VM-Optionen: --enable-native-access=ALL-UNNAMED -Dtornado.enabled.backends=metal
 */
public class GpuHello {

    /** Läuft auf der GPU: jedes i bekommt einen eigenen GPU-Thread. */
    static void add(FloatArray a, FloatArray b, FloatArray out) {
        for (@Parallel int i = 0; i < out.getSize(); i++) {
            out.set(i, a.get(i) + b.get(i));
        }
    }

    public static void main(String[] args) {
        int size = 1_000_000;
        FloatArray a = new FloatArray(size);
        FloatArray b = new FloatArray(size);
        FloatArray out = new FloatArray(size);
        for (int i = 0; i < size; i++) {
            a.set(i, i);
            b.set(i, 2 * i);
        }

        TaskGraph graph = new TaskGraph("s0")
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, a, b)
                .task("t0", GpuHello::add, a, b, out)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, out);

        TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot());
        plan.execute();

        System.out.println("out[10] = " + out.get(10) + " (erwartet 30.0)");
        System.out.println("out[999999] = " + out.get(999_999) + " (erwartet 2999997.0)");
    }
}
