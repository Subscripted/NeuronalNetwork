package de.lorenz.nn.backend;

import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.annotations.Parallel;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

import java.util.HashMap;
import java.util.Map;

public class GpuBackend implements Backend {

    // ---------- Kernels: laufen auf der GPU, kennen nur FloatArray ----------

    /** out = a · b   – ein GPU-Thread pro Ergebnisfeld (i, j) */
    static void matmulKernel(FloatArray a, FloatArray b, FloatArray out, int m, int k, int n) {
        for (@Parallel int i = 0; i < m; i++) {
            for (@Parallel int j = 0; j < n; j++) {
                float sum = 0;
                for (int p = 0; p < k; p++) {
                    sum += a.get(i * k + p) * b.get(p * n + j);
                }
                out.set(i * n + j, sum);
            }
        }
    }

    /** gradA += gradOut · bᵀ   – ein GPU-Thread pro Feld (i, p) von gradA */
    static void gradAKernel(FloatArray gradOut, FloatArray b, FloatArray gradA, int m, int k, int n) {
        for (@Parallel int i = 0; i < m; i++) {
            for (@Parallel int p = 0; p < k; p++) {
                float sum = 0;
                for (int j = 0; j < n; j++) {
                    sum += gradOut.get(i * n + j) * b.get(p * n + j);
                }
                gradA.set(i * k + p, gradA.get(i * k + p) + sum);
            }
        }
    }

    /** gradB += aᵀ · gradOut   – ein GPU-Thread pro Feld (p, j) von gradB */
    static void gradBKernel(FloatArray a, FloatArray gradOut, FloatArray gradB, int m, int k, int n) {
        for (@Parallel int p = 0; p < k; p++) {
            for (@Parallel int j = 0; j < n; j++) {
                float sum = 0;
                for (int i = 0; i < m; i++) {
                    sum += a.get(i * k + p) * gradOut.get(i * n + j);
                }
                gradB.set(p * n + j, gradB.get(p * n + j) + sum);
            }
        }
    }

    // ---------- Job: GPU-Arrays + fertiger Plan für eine Größe ----------

    private static class Job {
        final FloatArray x;      // erste Eingabe
        final FloatArray y;      // zweite Eingabe
        final FloatArray result; // Ausgabe (bei den Gradienten: wird aufaddiert)
        TornadoExecutionPlan plan;

        Job(int xSize, int ySize, int resultSize) {
            x = new FloatArray(xSize);
            y = new FloatArray(ySize);
            result = new FloatArray(resultSize);
        }
    }

    private final Map<String, Job> jobs = new HashMap<>();

    // ---------- Interface-Methoden: bekommen float[], übersetzen für die GPU ----------

    @Override
    public synchronized void matmul(float[] a, float[] b, float[] out, int m, int k, int n) {
        Job job = jobs.computeIfAbsent("matmul " + m + "x" + k + "x" + n, key -> {
            Job j = new Job(m * k, k * n, m * n);
            TaskGraph graph = new TaskGraph(key.replace(' ', '_'))
                    .transferToDevice(DataTransferMode.EVERY_EXECUTION, j.x, j.y)
                    .task("t", GpuBackend::matmulKernel, j.x, j.y, j.result, m, k, n)
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, j.result);
            j.plan = new TornadoExecutionPlan(graph.snapshot());
            return j;
        });

        copyIn(a, job.x);          // float[] -> FloatArray
        copyIn(b, job.y);
        job.plan.execute();        // auf der GPU rechnen
        copyOut(job.result, out);  // FloatArray -> float[]
    }

    @Override
    public synchronized void matmulGradA(float[] gradOut, float[] b, float[] gradA, int m, int k, int n) {
        Job job = jobs.computeIfAbsent("gradA " + m + "x" + k + "x" + n, key -> {
            Job j = new Job(m * n, k * n, m * k);
            TaskGraph graph = new TaskGraph(key.replace(' ', '_'))
                    // result muss mit zur GPU: der Kernel addiert auf den alten Gradienten auf
                    .transferToDevice(DataTransferMode.EVERY_EXECUTION, j.x, j.y, j.result)
                    .task("t", GpuBackend::gradAKernel, j.x, j.y, j.result, m, k, n)
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, j.result);
            j.plan = new TornadoExecutionPlan(graph.snapshot());
            return j;
        });

        copyIn(gradOut, job.x);
        copyIn(b, job.y);
        copyIn(gradA, job.result);   // alter Gradient, damit += stimmt
        job.plan.execute();
        copyOut(job.result, gradA);
    }

    @Override
    public synchronized void matmulGradB(float[] a, float[] gradOut, float[] gradB, int m, int k, int n) {
        Job job = jobs.computeIfAbsent("gradB " + m + "x" + k + "x" + n, key -> {
            Job j = new Job(m * k, m * n, k * n);
            TaskGraph graph = new TaskGraph(key.replace(' ', '_'))
                    .transferToDevice(DataTransferMode.EVERY_EXECUTION, j.x, j.y, j.result)
                    .task("t", GpuBackend::gradBKernel, j.x, j.y, j.result, m, k, n)
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, j.result);
            j.plan = new TornadoExecutionPlan(graph.snapshot());
            return j;
        });

        copyIn(a, job.x);
        copyIn(gradOut, job.y);
        copyIn(gradB, job.result);   // alter Gradient, damit += stimmt
        job.plan.execute();
        copyOut(job.result, gradB);
    }

    // ---------- Kopierhilfen ----------

    private static void copyIn(float[] source, FloatArray target) {
        for (int i = 0; i < source.length; i++) {
            target.set(i, source[i]);
        }
    }

    private static void copyOut(FloatArray source, float[] target) {
        for (int i = 0; i < target.length; i++) {
            target[i] = source.get(i);
        }
    }
}
