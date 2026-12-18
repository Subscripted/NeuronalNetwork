package de.lorenz.nn.tensor;

import de.lorenz.nn.backend.Backend;
import de.lorenz.nn.backend.CpuBackend;
import de.lorenz.nn.backend.GpuBackend;
import de.lorenz.nn.util.Profiler;
import lombok.AccessLevel;
import lombok.experimental.FieldDefaults;

import java.util.*;
import java.util.concurrent.ThreadLocalRandom;

@FieldDefaults(level = AccessLevel.PRIVATE)
public class Tensor {

    float[] data;
    float[] gradient;
    final int[] shape;
    List<Tensor> parents = List.of();
    String op = "";
    private Runnable backwardStep = () -> {
    };
    private static Backend backend = new CpuBackend();


    public Tensor(float[] data, int... shape) {
        int expected = 1;
        for (int dim : shape) {
            if (dim <= 0) {
                throw new IllegalArgumentException("Dimensionen müssen positiv sein: " + Arrays.toString(shape));
            }
            expected *= dim;
        }
        if (data.length != expected) {
            throw new IllegalArgumentException("Shape " + Arrays.toString(shape) + " erwartet " + expected + " Werte, bekommen: " + data.length);
        }

        this.data = data.clone();
        this.shape = shape.clone();
        this.gradient = new float[data.length];
    }

    public int rows() {
        if (shape.length != 2) {
            throw new IndexOutOfBoundsException("Kein 2D Tensor");
        }
        return shape[0];
    }

    public int columns() {
        if (shape.length != 2) {
            throw new IndexOutOfBoundsException("Kein 2D Tensor");
        }
        return shape[1];
    }

    public int size() {
        return data.length;
    }

    public float get(int row, int column) {
        if (row < 0 || row >= rows() || column < 0 || column >= columns()) {
            throw new IndexOutOfBoundsException("Index (" + row + ", " + column + ") liegt außerhalb von " + Arrays.toString(shape));
        }
        return data[row * columns() + column];
    }

    public static Tensor zeros(int... shape) {
        return new Tensor(new float[product(shape)], shape);
    }

    public static Tensor rand(float min, float max, int... shape) {
        float[] result = new float[product(shape)];
        for (int i = 0; i < result.length; i++) {
            result[i] = ThreadLocalRandom.current().nextFloat(min, max);
        }
        return new Tensor(result, shape);
    }

    public static Tensor of(float[][] values) {
        if (values.length == 0 || values[0].length == 0) {
            throw new IllegalArgumentException("Tensor darf nicht leer sein");
        }
        int rows = values.length;
        int columns = values[0].length;

        float[] result = new float[rows * columns];
        for (int r = 0; r < rows; r++) {
            if (values[r].length != columns) {
                throw new IllegalArgumentException(
                        "Zeile " + r + " hat " + values[r].length + " Werte statt " + columns);
            }
            for (int c = 0; c < columns; c++) {
                result[r * columns + c] = values[r][c];
            }
        }
        return new Tensor(result, rows, columns);
    }

    private static int product(int[] shape) {
        int result = 1;
        for (int dim : shape) {
            if (dim <= 0) {
                throw new IllegalArgumentException("Dimensionen müssen positiv sein: " + Arrays.toString(shape));
            }
            result *= dim;
        }
        return result;
    }

    private static void buildTopo(Tensor v, List<Tensor> topo, Set<Tensor> visited) {
        if (visited.contains(v)) return;

        visited.add(v);
        for (Tensor parent : v.parents) {
            buildTopo(parent, topo, visited);
        }
        topo.add(v);
    }


    public void backward() {
        List<Tensor> topo = new ArrayList<>();
        Set<Tensor> visited = Collections.newSetFromMap(new IdentityHashMap<>());

        buildTopo(this, topo, visited);

        Arrays.fill(gradient, 1f);

        for (int i = topo.size() - 1; i >= 0; i--) {
            Tensor node = topo.get(i);
            if (node.op.isEmpty()) {
                node.backwardStep.run();
            } else {
                Profiler.time(node.op + ".backward", node.backwardStep);
            }
        }
    }

    public void zeroGradient() {
        Arrays.fill(gradient, 0f);
    }

    public void checkSameShape(Tensor t) {
        if (!(Arrays.equals(this.shape, t.shape))) {
            throw new IllegalArgumentException("Shapes passen nicht: " + Arrays.toString(shape) + " und " + Arrays.toString(t.shape));
        }
    }

    public Tensor add(Tensor t) {
        return Profiler.time("add", () -> {
            checkSameShape(t);
            float[] result = new float[size()];
            for (int i = 0; i < result.length; i++) {
                result[i] = this.data[i] + t.data[i];
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this, t);
            out.op = "add";

            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += out.gradient[i];
                    t.gradient[i] += out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor mul(Tensor t) {
        return Profiler.time("mul", () -> {
            checkSameShape(t);
            float[] result = new float[size()];
            for (int i = 0; i < result.length; i++) {
                result[i] = this.data[i] * t.data[i];
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this, t);
            out.op = "mul";

            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += t.data[i] * out.gradient[i];
                    t.gradient[i] += data[i] * out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor sum() {
        return Profiler.time("sum", () -> {
            float total = 0;
            for (int i = 0; i < size(); i++) {
                total += data[i];
            }
            Tensor out = new Tensor(new float[]{total}, 1, 1);
            out.parents = List.of(this);
            out.op = "sum";
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    this.gradient[i] += out.gradient[0];
                }
            };
            return out;
        });
    }

    public float item() {
        if (size() != 1) {
            throw new IllegalArgumentException("item() geht nur bei Tensoren mit genau einem Wert, dieser hat Shape " + Arrays.toString(shape));
        }
        return data[0];
    }


    public Tensor add(float value) {
        float[] result = new float[size()];
        Arrays.fill(result, value);
        return add(new Tensor(result, shape));
    }

    public Tensor mul(float value) {
        float[] result = new float[size()];
        Arrays.fill(result, value);
        return mul(new Tensor(result, shape));
    }

    public Tensor neg() {
        return mul(-1f);
    }

    public Tensor sub(Tensor t) {
        return add(t.neg());
    }

    public Tensor addRow(Tensor bias) {
        return Profiler.time("addRow", () -> {
            if (bias.rows() != 1 || bias.columns() != columns()) {
                throw new IllegalArgumentException("Shapes Error");
            }
            int n = columns();

            float[] result = new float[size()];
            for (int row = 0; row < rows(); row++) {
                for (int col = 0; col < n; col++) {
                    result[row * n + col] = data[row * n + col] + bias.data[col];
                }
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this, bias);
            out.op = "addRow";

            out.backwardStep = () -> {
                for (int row = 0; row < rows(); row++) {
                    for (int col = 0; col < n; col++) {
                        gradient[row * n + col] += out.gradient[row * n + col];
                        bias.gradient[col] += out.gradient[row * n + col];
                    }
                }
            };
            return out;
        });
    }

    public Tensor pow(float n) {
        return Profiler.time("pow", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = (float) Math.pow(data[i], n);
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "pow";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += n * (float) Math.pow(data[i], n - 1) * out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor exp() {
        return Profiler.time("exp", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = (float) Math.exp(data[i]);
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "exp";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += out.data[i] * out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor log() {
        return Profiler.time("log", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = (float) Math.log(data[i]);
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "log";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += out.gradient[i] / data[i];
                }
            };
            return out;
        });
    }

    public Tensor relu() {
        return Profiler.time("relu", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = Math.max(0f, data[i]);
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "relu";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += (data[i] > 0 ? 1f : 0f) * out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor sigmoid() {
        return Profiler.time("sigmoid", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = 1f / (1f + (float) Math.exp(-data[i]));
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "sigmoid";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += out.data[i] * (1f - out.data[i]) * out.gradient[i];
                }
            };
            return out;
        });
    }

    public Tensor tanh() {
        return Profiler.time("tanh", () -> {
            // Vorwärts
            float[] result = new float[size()];
            for (int i = 0; i < size(); i++) {
                result[i] = (float) Math.tanh(data[i]);
            }
            Tensor out = new Tensor(result, shape);
            out.parents = List.of(this);
            out.op = "tanh";

            // Rückwärts
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += (1f - out.data[i] * out.data[i]) * out.gradient[i];
                }
            };
            return out;
        });
    }


    public Tensor mean() {
        return Profiler.time("mean", () -> {
            float total = 0;
            for (int i = 0; i < size(); i++) {
                total += data[i];
            }

            float avg = total / size();
            Tensor out = new Tensor(new float[]{avg}, 1, 1);
            out.parents = List.of(this);
            out.op = "mean";
            out.backwardStep = () -> {
                for (int i = 0; i < size(); i++) {
                    gradient[i] += out.gradient[0] / size();
                }
            };
            return out;
        });
    }

    public void applyGradient(float lr) {
        for (int i = 0; i < data.length; i++) {
            data[i] -= lr * gradient[i];
        }
    }


    public Tensor matmul(Tensor t) {
        return Profiler.time("matmul", () -> {
            if (columns() != t.rows()) {
                throw new IllegalArgumentException(
                        "matmul: " + Arrays.toString(shape) + " · " + Arrays.toString(t.shape)
                                + " passt nicht, " + columns() + " ≠ " + t.rows());
            }
            int m = rows();
            int k = columns();
            int n = t.columns();
            float[] result = new float[m * n];

            backend.matmul(data, t.data, result, m, k, n);

            Tensor out = new Tensor(result, m, n);
            out.parents = List.of(this, t);
            out.op = "matmul";

            out.backwardStep = () -> {
                backend.matmulGradA(out.gradient, t.data, gradient, m, k, n);
                backend.matmulGradB(data, out.gradient, t.gradient, m, k, n);
            };
            return out;
        });
    }


    public Tensor transpose() {
        return Profiler.time("transpose", () -> {
            int r = rows();
            int c = columns();

            float[] result = new float[size()];
            for (int row = 0; row < r; row++) {
                for (int col = 0; col < c; col++) {
                    result[col * r + row] = data[row * c + col];
                }
            }
            Tensor out = new Tensor(result, c, r);
            out.parents = List.of(this);
            out.op = "transpose";

            out.backwardStep = () -> {
                for (int row = 0; row < r; row++) {
                    for (int col = 0; col < c; col++) {
                        gradient[row * c + col] += out.gradient[col * r + row];
                    }
                }
            };
            return out;
        });
    }

    public Tensor softmaxCrossEntropy(int[] labels) {
        return Profiler.time("softmaxCrossEntropy", () -> {
            if (labels.length != rows()) {
                throw new IllegalArgumentException("Länge ist nicht gleich rows");
            }
            int[] targets = labels.clone();
            int m = rows();
            int n = columns();
            float[] probs = new float[size()];
            float totalLoss = 0;

            for (int row = 0; row < m; row++) {
                if (targets[row] < 0 || targets[row] >= n) {
                    throw new IllegalArgumentException(
                            "Label " + targets[row] + " in Zeile " + row + " liegt nicht zwischen 0 und " + (n - 1));
                }
                int start = row * n;
                float max = data[start];

                for (int col = 1; col < n; col++) {
                    max = Math.max(max, data[start + col]);
                }

                float sum = 0;
                for (int col = 0; col < n; col++) {
                    probs[start + col] = (float) Math.exp(data[start + col] - max);
                    sum += probs[start + col];
                }

                for (int col = 0; col < n; col++) {
                    probs[start + col] /= sum;
                }

                totalLoss += -(float) Math.log(probs[start + targets[row]] + 1e-12f);
            }
            Tensor out = new Tensor(new float[]{totalLoss / m}, 1, 1);
            out.parents = List.of(this);
            out.op = "softmaxCrossEntropy";

            out.backwardStep = () -> {
                float g = out.gradient[0] / m;
                for (int r = 0; r < m; r++) {
                    for (int c = 0; c < n; c++) {
                        float target = (c == targets[r]) ? 1f : 0f;
                        gradient[r * n + c] += (probs[r * n + c] - target) * g;
                    }
                }
            };
            return out;
        });
    }

    public Tensor softmax() {
        return Profiler.time("softmax", () -> {
            int m = rows();
            int n = columns();

            float[] result = new float[size()];
            for (int row = 0; row < m; row++) {

                int start = row * n;
                float max = data[start];

                for (int col = 0; col < n; col++) {
                    max = Math.max(max, data[start + col]);
                }

                float sum = 0;
                for (int col = 0; col < n; col++) {
                    result[start + col] = (float) Math.exp(data[start + col] - max);
                    sum += result[start + col];
                }

                for (int col = 0; col < n; col++) {
                    result[start + col] /= sum;
                }
            }
            return new Tensor(result, shape);
        });
    }

    public void adamStep(Tensor m, Tensor v, float lr, float beta1, float beta2, float eps, int t) {
        Profiler.time("adamStep", () -> {
            checkSameShape(m);
            checkSameShape(v);

            float corr1 = 1f - (float) Math.pow(beta1, t);
            float corr2 = 1f - (float) Math.pow(beta2, t);

            for (int i = 0; i < size(); i++) {
                float g = gradient[i];

                m.data[i] = beta1 * m.data[i] + (1 - beta1) * g;
                v.data[i] = beta2 * v.data[i] + (1 - beta2) * g * g;

                float mHat = m.data[i] / corr1;
                float vHat = v.data[i] / corr2;


                data[i] -= lr * mHat / ((float) Math.sqrt(vHat) + eps);
            }
        });
    }

    public int[] argmaxRows() {
        int m = rows();
        int n = columns();
        int[] result = new int[m];

        for (int row = 0; row < m; row++) {
            int best = 0;
            for (int col = 1; col < n; col++) {
                if (data[row * n + col] > data[row * n + best]) {
                    best = col;
                }
            }
            result[row] = best;
        }
        return result;
    }

    public static void setBackend(Backend backend) {
        Tensor.backend = backend;
    }

    public void copyFrom(float[] values) {
        if (values.length != size()) {
            throw new IllegalArgumentException("Längen müssen gleich sein: " + Arrays.toString(values) + " | " + size());
        }
        System.arraycopy(values, 0, data, 0, data.length);
    }

    public float[] getData() {
        return data.clone();
    }

    public float[] getGradient() {
        return gradient.clone();
    }

    public int[] getShape() {
        return shape.clone();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("Tensor(shape=" + Arrays.toString(shape) + ") \n");
        if (shape.length < 21) {
            sb.append(", data=" + Arrays.toString(data) + "\n");
        } else {
            sb.append(", size=" + size());
        }
        return sb.toString();
    }


}
