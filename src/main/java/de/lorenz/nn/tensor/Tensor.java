package de.lorenz.nn.tensor;

import com.sun.source.tree.ReturnTree;
import de.lorenz.math.Matrix;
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
    private Runnable backwardStep = () -> {
    };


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
            topo.get(i).backwardStep.run();
        }
    }

    public void zeorGradient() {
        Arrays.fill(gradient, 0f);
    }

    public void checkSameShape(Tensor t) {
        if (!(Arrays.equals(this.shape, t.shape))) {
            throw new IllegalArgumentException("Shapes passen nicht: " + Arrays.toString(shape) + " und " + Arrays.toString(t.shape));
        }
    }

    public Tensor add(Tensor t) {
        checkSameShape(t);
        float[] result = new float[size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = this.data[i] + t.data[i];
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this, t);

        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += out.gradient[i];
                t.gradient[i] += out.gradient[i];
            }
        };
        return out;
    }

    public Tensor mul(Tensor t) {
        checkSameShape(t);
        float[] result = new float[size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = this.data[i] * t.data[i];
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this, t);

        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += t.data[i] * out.gradient[i];
                t.gradient[i] += data[i] * out.gradient[i];
            }
        };
        return out;
    }

    public Tensor sum() {
        float total = 0;
        for (int i = 0; i < size(); i++) {
            total += data[i];
        }
        Tensor out = new Tensor(new float[]{total}, 1, 1);
        out.parents = List.of(this);
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                this.gradient[i] += out.gradient[0];
            }
        };
        return out;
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

        out.backwardStep = () -> {
            for (int row = 0; row < rows(); row++) {
                for (int col = 0; col < n; col++) {
                    gradient[row * n + col] += out.gradient[row * n + col];
                    bias.gradient[col] += out.gradient[row * n + col];
                }
            }
        };
        return out;
    }

    public Tensor pow(float n) {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = (float) Math.pow(data[i], n);
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += n * (float) Math.pow(data[i], n - 1) * out.gradient[i];
            }
        };
        return out;
    }

    public Tensor exp() {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = (float) Math.exp(data[i]);
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += out.data[i] * out.gradient[i];
            }
        };
        return out;
    }

    public Tensor log() {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = (float) Math.log(data[i]);
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += out.gradient[i] / data[i];
            }
        };
        return out;
    }

    public Tensor relu() {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = Math.max(0f, data[i]);
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += (data[i] > 0 ? 1f : 0f) * out.gradient[i];
            }
        };
        return out;
    }

    public Tensor sigmoid() {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = 1f / (1f + (float) Math.exp(-data[i]));
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += out.data[i] * (1f - out.data[i]) * out.gradient[i];
            }
        };
        return out;
    }

    public Tensor tanh() {
        // Vorwärts
        float[] result = new float[size()];
        for (int i = 0; i < size(); i++) {
            result[i] = (float) Math.tanh(data[i]);
        }
        Tensor out = new Tensor(result, shape);
        out.parents = List.of(this);

        // Rückwärts
        out.backwardStep = () -> {
            for (int i = 0; i < size(); i++) {
                gradient[i] += (1f - out.data[i] * out.data[i]) * out.gradient[i];
            }
        };
        return out;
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
}
