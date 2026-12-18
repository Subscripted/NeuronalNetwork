package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ModuleTest {

    @Test
    void linearShapes() {
        Linear layer = new Linear(3, 5);
        Map<String, Tensor> params = layer.namedParameters();
        assertEquals(List.of("weight", "bias"), List.copyOf(params.keySet()));
        assertArrayEquals(new int[]{3, 5}, params.get("weight").getShape());
        assertArrayEquals(new int[]{1, 5}, params.get("bias").getShape());

        Tensor out = layer.forward(Tensor.zeros(4, 3));
        assertArrayEquals(new int[]{4, 5}, out.getShape());
    }

    @Test
    @DisplayName("Linear startet mit Bias 0 und He-Gewichten")
    void linearInitialization() {
        Linear layer = new Linear(600, 10);
        for (float b : layer.namedParameters().get("bias").getData()) {
            assertEquals(0f, b);
        }
        float limit = (float) Math.sqrt(6.0 / 600);
        for (float w : layer.namedParameters().get("weight").getData()) {
            assertTrue(Math.abs(w) <= limit, "Gewicht " + w + " größer als He-Grenze " + limit);
        }
    }

    @Test
    void linearComputesInputTimesWeightsPlusBias() {
        Linear layer = new Linear(2, 2);
        layer.namedParameters().get("weight").copyFrom(new float[]{1, 2, 3, 4});
        layer.namedParameters().get("bias").copyFrom(new float[]{10, 20});
        Tensor out = layer.forward(Tensor.of(new float[][]{{1, 1}}));
        // [1, 1] · [[1, 2], [3, 4]] = [4, 6], plus Bias = [14, 26]
        assertArrayEquals(new float[]{14, 26}, out.getData());
    }

    @Test
    void activationsHaveNoParameters() {
        assertTrue(new ReLU().parameters().isEmpty());
        assertTrue(new Sigmoid().parameters().isEmpty());
        assertTrue(new Tanh().parameters().isEmpty());
    }

    @Test
    void activationsMatchTensorOperations() {
        Tensor x = Tensor.of(new float[][]{{-1f, 0.5f, 2f}});
        assertArrayEquals(x.relu().getData(), new ReLU().forward(x).getData());
        assertArrayEquals(x.sigmoid().getData(), new Sigmoid().forward(x).getData());
        assertArrayEquals(x.tanh().getData(), new Tanh().forward(x).getData());
    }

    @Test
    void sequentialNamesAndOrder() {
        Sequential model = new Sequential(new Linear(2, 4), new Tanh(), new Linear(4, 1), new Sigmoid());
        assertEquals(List.of("0.weight", "0.bias", "2.weight", "2.bias"),
                List.copyOf(model.namedParameters().keySet()));
        assertEquals(4, model.parameters().size());
    }

    @Test
    @DisplayName("verschachteltes Sequential bekommt zwei Präfixe")
    void nestedSequentialNames() {
        Sequential inner = new Sequential(new Linear(2, 3), new ReLU());
        Sequential outer = new Sequential(new Linear(4, 2), inner);
        assertEquals(List.of("0.weight", "0.bias", "1.0.weight", "1.0.bias"),
                List.copyOf(outer.namedParameters().keySet()));
    }

    @Test
    @DisplayName("parameters() gibt dieselben Objekte zurück, keine Kopien")
    void parametersAreSameObjects() {
        Linear layer = new Linear(2, 2);
        assertSame(layer.parameters().get(0), layer.parameters().get(0));
    }

    @Test
    void sequentialForwardChainsModules() {
        Sequential model = new Sequential(new Linear(3, 4), new ReLU(), new Linear(4, 2));
        Tensor out = model.forward(Tensor.zeros(5, 3));
        assertArrayEquals(new int[]{5, 2}, out.getShape());
    }

    @Test
    void zeroGradientResetsAllParameters() {
        Sequential model = new Sequential(new Linear(2, 3), new Tanh(), new Linear(3, 1));
        model.forward(Tensor.of(new float[][]{{1, 2}})).sum().backward();
        model.zeroGradient();
        for (Tensor p : model.parameters()) {
            for (float g : p.getGradient()) assertEquals(0f, g);
        }
    }
}
