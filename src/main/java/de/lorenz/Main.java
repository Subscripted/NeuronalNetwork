package de.lorenz;

import de.lorenz.nn.io.SafeTensors;
import de.lorenz.nn.loss.Loss;
import de.lorenz.nn.module.Linear;
import de.lorenz.nn.module.Sequential;
import de.lorenz.nn.module.Sigmoid;
import de.lorenz.nn.module.Tanh;
import de.lorenz.nn.tensor.Tensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;


public class Main {
    public static void main(String[] args) throws IOException {
        // 1. Bekanntes Beispiel
        Tensor logits = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}});
        Tensor loss = Loss.crossEntropy(logits, new int[]{0});
        loss.backward();
        System.out.println("Loss: " + loss.item() + "  (erwartet ca. 0.417)");
        System.out.println("Grad: " + Arrays.toString(logits.getGradient()) + "  (erwartet ca. [-0.341, 0.242, 0.099])");

// 2. Softmax ergibt Wahrscheinlichkeiten mit Summe 1
        Tensor p = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}, {0f, 0f, 0f}}).softmax();
        System.out.println("Softmax: " + Arrays.toString(p.getData()));
// erwartet ca. [0.659, 0.242, 0.099, 0.333, 0.333, 0.333]

// 3. Stabil bei riesigen Logits
        Tensor big = Tensor.of(new float[][]{{1000f, 999f, 998f}});
        System.out.println("Großer Loss: " + Loss.crossEntropy(big, new int[]{0}).item() + "  (erwartet ca. 0.408, nicht NaN)");

// 4. Mehrere Zeilen: Durchschnitt
        Tensor two = Tensor.of(new float[][]{{2.0f, 1.0f, 0.1f}, {2.0f, 1.0f, 0.1f}});
        System.out.println("Zwei Zeilen: " + Loss.crossEntropy(two, new int[]{0, 0}).item() + "  (erwartet ca. 0.417, gleich wie eine Zeile)");
    }
}