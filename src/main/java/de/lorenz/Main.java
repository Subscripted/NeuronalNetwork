package de.lorenz;

import de.lorenz.nn.io.SafeTensors;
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
        Tensor x = Tensor.of(new float[][]{{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        Tensor y = Tensor.of(new float[][]{{0}, {1}, {1}, {0}});

        // 1. Modell trainieren
        Sequential model = new Sequential(
                new Linear(2, 4),
                new Tanh(),
                new Linear(4, 1),
                new Sigmoid()
        );

        for (int epoch = 0; epoch < 5000; epoch++) {
            Tensor loss = model.forward(x).sub(y).pow(2).mean();
            model.zeroGradient();
            loss.backward();
            model.parameters().forEach(p -> p.applyGradient(1f));
        }

        // 2. Speichern
        Path file = Path.of("models/xor.safetensors");
        SafeTensors.save(model, file);
        System.out.println("Gespeichert: " + file.toAbsolutePath() + " (" + Files.size(file) + " Bytes)");

        // 3. Neues Modell mit zufälligen Gewichten
        Sequential loaded = new Sequential(
                new Linear(2, 4),
                new Tanh(),
                new Linear(4, 1),
                new Sigmoid()
        );
        System.out.println("Vor dem Laden:  " + Arrays.toString(loaded.forward(x).getData()));

        // 4. Laden
        SafeTensors.load(loaded, file);
        System.out.println("Nach dem Laden: " + Arrays.toString(loaded.forward(x).getData()));
        System.out.println("Original:       " + Arrays.toString(model.forward(x).getData()));

        // 5. Exakt gleich?
        boolean gleich = Arrays.equals(loaded.forward(x).getData(), model.forward(x).getData());
        System.out.println("Identisch: " + gleich + "  (erwartet true)");
    }
}