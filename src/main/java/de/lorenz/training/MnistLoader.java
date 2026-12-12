package de.lorenz.training;

import de.lorenz.math.Sample;
import lombok.SneakyThrows;

import java.io.BufferedReader;
import java.io.FileReader;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

public class MnistLoader {

    @SneakyThrows
    public static List<Sample> load(String path) {

        List<Sample> samples = new ArrayList<>();
        try (Stream<String> lines = Files.lines(Paths.get(path))) {
            lines.forEach(l -> {
                l = l.replace("\uFEFF", "");
                if (!(l.startsWith("label")) && !(l.isBlank())) {
                    String[] splits = l.split(",");
                    int label = Integer.parseInt(splits[0]);
                    double[] pixels = new double[splits.length - 1];
                    for (int i = 0; i < pixels.length; i++) {
                        pixels[i] = Double.parseDouble(splits[i + 1]) / 255.0;
                    }
                    samples.add(new Sample(pixels, label));
                }
            });
            return samples;
        }
    }

    public static double[] oneHot(int label, int numClasses){
        double[] result = new double[numClasses];
        if (label < 0 || label >= numClasses) {
            throw new IllegalArgumentException("label must be between 0 and " + (numClasses-1));
        }
        result[label] = 1;
        return result;
    }
}
