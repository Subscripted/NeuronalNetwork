package de.lorenz.nn.util;

import java.util.HashMap;
import java.util.Map;
import java.util.function.Supplier;

public class Profiler {

    private static final Map<String, Long> sumOfNanoSec = new HashMap<>();


    public static void add(String name, long nanos) {
        sumOfNanoSec.merge(name, nanos, Long::sum);
    }

    public static void time(String name, Runnable code) {
        long start = System.nanoTime();
        code.run();
        add(name, System.nanoTime() - start);
    }

    public static <T> T time(String name, Supplier<T> code) {
        long start = System.nanoTime();
        T result = code.get();
        add(name, System.nanoTime() - start);
        return result;
    }

    public static void print() {
        long total = sumOfNanoSec.values().stream().mapToLong(Long::longValue).sum();
        sumOfNanoSec.entrySet().stream().sorted(Map.Entry.<String, Long>comparingByValue().reversed())
                .forEach(e -> System.out.printf("%-30s %8d ms  %5.1f %%%n",
                        e.getKey(), e.getValue() / 1_000_000, e.getValue() * 100.0 / total));
    }

    public static void reset() {
        sumOfNanoSec.clear();
    }
}
