package de.lorenz.nn.backend;

import java.util.stream.IntStream;

public class CpuBackend implements Backend {

    @Override
    public void matmul(float[] a, float[] b, float[] out, int m, int k, int n) {
        IntStream.range(0, m).parallel().forEach(i -> {
            //for (int i = 0; i < m; i++) {
            for (int p = 0; p < k; p++) {
                float aValue = a[i * k + p];
                for (int j = 0; j < n; j++) {
                    out[i * n + j] += aValue * b[p * n + j];
                }
            }
            //}
        });
    }

    @Override
    public void matmulGradA(float[] gradOut, float[] b, float[] gradA, int m, int k, int n) {
        IntStream.range(0, m).parallel().forEach(i -> {
            for (int p = 0; p < k; p++) {
                float sum = 0;
                for (int j = 0; j < n; j++) {
                    sum += gradOut[i * n + j] * b[p * n + j];
                }
                gradA[i * k + p] += sum;
            }
        });
    }

    @Override
    public void matmulGradB(float[] a, float[] gradOut, float[] gradB, int m, int k, int n) {
        IntStream.range(0, k).parallel().forEach(p -> {
            for (int i = 0; i < m; i++) {
                float aValue = a[i * k + p];
                for (int j = 0; j < n; j++) {
                    gradB[p * n + j] += aValue * gradOut[i * n + j];
                }
            }
        });
    }
}
