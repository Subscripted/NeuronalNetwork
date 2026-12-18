package de.lorenz.nn.backend;

public interface Backend {

    void matmul(float[] a, float[] b, float[] out, int m, int k, int n);

    void matmulGradA(float[] gradOut, float[] b, float[] gradA, int m, int k, int n);

    void matmulGradB(float[] a, float[] gradOut, float[] gradB, int m, int k, int n);

}
