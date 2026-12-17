package de.lorenz.old.math;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.experimental.FieldDefaults;

import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.DoubleUnaryOperator;

@Getter
@FieldDefaults(level = AccessLevel.PRIVATE, makeFinal = true)
public class Matrix {
    int rows;
    int cols;
    double[][] data;


    public Matrix(int rows, int cols) {
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException("Größe muss positiv sein: " + rows + "x" + cols);
        }
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows][cols];
    }

    public Matrix(double[][] data) {
        if (data == null || data.length == 0 || data[0].length == 0) {
            throw new IllegalArgumentException("Matrix darf nicht leer sein");
        }
        this.rows = data.length;
        this.cols = data[0].length;
        this.data = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            if (data[r].length != cols) {
                throw new IllegalArgumentException("Zeile " + r + " hat " + data[r].length + " statt " + cols + " Spalten");
            }
            this.data[r] = data[r].clone();
        }
    }


    public Matrix multipy(Matrix b) {
        if (this.cols != b.rows) {
            throw new IllegalArgumentException(
                    "Matrix-Größen passen nicht: " + this.rows + "x" + this.cols + " · " + b.rows + "x" + b.cols
            );
        }

        double[][] result = new double[this.rows][b.cols];

        for (int i = 0; i < b.cols; i++) {
            for (int j = 0; j < this.rows; j++) {
                for (int k = 0; k < this.cols; k++) {
                    result[j][i] += b.data[k][i] * this.data[j][k];
                }
            }
        }
        return new Matrix(result);
    }

    public Matrix add(Matrix b) {
        if (this.rows != b.rows || this.cols != b.cols) {
            throw new IllegalArgumentException("Rows and/or Cols must be equal");
        }

        double[][] result = new double[this.rows][b.cols];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < this.cols; j++) {
                result[i][j] = b.data[i][j] + this.data[i][j];
            }
        }
        return new Matrix(result);
    }

    public Matrix subtract(Matrix b) {
        if (this.rows != b.rows || this.cols != b.cols) {
            throw new IllegalArgumentException("Rows and/or Cols must be equal");
        }

        double[][] result = new double[this.rows][b.cols];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < b.cols; j++) {
                result[i][j] = this.data[i][j] - b.data[i][j];
            }
        }
        return new Matrix(result);
    }

    public Matrix hadamard(Matrix b) {
        if (this.rows != b.rows || this.cols != b.cols) {
            throw new IllegalArgumentException("Rows and/or Cols must be equal");
        }

        double[][] result = new double[this.rows][b.cols];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < b.cols; j++) {
                result[i][j] = this.data[i][j] * b.data[i][j];
            }
        }
        return new Matrix(result);
    }

    public Matrix map(DoubleUnaryOperator f) {
        double[][] result = new double[this.rows][this.cols];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < this.cols; j++) {
                result[i][j] = f.applyAsDouble(this.data[i][j]);
            }
        }
        return new Matrix(result);
    }


    public Matrix transpose() {
        double[][] result = new double[this.cols][this.rows];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < this.cols; j++) {
                result[j][i] = this.data[i][j];
            }
        }
        return new Matrix(result);
    }

    public static Matrix random(int rows, int cols) {
        double[][] result = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result[i][j] = ThreadLocalRandom.current().nextDouble(-1.0, 1.0);
            }
        }
        return new Matrix(result);
    }


    public static Matrix fromVector(double[] data) {
        double[][] result = new double[data.length][1];
        for (int i = 0; i < data.length; i++) {
            result[i][0] = data[i];
        }
        return new Matrix(result);
    }

    public double[] toVector() {
        double[] result = new double[this.rows];
        for (int i = 0; i < this.rows; i++) {
            result[i] = this.data[i][0];
        }
        return result;
    }

    public Matrix addColumnVector(Matrix vector) {
        if (vector.rows != this.rows || vector.cols != 1) {
            throw new IllegalArgumentException("Rows must be equal or Vector cols must be 1");
        }
        double[][] result = new double[this.rows][this.cols];
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < this.cols; j++) {
                result[i][j] = this.data[i][j] + vector.data[i][0];
            }
        }
        return new Matrix(result);
    }

    public Matrix sumColumns() {
        double[][] result = new double[this.rows][1];
        for (int i = 0; i < this.rows; i++) {
            for (int k = 0; k < this.cols; k++) {
                result[i][0] += this.data[i][k];
            }
        }
        return new Matrix(result);
    }

    public double sum() {
        double result = 0;
        for (int i = 0; i < this.rows; i++) {
            for (int j = 0; j < this.cols; j++) {
                result += data[i][j];
            }
        }
        return result;
    }

    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("[\n");
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                sb.append(String.format("%8.2f ", data[r][c]));
            }
            sb.append("\n");
        }

        return sb.append("]\n").toString();
    }


    /*
                {1, 2, 3},
                {4, 5, 6}
     */
    public static Matrix fromColumns(List<double[]> dataList) {
        if (dataList.size() == 0) {
            throw new IllegalArgumentException("data list must not be empty");
        }

        int rows = dataList.get(0).length;
        double[][] result = new double[rows][dataList.size()];
        // columns
        for (int column = 0; column < dataList.size(); column++) {
            double[] vector = dataList.get(column);
            if (vector.length != rows) {
                throw new IllegalArgumentException(
                        "Vektor " + column + " hat Länge " + vector.length + " statt " + rows);
            }
            // rows
            for (int row = 0; row < dataList.get(column).length; row++) {
                result[row][column] = dataList.get(column)[row];
            }
        }
        return new Matrix(result);
    }

    public int[] argmaxColumns() {
        int[] result = new int[this.cols];
        for (int column = 0; column < this.cols; column++) {
            int best = 0;
            for (int row = 0; row < this.rows; row++) {
                if (data[row][column] > data[best][column]) {
                    best = row;
                }
            }
            result[column] = best;
        }
        return result;
    }

}
