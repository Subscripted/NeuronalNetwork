package de.lorenz.nn.viz;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;

/**
 * Ansicht für große Netze wie MNIST: jede Spalte als Bild, Raster oder Balken,
 * oben die Werte, darunter die Gradienten. Ganz unten die Gewichte der ersten Schicht.
 */
public class MnistPanel extends VizPanel {

    private static final int MARGIN = 20, TOP = 50;

    private float[] cachedFor;
    private BufferedImage weightImage;
    private int tileColumns, tileRows, tileSize;

    @Override
    protected void paintNetwork(Graphics2D g) {
        int columns = snapshot.columns();
        int width = getWidth() - 2 * MARGIN;
        double colWidth = width / (double) columns;
        double boxSize = Math.min(colWidth - 50, (getHeight() - TOP) * 0.22);
        double valueTop = TOP + 50;
        double gradTop = valueTop + boxSize + 48;

        for (int c = 0; c < columns; c++) {
            double x0 = MARGIN + c * colWidth + (colWidth - boxSize) / 2;
            String name = snapshot.layerNames().get(c);

            g.setColor(Colors.TEXT);
            g.setFont(getFont().deriveFont(Font.BOLD, 14f));
            centerText(g, name + "  (" + snapshot.width(c) + ")", x0 + boxSize / 2, TOP + 14);
            g.setColor(Colors.MUTED);
            g.setFont(getFont().deriveFont(12f));
            centerText(g, formula(name), x0 + boxSize / 2, TOP + 32);

            Rectangle2D valueBox = new Rectangle2D.Double(x0, valueTop, boxSize, boxSize);
            Rectangle2D gradBox = new Rectangle2D.Double(x0, gradTop, boxSize, boxSize);

            if (animation.valueVisible(c)) {
                float[] values = snapshot.row(snapshot.values(), c, sample);
                drawLayer(g, values, valueBox, c == 0 ? Mode.INK : Mode.VALUE);
            } else {
                placeholder(g, valueBox);
            }
            if (animation.gradientVisible(c)) {
                float[] grads = snapshot.row(snapshot.gradients(), c, sample);
                drawLayer(g, grads, gradBox, Mode.GRADIENT);
            } else {
                placeholder(g, gradBox);
            }

            g.setColor(Colors.MUTED);
            g.setFont(getFont().deriveFont(11f));
            centerText(g, c == 0 ? "Bild" : "Werte", x0 + boxSize / 2, valueTop + boxSize + 12);
            centerText(g, c == 0 ? "Gradient: welche Pixel den Fehler beeinflussen" : "Gradient",
                    x0 + boxSize / 2, gradTop + boxSize + 12);

            if (c < columns - 1) {
                double ax1 = x0 + boxSize + 8;
                double ax2 = MARGIN + (c + 1) * colWidth + (colWidth - boxSize) / 2 - 8;
                paintArrow(g, c, ax1, ax2, valueTop + boxSize / 2, gradTop + boxSize / 2);
            }
        }

        paintPrediction(g);
        paintWeights(g, gradTop + boxSize + 46);
    }

    // ---------- eine Spalte zeichnen ----------

    private enum Mode {INK, VALUE, GRADIENT}

    private void drawLayer(Graphics2D g, float[] v, Rectangle2D box, Mode mode) {
        float scale = Colors.maxAbs(v);
        if (v.length == 784) {
            drawGrid(g, v, box, 28, mode, scale);
        } else if (v.length <= 20) {
            drawBars(g, v, box, mode, scale);
        } else {
            int cols = v.length == 128 ? 16 : (int) Math.ceil(Math.sqrt(v.length));
            drawGrid(g, v, box, cols, mode, scale);
        }
        g.setColor(Colors.MUTED);
        g.setStroke(new BasicStroke(1f));
        g.draw(box);
    }

    private void drawGrid(Graphics2D g, float[] v, Rectangle2D box, int cols, Mode mode, float scale) {
        int rows = (v.length + cols - 1) / cols;
        double cell = Math.min(box.getWidth() / cols, box.getHeight() / rows);
        double ox = box.getX() + (box.getWidth() - cell * cols) / 2;
        double oy = box.getY() + (box.getHeight() - cell * rows) / 2;
        for (int i = 0; i < v.length; i++) {
            g.setColor(color(v[i], mode, scale));
            g.fill(new Rectangle2D.Double(ox + (i % cols) * cell, oy + (i / cols) * cell, cell + 0.5, cell + 0.5));
        }
    }

    private void drawBars(Graphics2D g, float[] v, Rectangle2D box, Mode mode, float scale) {
        double rowHeight = box.getHeight() / v.length;
        double mid = box.getX() + box.getWidth() / 2 + 8;
        double half = box.getWidth() / 2 - 14;
        g.setFont(getFont().deriveFont(Font.BOLD, (float) Math.min(13, rowHeight * 0.7)));
        for (int i = 0; i < v.length; i++) {
            double y = box.getY() + i * rowHeight;
            double len = half * Math.abs(v[i]) / scale;
            g.setColor(color(v[i], mode, scale));
            if (v[i] >= 0) {
                g.fill(new Rectangle2D.Double(mid, y + 2, len, rowHeight - 4));
            } else {
                g.fill(new Rectangle2D.Double(mid - len, y + 2, len, rowHeight - 4));
            }
            g.setColor(Colors.TEXT);
            g.drawString(String.valueOf(i), (float) box.getX() + 4, (float) (y + rowHeight * 0.72));
        }
        g.setColor(Colors.MUTED);
        g.drawLine((int) mid, (int) box.getY(), (int) mid, (int) box.getMaxY());
    }

    private static Color color(float v, Mode mode, float scale) {
        return switch (mode) {
            case INK -> Colors.ink(v);
            case VALUE -> Colors.value(v, scale);
            case GRADIENT -> Colors.gradient(v, scale);
        };
    }

    private void placeholder(Graphics2D g, Rectangle2D box) {
        g.setColor(Colors.HIDDEN);
        g.fill(box);
        g.setColor(Colors.MUTED);
        g.setFont(getFont().deriveFont(20f));
        centerText(g, "?", box.getCenterX(), box.getCenterY());
    }

    // ---------- Pfeile mit wandernden Punkten ----------

    private void paintArrow(Graphics2D g, int c, double x1, double x2, double yValue, double yGrad) {
        boolean active = animation.activeTransition() == c;
        g.setStroke(new BasicStroke(active ? 3f : 1.5f));

        g.setColor(active && animation.isForward() ? Colors.TEXT : Colors.MUTED);
        g.drawLine((int) x1, (int) yValue, (int) x2 - 6, (int) yValue);
        g.fillPolygon(new int[]{(int) x2, (int) x2 - 10, (int) x2 - 10},
                new int[]{(int) yValue, (int) yValue - 6, (int) yValue + 6}, 3);

        g.setColor(active && animation.isBackward() ? Colors.GRAD_NEGATIVE : Colors.MUTED);
        g.drawLine((int) x1 + 6, (int) yGrad, (int) x2, (int) yGrad);
        g.fillPolygon(new int[]{(int) x1, (int) x1 + 10, (int) x1 + 10},
                new int[]{(int) yGrad, (int) yGrad - 6, (int) yGrad + 6}, 3);

        if (!active) {
            return;
        }
        double f = animation.fraction();
        boolean forward = animation.isForward();
        double y = forward ? yValue : yGrad;
        g.setColor(forward ? Colors.POSITIVE : Colors.GRAD_POSITIVE);
        for (int k = 0; k < 4; k++) {
            double t = (f + k * 0.25) % 1.0;
            double px = forward ? lerp(x1, x2, t) : lerp(x2, x1, t);
            g.fill(new Ellipse2D.Double(px - 5, y - 5, 10, 10));
        }
    }

    // ---------- Vorhersage ----------

    private void paintPrediction(Graphics2D g) {
        int last = snapshot.columns() - 1;
        if (!animation.valueVisible(last) || snapshot.width(last) != 10) {
            return;
        }
        float[] logits = snapshot.row(snapshot.values(), last, sample);
        float max = Float.NEGATIVE_INFINITY;
        int best = 0;
        for (int i = 0; i < logits.length; i++) {
            if (logits[i] > max) {
                max = logits[i];
                best = i;
            }
        }
        double sum = 0;
        for (float l : logits) {
            sum += Math.exp(l - max);
        }
        double confidence = 1 / sum;   // exp(max - max) / sum

        String text = String.format("Vorhersage %d (%.0f %%)", best, confidence * 100);
        if (snapshot.labels() != null) {
            int label = snapshot.labels()[sample];
            text = "Richtig: " + label + "  ·  " + text + (label == best ? "  ✓" : "  ✗");
        }
        g.setFont(getFont().deriveFont(Font.BOLD, 15f));
        g.setColor(Colors.TEXT);
        int w = g.getFontMetrics().stringWidth(text);
        g.drawString(text, getWidth() - w - 20, 24);
    }

    // ---------- Gewichte der ersten Schicht ----------

    private void paintWeights(Graphics2D g, double top) {
        float[] w = snapshot.weights().get("0.weight");
        int[] shape = snapshot.weightShapes().get("0.weight");
        if (w == null || shape[0] != 784) {
            return;
        }
        if (cachedFor != w) {
            buildWeightImage(w, shape[1]);
            cachedFor = w;
        }

        g.setColor(Colors.TEXT);
        g.setFont(getFont().deriveFont(Font.BOLD, 14f));
        g.drawString("Gewichte der ersten Schicht – jedes Kästchen ist ein Neuron: rot = mag Tinte hier, blau = mag hier keine Tinte",
                MARGIN, (float) top);

        double availableHeight = getHeight() - top - 16;
        double availableWidth = getWidth() - 2 * MARGIN;
        double scale = Math.min(availableWidth / weightImage.getWidth(), availableHeight / weightImage.getHeight());
        if (scale <= 0) {
            return;
        }
        int dw = (int) (weightImage.getWidth() * scale);
        int dh = (int) (weightImage.getHeight() * scale);
        int dx = MARGIN;
        int dy = (int) top + 10;

        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
        g2.drawImage(weightImage, dx, dy, dw, dh, null);
        g2.dispose();

        boolean backwardInFirstLayer = animation.isBackward() && animation.activeTransition() == 0;
        if (backwardInFirstLayer) {
            g.setColor(Colors.HIGHLIGHT);
            g.setStroke(new BasicStroke(4f));
            g.drawRect(dx - 3, dy - 3, dw + 6, dh + 6);
        }
    }

    private void buildWeightImage(float[] w, int neurons) {
        tileColumns = 16;
        tileRows = (neurons + tileColumns - 1) / tileColumns;
        tileSize = 28 + 2;   // 2 Pixel Rand zwischen den Kacheln
        weightImage = new BufferedImage(tileColumns * tileSize, tileRows * tileSize, BufferedImage.TYPE_INT_RGB);
        for (int x = 0; x < weightImage.getWidth(); x++) {
            for (int y = 0; y < weightImage.getHeight(); y++) {
                weightImage.setRGB(x, y, Color.WHITE.getRGB());
            }
        }
        for (int j = 0; j < neurons; j++) {
            // Spalte j der Gewichtsmatrix [784, neurons] = 784 Gewichte von Neuron j
            float max = 1e-6f;
            for (int q = 0; q < 784; q++) {
                max = Math.max(max, Math.abs(w[q * neurons + j]));
            }
            int ox = (j % tileColumns) * tileSize + 1;
            int oy = (j / tileColumns) * tileSize + 1;
            for (int q = 0; q < 784; q++) {
                weightImage.setRGB(ox + q % 28, oy + q / 28, Colors.valueRgb(w[q * neurons + j], max));
            }
        }
    }
}
