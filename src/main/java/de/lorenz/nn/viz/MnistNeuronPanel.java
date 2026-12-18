package de.lorenz.nn.viz;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Stroke;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Line2D;
import java.awt.geom.Rectangle2D;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Neuronen-Ansicht für MNIST, im Stil der XOR-Ansicht.
 * 784 Eingaben und 128 versteckte Neuronen passen nicht als einzelne Kreise auf den Bildschirm, darum:
 * - die Eingabe ist das Bild selbst, jedes Pixel ist ein Eingabe-Neuron
 * - von den 128 versteckten Neuronen werden die stärksten für das aktuelle Bild gezeigt
 * - Linien nur für die stärksten Beiträge (Wert · Gewicht), nicht für alle 100.000 Gewichte
 */
public class MnistNeuronPanel extends VizPanel {

    private static final int SHOWN_HIDDEN = 16;         // so viele versteckte Neuronen werden gezeigt
    private static final int PIXELS_PER_NEURON = 5;      // so viele Pixel-Linien pro verstecktem Neuron
    private static final int LEFT = 30, RIGHT = 150, TOP = 110, BOTTOM = 70;
    private static final Stroke DASHED = new BasicStroke(1.2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND,
            1f, new float[]{4f, 4f}, 0f);

    /** Eine gezeichnete Verbindung: von Neuron from (Spalte c) zu Neuron to (Spalte c+1). */
    private record Edge(double x1, double y1, double x2, double y2, int from, int to, float contribution) {
    }

    private int[][] shown;      // pro Spalte: welche Neuronen gezeigt werden (Index im Layer)
    private int[] lastSelection; // vorherige Auswahl, damit die Neuronen nicht bei jedem Schritt springen
    private Rectangle2D image;  // wo das Eingabebild liegt

    @Override
    protected void paintNetwork(Graphics2D g) {
        int columns = snapshot.columns();
        layout(columns);

        paintHeaders(g, columns);
        paintImage(g);

        List<List<Edge>> edges = new ArrayList<>();
        for (int c = 0; c < columns - 1; c++) {
            edges.add(buildEdges(c));
        }
        for (int c = 0; c < columns - 1; c++) {
            paintEdges(g, c, edges.get(c));
        }
        if (!animation.isDone()) {
            int t = animation.activeTransition();
            paintPulses(g, t, edges.get(t));
        }
        double r = radius();
        for (int c = 1; c < columns; c++) {
            for (int row = 0; row < shown[c].length; row++) {
                paintNeuron(g, c, row, r);
            }
            paintHiddenNote(g, c, r);
        }
        paintLegend(g);
    }

    // ---------- Auswahl und Geometrie ----------

    private void layout(int columns) {
        double size = Math.min(300, Math.min(getHeight() - TOP - BOTTOM, getWidth() * 0.25));
        image = new Rectangle2D.Double(LEFT, TOP + (getHeight() - TOP - BOTTOM - size) / 2, size, size);

        shown = new int[columns][];
        shown[0] = new int[0];   // die Eingabe wird als Bild gezeichnet
        for (int c = 1; c < columns; c++) {
            int width = snapshot.width(c);
            if (width <= 20) {
                shown[c] = range(width);
            } else if (c > 1 && snapshot.width(c - 1) == width && shown[c - 1].length > 0) {
                shown[c] = shown[c - 1];            // ReLU nach Linear: dieselben Neuronen zeigen
            } else {
                shown[c] = strongest(c, width);
            }
        }
    }

    /** Die Neuronen mit den größten Werten nach der Aktivierung (sonst nach Betrag). */
    private int[] strongest(int c, int width) {
        int ranking = c + 1 < snapshot.columns() && snapshot.width(c + 1) == width ? c + 1 : c;
        float[] values = snapshot.row(snapshot.values(), ranking, sample);
        Integer[] order = new Integer[width];
        for (int i = 0; i < width; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Float.compare(Math.abs(values[b]), Math.abs(values[a])));
        int count = Math.min(SHOWN_HIDDEN, width);

        // Stabil bleiben: Neuronen der letzten Auswahl behalten, solange sie noch unter den Top 1,5-fach sind.
        // Nur die frei gewordenen Plätze werden mit den neuen Stärksten aufgefüllt.
        java.util.LinkedHashSet<Integer> keep = new java.util.LinkedHashSet<>();
        if (lastSelection != null && lastSelection.length == count) {
            int limit = Math.min(width, count * 3 / 2);
            java.util.Set<Integer> top = new java.util.HashSet<>(Arrays.asList(order).subList(0, limit));
            for (int neuron : lastSelection) {
                if (neuron < width && top.contains(neuron)) {
                    keep.add(neuron);
                }
            }
        }
        for (int i = 0; keep.size() < count; i++) {
            keep.add(order[i]);
        }
        int[] result = keep.stream().mapToInt(Integer::intValue).toArray();
        Arrays.sort(result);   // in Index-Reihenfolge anzeigen
        lastSelection = result;
        return result;
    }

    private static int[] range(int n) {
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            r[i] = i;
        }
        return r;
    }

    private double x(int column) {
        double start = image.getMaxX() + 150;
        double end = getWidth() - RIGHT;
        return start + (column - 1) * (end - start) / (snapshot.columns() - 2);
    }

    private double y(int column, int row) {
        return TOP + (getHeight() - TOP - BOTTOM) * (row + 0.5) / shown[column].length;
    }

    private double radius() {
        int max = 1;
        for (int[] s : shown) {
            max = Math.max(max, s.length);
        }
        return Math.max(8, Math.min(22, (getHeight() - TOP - BOTTOM) / (double) max * 0.32));
    }

    private double pixelX(int q) {
        return image.getX() + (q % 28 + 0.5) * image.getWidth() / 28;
    }

    private double pixelY(int q) {
        return image.getY() + (q / 28 + 0.5) * image.getHeight() / 28;
    }

    private int rowOf(int column, int neuron) {
        int[] s = shown[column];
        for (int i = 0; i < s.length; i++) {
            if (s[i] == neuron) {
                return i;
            }
        }
        return -1;
    }

    private boolean isLinear(int c) {
        return snapshot.layerNames().get(c + 1).equals("Linear");
    }

    // ---------- Verbindungen ----------

    private List<Edge> buildEdges(int c) {
        List<Edge> edges = new ArrayList<>();
        double r = radius();
        if (!isLinear(c)) {
            for (int row = 0; row < shown[c + 1].length; row++) {
                int neuron = shown[c + 1][row];
                int fromRow = rowOf(c, neuron);
                if (fromRow >= 0) {
                    edges.add(new Edge(x(c) + r, y(c, fromRow), x(c + 1) - r, y(c + 1, row), neuron, neuron, 0));
                }
            }
            return edges;
        }

        float[] w = snapshot.weights().get(c + ".weight");
        int in = snapshot.width(c);
        int out = snapshot.width(c + 1);
        float[] input = snapshot.row(snapshot.values(), c, sample);

        if (c == 0) {
            // vom Bild: pro gezeigtem Neuron die Pixel mit dem größten Beitrag Pixelwert · Gewicht
            for (int row = 0; row < shown[1].length; row++) {
                int j = shown[1][row];
                for (int q : topPixels(input, w, out, j)) {
                    float contribution = input[q] * w[q * out + j];
                    if (contribution != 0) {
                        edges.add(new Edge(pixelX(q), pixelY(q), x(1) - r, y(1, row), q, j, contribution));
                    }
                }
            }
            return edges;
        }

        // zwischen zwei Neuronen-Spalten: alle Paare, aber nur die deutlichen Beiträge
        float max = 1e-9f;
        for (int from : shown[c]) {
            for (int to : shown[c + 1]) {
                max = Math.max(max, Math.abs(input[from] * w[from * out + to]));
            }
        }
        for (int fromRow = 0; fromRow < shown[c].length; fromRow++) {
            for (int toRow = 0; toRow < shown[c + 1].length; toRow++) {
                int from = shown[c][fromRow], to = shown[c + 1][toRow];
                float contribution = input[from] * w[from * out + to];
                if (Math.abs(contribution) >= 0.08f * max) {
                    edges.add(new Edge(x(c) + r, y(c, fromRow), x(c + 1) - r, y(c + 1, toRow), from, to, contribution));
                }
            }
        }
        return edges;
    }

    /** Die PIXELS_PER_NEURON Pixel mit dem größten |Pixel · Gewicht| für Neuron j – ohne alles zu sortieren. */
    private static int[] topPixels(float[] input, float[] w, int out, int j) {
        int[] best = new int[PIXELS_PER_NEURON];
        float[] bestValue = new float[PIXELS_PER_NEURON];
        Arrays.fill(best, -1);
        for (int q = 0; q < input.length; q++) {
            if (input[q] == 0) {
                continue;   // leere Pixel tragen nichts bei
            }
            float v = Math.abs(input[q] * w[q * out + j]);
            int slot = PIXELS_PER_NEURON - 1;
            if (v <= bestValue[slot] && best[slot] >= 0) {
                continue;
            }
            // einsortieren (die Liste ist nur 5 lang)
            while (slot > 0 && (best[slot - 1] < 0 || bestValue[slot - 1] < v)) {
                best[slot] = best[slot - 1];
                bestValue[slot] = bestValue[slot - 1];
                slot--;
            }
            best[slot] = q;
            bestValue[slot] = v;
        }
        return Arrays.stream(best).filter(q -> q >= 0).toArray();
    }

    private void paintEdges(Graphics2D g, int c, List<Edge> edges) {
        boolean active = animation.activeTransition() == c;
        if (!isLinear(c)) {
            g.setStroke(DASHED);
            g.setColor(active ? Colors.HIGHLIGHT.darker() : Colors.MUTED);
            for (Edge e : edges) {
                g.draw(new Line2D.Double(e.x1, e.y1, e.x2, e.y2));
            }
            return;
        }
        float max = 1e-9f;
        for (Edge e : edges) {
            max = Math.max(max, Math.abs(e.contribution));
        }
        boolean glow = active && animation.isBackward();
        for (Edge e : edges) {
            float rel = Math.abs(e.contribution) / max;
            Line2D line = new Line2D.Double(e.x1, e.y1, e.x2, e.y2);
            if (glow) {
                g.setStroke(new BasicStroke(6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g.setColor(Colors.withAlpha(Colors.HIGHLIGHT, 70));
                g.draw(line);
            }
            g.setStroke(new BasicStroke(0.6f + 3.2f * rel, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
            g.setColor(Colors.withAlpha(e.contribution >= 0 ? Colors.POSITIVE : Colors.NEGATIVE,
                    (int) (50 + 170 * rel)));
            g.draw(line);
        }
        if (c == 0) {
            // benutzte Pixel markieren
            g.setStroke(new BasicStroke(1.5f));
            for (Edge e : edges) {
                g.setColor(e.contribution >= 0 ? Colors.POSITIVE : Colors.NEGATIVE);
                g.draw(new Ellipse2D.Double(e.x1 - 3, e.y1 - 3, 6, 6));
            }
        }
    }

    /** Punkte entlang der Linien: vorwärts mit dem Wert der Quelle, rückwärts mit dem Gradienten des Ziels. */
    private void paintPulses(Graphics2D g, int c, List<Edge> edges) {
        double f = ease(animation.fraction() / 0.85);
        boolean forward = animation.isForward();
        float valueScale = c == 0 ? 1 : Colors.maxAbs(snapshot.row(snapshot.values(), c, sample));
        float gradScale = Colors.maxAbs(snapshot.row(snapshot.gradients(), c + 1, sample));
        for (Edge e : edges) {
            double t = forward ? f : 1 - f;
            double px = lerp(e.x1, e.x2, t), py = lerp(e.y1, e.y2, t);
            Color color = forward
                    ? (c == 0 ? Colors.ink(snapshot.value(0, sample, e.from)) : Colors.value(snapshot.value(c, sample, e.from), valueScale))
                    : Colors.gradient(snapshot.gradient(c + 1, sample, e.to), gradScale);
            g.setColor(color);
            g.fill(new Ellipse2D.Double(px - 5, py - 5, 10, 10));
            g.setStroke(new BasicStroke(1.2f));
            g.setColor(Colors.TEXT);
            g.draw(new Ellipse2D.Double(px - 5, py - 5, 10, 10));
        }
    }

    // ---------- Bild, Neuronen, Beschriftung ----------

    private void paintHeaders(Graphics2D g, int columns) {
        for (int c = 0; c < columns; c++) {
            String name = snapshot.layerNames().get(c);
            double cx = c == 0 ? image.getCenterX() : x(c);
            g.setColor(Colors.TEXT);
            g.setFont(getFont().deriveFont(Font.BOLD, 14f));
            centerText(g, name + "  (" + snapshot.width(c) + ")", cx, 58);
            g.setColor(Colors.MUTED);
            g.setFont(getFont().deriveFont(12f));
            centerText(g, formula(name), cx, 78);
        }
    }

    private void paintImage(Graphics2D g) {
        float[] pixels = snapshot.row(snapshot.values(), 0, sample);
        double cell = image.getWidth() / 28;
        for (int q = 0; q < pixels.length; q++) {
            g.setColor(Colors.ink(pixels[q]));
            g.fill(new Rectangle2D.Double(image.getX() + (q % 28) * cell, image.getY() + (q / 28) * cell,
                    cell + 0.5, cell + 0.5));
        }
        if (animation.gradientVisible(0)) {
            // Gradient der Pixel als leichte Färbung darüber
            float[] grads = snapshot.row(snapshot.gradients(), 0, sample);
            float scale = Colors.maxAbs(grads);
            for (int q = 0; q < grads.length; q++) {
                g.setColor(Colors.withAlpha(Colors.gradient(grads[q], scale), 110));
                g.fill(new Rectangle2D.Double(image.getX() + (q % 28) * cell, image.getY() + (q / 28) * cell,
                        cell + 0.5, cell + 0.5));
            }
        }
        g.setColor(Colors.MUTED);
        g.setStroke(new BasicStroke(1f));
        g.draw(image);
        g.setFont(getFont().deriveFont(11f));
        centerText(g, "784 Pixel = 784 Eingabe-Neuronen", image.getCenterX(), image.getMaxY() + 14);
        if (snapshot.labels() != null) {
            g.setFont(getFont().deriveFont(Font.BOLD, 13f));
            g.setColor(Colors.TEXT);
            centerText(g, "Richtige Ziffer: " + snapshot.labels()[sample], image.getCenterX(), image.getMaxY() + 34);
        }
    }

    private void paintNeuron(Graphics2D g, int c, int row, double r) {
        int neuron = shown[c][row];
        double cx = x(c), cy = y(c, row);
        boolean valueVisible = animation.valueVisible(c);
        boolean gradVisible = animation.gradientVisible(c);
        boolean output = c == snapshot.columns() - 1;

        float value = snapshot.value(c, sample, neuron);
        float valueScale = Colors.maxAbs(snapshot.row(snapshot.values(), c, sample));
        float grad = snapshot.gradient(c, sample, neuron);
        float gradScale = Colors.maxAbs(snapshot.row(snapshot.gradients(), c, sample));

        if (gradVisible) {
            g.setStroke(new BasicStroke(5f));
            g.setColor(Colors.gradient(grad, gradScale));
            g.draw(new Ellipse2D.Double(cx - r - 4, cy - r - 4, 2 * r + 8, 2 * r + 8));
        }
        Ellipse2D circle = new Ellipse2D.Double(cx - r, cy - r, 2 * r, 2 * r);
        g.setColor(valueVisible ? Colors.value(value, valueScale) : Colors.HIDDEN);
        g.fill(circle);
        boolean isLabel = output && snapshot.labels() != null && snapshot.labels()[sample] == neuron;
        g.setStroke(new BasicStroke(isLabel ? 3f : 1.3f));
        g.setColor(Colors.TEXT);
        g.draw(circle);

        g.setFont(getFont().deriveFont(Font.BOLD, (float) Math.max(9, Math.min(12, r * 0.6))));
        if (output) {
            centerText(g, String.valueOf(neuron), cx, cy);   // bei der Ausgabe steht die Ziffer im Kreis
        } else {
            centerText(g, valueVisible ? String.format("%.1f", value) : "?", cx, cy);
        }

        // Beschriftung rechts neben dem Kreis
        g.setFont(getFont().deriveFont(10.5f));
        double tx = cx + r + 7;
        if (output) {
            if (valueVisible) {
                label(g, String.format("%.0f %%", probability(neuron) * 100), tx, cy + 4, Colors.TEXT);
            }
        } else {
            label(g, "#" + neuron, tx, cy - 2, Colors.MUTED);
        }
        if (gradVisible) {
            label(g, "∂ " + NetworkPanel.format(grad), tx, cy + (output ? 17 : 11),
                    (grad >= 0 ? Colors.GRAD_POSITIVE : Colors.GRAD_NEGATIVE).darker());
        }
    }

    /** Text mit hellem Hintergrund, damit er über den Linien lesbar bleibt. */
    private static void label(Graphics2D g, String text, double x, double baseline, Color color) {
        int w = g.getFontMetrics().stringWidth(text);
        int h = g.getFontMetrics().getAscent();
        g.setColor(new Color(255, 255, 255, 215));
        g.fillRect((int) x - 2, (int) baseline - h, w + 4, h + 3);
        g.setColor(color);
        g.drawString(text, (float) x, (float) baseline);
    }

    private double probability(int digit) {
        int last = snapshot.columns() - 1;
        float[] logits = snapshot.row(snapshot.values(), last, sample);
        float max = Float.NEGATIVE_INFINITY;
        for (float l : logits) {
            max = Math.max(max, l);
        }
        double sum = 0;
        for (float l : logits) {
            sum += Math.exp(l - max);
        }
        return Math.exp(logits[digit] - max) / sum;
    }

    private void paintHiddenNote(Graphics2D g, int c, double r) {
        int hidden = snapshot.width(c) - shown[c].length;
        if (hidden <= 0) {
            return;
        }
        g.setFont(getFont().deriveFont(11f));
        g.setColor(Colors.MUTED);
        centerText(g, "+ " + hidden + " schwächere", x(c), getHeight() - BOTTOM + 14);
    }

    private void paintLegend(Graphics2D g) {
        g.setFont(getFont().deriveFont(12f));
        g.setColor(Colors.MUTED);
        g.drawString("Gezeigt: die " + SHOWN_HIDDEN + " stärksten versteckten Neuronen für dieses Bild. "
                        + "Linien = größte Beiträge Wert · Gewicht (rot +, blau −). Ring = Gradient. "
                        + "Dicker Rand bei der Ausgabe = richtige Ziffer.",
                20, getHeight() - 20);
    }
}
