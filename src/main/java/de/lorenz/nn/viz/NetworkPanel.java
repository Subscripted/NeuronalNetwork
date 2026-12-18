package de.lorenz.nn.viz;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.Stroke;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Line2D;

/**
 * Zeichnet ein kleines Netz Neuron für Neuron (für XOR).
 * Jede Spalte ist ein Eintrag im Trace: Eingabe, dann die Ausgabe jedes Moduls.
 * Zwischen zwei Spalten liegt ein Modul: Linear = alle mit allen verbunden, Aktivierung = 1 zu 1.
 */
public class NetworkPanel extends VizPanel {

    private static final int LEFT = 90, RIGHT = 170, TOP = 110, BOTTOM = 90;
    private static final Stroke DASHED = new BasicStroke(1.2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND,
            1f, new float[]{4f, 4f}, 0f);

    @Override
    protected void paintNetwork(Graphics2D g) {
        int columns = snapshot.columns();
        double r = radius();

        paintHeaders(g);
        for (int c = 0; c < columns - 1; c++) {
            paintConnections(g, c, r);
        }
        if (!animation.isDone()) {
            paintPulses(g, animation.activeTransition());
        }
        for (int c = 0; c < columns; c++) {
            for (int i = 0; i < snapshot.width(c); i++) {
                paintNeuron(g, c, i, r);
            }
        }
        paintTarget(g, r);
        paintLegend(g);
    }

    // ---------- Geometrie ----------

    private double x(int column) {
        int columns = snapshot.columns();
        return LEFT + column * (getWidth() - LEFT - RIGHT) / (double) (columns - 1);
    }

    private double y(int column, int neuron) {
        int count = snapshot.width(column);
        return TOP + (getHeight() - TOP - BOTTOM) * (neuron + 0.5) / count;
    }

    private double radius() {
        int max = 1;
        for (int c = 0; c < snapshot.columns(); c++) {
            max = Math.max(max, snapshot.width(c));
        }
        double space = (getHeight() - TOP - BOTTOM) / (double) max;
        return Math.max(10, Math.min(30, space * 0.3));
    }

    /** Modul zwischen Spalte c und c+1. */
    private String moduleName(int c) {
        return snapshot.layerNames().get(c + 1);
    }

    // ---------- Zeichnen ----------

    private void paintHeaders(Graphics2D g) {
        for (int c = 0; c < snapshot.columns(); c++) {
            String name = snapshot.layerNames().get(c);
            g.setColor(Colors.TEXT);
            g.setFont(getFont().deriveFont(Font.BOLD, 14f));
            centerText(g, name, x(c), 58);
            g.setColor(Colors.MUTED);
            g.setFont(getFont().deriveFont(12f));
            centerText(g, formula(name), x(c), 78);
        }
    }

    private void paintConnections(Graphics2D g, int c, double r) {
        boolean active = animation.activeTransition() == c;
        boolean backwardHere = active && animation.isBackward();

        if (!moduleName(c).equals("Linear")) {
            // Aktivierung: jedes Neuron nur mit seinem Partner verbunden
            g.setStroke(DASHED);
            g.setColor(active ? Colors.HIGHLIGHT.darker() : Colors.MUTED);
            for (int i = 0; i < snapshot.width(c); i++) {
                g.draw(new Line2D.Double(x(c) + r, y(c, i), x(c + 1) - r, y(c + 1, i)));
            }
            return;
        }

        float[] w = snapshot.weights().get(c + ".weight");
        float[] wg = snapshot.weightGradients().get(c + ".weight");
        int in = snapshot.width(c);
        int out = snapshot.width(c + 1);
        float scale = Colors.maxAbs(w);
        float gradScale = Colors.maxAbs(wg);
        boolean showGrad = animation.gradientVisible(c);
        boolean labels = in * out <= 24;
        // Beschriftung dort, wo weniger Linien zusammenlaufen: bei 2 -> 4 nahe am Ziel, bei 4 -> 1 nahe an der Quelle
        double labelPosition = in <= out ? 0.8 : 0.2;

        for (int p = 0; p < in; p++) {
            for (int j = 0; j < out; j++) {
                float weight = w[p * out + j];
                Line2D line = new Line2D.Double(x(c) + r, y(c, p), x(c + 1) - r, y(c + 1, j));

                if (backwardHere) {
                    // Glühen: hier wird gerade der Gradient der Gewichte berechnet
                    g.setStroke(new BasicStroke(9f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                    g.setColor(Colors.withAlpha(Colors.HIGHLIGHT, 90));
                    g.draw(line);
                }
                float thickness = 0.8f + 4.5f * Math.abs(weight) / scale;
                g.setStroke(new BasicStroke(thickness, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g.setColor(Colors.withAlpha(weight >= 0 ? Colors.POSITIVE : Colors.NEGATIVE, 150));
                g.draw(line);
            }
        }
        if (!labels) {
            return;
        }
        // zweiter Durchgang, damit keine Linie über einer Beschriftung liegt
        for (int p = 0; p < in; p++) {
            for (int j = 0; j < out; j++) {
                double lx = lerp(x(c) + r, x(c + 1) - r, labelPosition);
                double ly = lerp(y(c, p), y(c + 1, j), labelPosition);
                String top = String.format("%.2f", w[p * out + j]);
                String bottom = showGrad ? "∂ " + format(wg[p * out + j]) : null;

                g.setFont(getFont().deriveFont(10.5f));
                int tw = g.getFontMetrics().stringWidth(bottom == null ? top : bottom.length() > top.length() ? bottom : top);
                int th = bottom == null ? 14 : 27;
                g.setColor(new Color(255, 255, 255, 225));
                g.fillRoundRect((int) lx - tw / 2 - 4, (int) ly - 8, tw + 8, th, 6, 6);
                g.setColor(Colors.TEXT);
                centerText(g, top, lx, ly - 1);
                if (bottom != null) {
                    g.setColor(gradText(wg[p * out + j]));
                    centerText(g, bottom, lx, ly + 12);
                }
            }
        }
    }

    private static Color gradText(float grad) {
        return (grad >= 0 ? Colors.GRAD_POSITIVE : Colors.GRAD_NEGATIVE).darker();
    }

    /** Kleine Gradienten wissenschaftlich, damit nicht überall 0.000 steht. */
    static String format(float v) {
        return Math.abs(v) >= 0.01f || v == 0 ? String.format("%.3f", v) : String.format("%.1e", v);
    }

    /** Punkte, die entlang der Verbindungen wandern: vorwärts Werte, rückwärts Gradienten. */
    private void paintPulses(Graphics2D g, int c) {
        double f = ease(animation.fraction() / 0.85);
        boolean forward = animation.isForward();
        boolean linear = moduleName(c).equals("Linear");
        int in = snapshot.width(c);
        int out = snapshot.width(c + 1);
        float valueScale = Colors.maxAbs(snapshot.row(snapshot.values(), c, sample));
        float gradScale = Colors.maxAbs(snapshot.row(snapshot.gradients(), c + 1, sample));

        for (int p = 0; p < in; p++) {
            for (int j = 0; j < out; j++) {
                if (!linear && p != j) {
                    continue;
                }
                double t = forward ? f : 1 - f;
                double px = lerp(x(c), x(c + 1), t);
                double py = lerp(y(c, p), y(c + 1, j), t);
                Color color = forward
                        ? Colors.value(snapshot.value(c, sample, p), valueScale)
                        : Colors.gradient(snapshot.gradient(c + 1, sample, j), gradScale);
                g.setColor(color);
                g.fill(new Ellipse2D.Double(px - 6, py - 6, 12, 12));
                g.setStroke(new BasicStroke(1.3f));
                g.setColor(Colors.TEXT);
                g.draw(new Ellipse2D.Double(px - 6, py - 6, 12, 12));
            }
        }
    }

    private void paintNeuron(Graphics2D g, int c, int i, double r) {
        double cx = x(c), cy = y(c, i);
        boolean valueVisible = animation.valueVisible(c);
        boolean gradVisible = animation.gradientVisible(c);

        float value = snapshot.value(c, sample, i);
        float valueScale = c == 0 ? 1 : Colors.maxAbs(snapshot.row(snapshot.values(), c, sample));
        float grad = snapshot.gradient(c, sample, i);
        float gradScale = Colors.maxAbs(snapshot.row(snapshot.gradients(), c, sample));

        if (gradVisible) {
            g.setStroke(new BasicStroke(6f));
            g.setColor(Colors.gradient(grad, gradScale));
            g.draw(new Ellipse2D.Double(cx - r - 5, cy - r - 5, 2 * r + 10, 2 * r + 10));
        }

        Ellipse2D circle = new Ellipse2D.Double(cx - r, cy - r, 2 * r, 2 * r);
        g.setColor(valueVisible ? Colors.value(value, valueScale) : Colors.HIDDEN);
        g.fill(circle);
        g.setStroke(new BasicStroke(1.5f));
        g.setColor(Colors.TEXT);
        g.draw(circle);

        g.setFont(getFont().deriveFont(Font.BOLD, 12f));
        centerText(g, valueVisible ? String.format("%.2f", value) : "?", cx, cy);

        if (gradVisible) {
            g.setFont(getFont().deriveFont(11f));
            g.setColor(gradText(grad));
            centerText(g, "∂ " + format(grad), cx, cy + r + 18);
        }

        // Bias unter der Ausgabe einer Linear-Schicht
        if (c > 0 && snapshot.layerNames().get(c).equals("Linear")) {
            float[] bias = snapshot.weights().get((c - 1) + ".bias");
            g.setFont(getFont().deriveFont(10.5f));
            g.setColor(Colors.MUTED);
            centerText(g, String.format("b %.2f", bias[i]), cx, cy - r - 14);
        }
    }

    private void paintTarget(Graphics2D g, double r) {
        if (snapshot.targets() == null) {
            return;
        }
        int last = snapshot.columns() - 1;
        int outputs = snapshot.width(last);
        g.setFont(getFont().deriveFont(Font.BOLD, 13f));
        for (int i = 0; i < outputs; i++) {
            float target = snapshot.targets()[sample * outputs + i];
            float prediction = snapshot.value(last, sample, i);
            double tx = x(last) + r + 20, ty = y(last, i);
            g.setColor(Colors.TEXT);
            g.drawString(String.format("Ziel %.0f", target), (float) tx, (float) ty - 4);
            if (animation.valueVisible(last)) {
                g.setColor(Colors.MUTED);
                g.setFont(getFont().deriveFont(12f));
                g.drawString(String.format("Fehler %.3f", prediction - target), (float) tx, (float) ty + 14);
            }
        }
    }

    private void paintLegend(Graphics2D g) {
        g.setFont(getFont().deriveFont(12f));
        int y = getHeight() - 22;
        int x = 20;
        x = legendItem(g, x, y, Colors.POSITIVE, "Wert / Gewicht +");
        x = legendItem(g, x, y, Colors.NEGATIVE, "Wert / Gewicht −");
        x = legendItem(g, x, y, Colors.GRAD_POSITIVE, "Gradient +");
        x = legendItem(g, x, y, Colors.GRAD_NEGATIVE, "Gradient −");
        g.setColor(Colors.MUTED);
        g.drawString("Liniendicke = Stärke des Gewichts · Ring = Gradient am Neuron · ∂ an Linien gilt für den ganzen Batch", x + 10, y + 5);
    }

    private int legendItem(Graphics2D g, int x, int y, Color color, String text) {
        g.setColor(color);
        g.fillOval(x, y - 6, 12, 12);
        g.setColor(Colors.TEXT);
        g.drawString(text, x + 17, y + 5);
        return x + 30 + g.getFontMetrics().stringWidth(text);
    }
}
