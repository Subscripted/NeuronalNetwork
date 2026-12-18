package de.lorenz.nn.viz;

import javax.swing.JPanel;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Path2D;
import java.util.Arrays;

/**
 * Loss-Kurve mit logarithmischer y-Achse.
 * Damit der Speicher nicht volläuft: Bei mehr als MAX_POINTS Punkten werden je zwei zu ihrem Mittelwert
 * zusammengefasst, und ein Punkt steht danach für doppelt so viele Schritte.
 */
public class LossPanel extends JPanel {

    private static final int MAX_POINTS = 4000;
    private static final int LEFT = 52, RIGHT = 14, TOP = 34, BOTTOM = 34;

    private float[] points = new float[256];
    private int count = 0;
    private int stepsPerPoint = 1;
    private float bucketSum = 0;
    private int bucketCount = 0;
    private long totalSteps = 0;
    private float lastLoss = Float.NaN;

    public LossPanel() {
        setBackground(Color.WHITE);
        setPreferredSize(new Dimension(320, 300));
    }

    public void clear() {
        count = 0;
        stepsPerPoint = 1;
        bucketSum = 0;
        bucketCount = 0;
        totalSteps = 0;
        lastLoss = Float.NaN;
        repaint();
    }

    public void add(float[] losses) {
        for (float loss : losses) {
            totalSteps++;
            lastLoss = loss;
            bucketSum += loss;
            bucketCount++;
            if (bucketCount == stepsPerPoint) {
                append(bucketSum / bucketCount);
                bucketSum = 0;
                bucketCount = 0;
            }
        }
        repaint();
    }

    private void append(float value) {
        if (count == points.length) {
            points = Arrays.copyOf(points, points.length * 2);
        }
        points[count++] = value;
        if (count > MAX_POINTS) {
            for (int i = 0; i < count / 2; i++) {
                points[i] = (points[2 * i] + points[2 * i + 1]) / 2;
            }
            count /= 2;
            stepsPerPoint *= 2;
        }
    }

    @Override
    protected void paintComponent(Graphics g0) {
        super.paintComponent(g0);
        Graphics2D g = (Graphics2D) g0.create();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

        int w = getWidth() - LEFT - RIGHT;
        int h = getHeight() - TOP - BOTTOM;

        g.setFont(getFont().deriveFont(Font.BOLD, 14f));
        g.setColor(Colors.TEXT);
        g.drawString(Float.isNaN(lastLoss) ? "Loss" : "Loss  " + (lastLoss >= 1e-4f ? String.format("%.5f", lastLoss) : String.format("%.2e", lastLoss)), LEFT, 20);

        g.setColor(Colors.MUTED);
        g.drawRect(LEFT, TOP, w, h);
        if (count < 2) {
            g.dispose();
            return;
        }

        // logarithmische Achse: zwischen der kleinsten und größten Zehnerpotenz der Daten
        float min = Float.MAX_VALUE, max = 0;
        for (int i = 0; i < count; i++) {
            float v = Math.max(points[i], 1e-15f);
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        double logMin = Math.floor(Math.log10(min));
        double logMax = Math.ceil(Math.log10(max));
        if (logMax == logMin) {
            logMax++;
        }

        g.setFont(getFont().deriveFont(11f));
        for (double e = logMin; e <= logMax; e++) {
            int y = (int) (TOP + h - (e - logMin) / (logMax - logMin) * h);
            g.setColor(new Color(235, 235, 235));
            g.drawLine(LEFT + 1, y, LEFT + w - 1, y);
            g.setColor(Colors.MUTED);
            String label = e >= 0 ? String.valueOf((long) Math.pow(10, e)) : "1e" + (int) e;
            g.drawString(label, LEFT - 6 - g.getFontMetrics().stringWidth(label), y + 4);
        }
        g.drawString("Schritt " + totalSteps, LEFT + w - g.getFontMetrics().stringWidth("Schritt " + totalSteps),
                TOP + h + 18);
        g.drawString("0", LEFT, TOP + h + 18);

        Path2D path = new Path2D.Double();
        for (int i = 0; i < count; i++) {
            double x = LEFT + i / (double) (count - 1) * w;
            double v = Math.log10(Math.max(points[i], 1e-15f));
            double y = TOP + h - (v - logMin) / (logMax - logMin) * h;
            if (i == 0) {
                path.moveTo(x, y);
            } else {
                path.lineTo(x, y);
            }
        }
        g.setStroke(new BasicStroke(1.6f));
        g.setColor(Colors.NEGATIVE);
        g.draw(path);
        g.dispose();
    }
}
