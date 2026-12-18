package de.lorenz.nn.viz;

import javax.swing.JPanel;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;

/** Gemeinsame Basis für die Netz-Ansichten. */
public abstract class VizPanel extends JPanel {

    protected Snapshot snapshot;
    protected Animation animation;
    protected int sample;

    protected VizPanel() {
        setBackground(Color.WHITE);
    }

    public void show(Snapshot snapshot, Animation animation, int sample) {
        this.snapshot = snapshot;
        this.animation = animation;
        this.sample = Math.min(sample, snapshot.batchSize() - 1);
        repaint();
    }

    @Override
    protected final void paintComponent(Graphics g) {
        super.paintComponent(g);
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        if (snapshot == null) {
            g2.setColor(Colors.MUTED);
            g2.setFont(getFont().deriveFont(16f));
            g2.drawString("Warte auf den ersten Trainingsschritt …", 30, 40);
        } else {
            paintNetwork(g2);
            paintPhase(g2);
        }
        g2.dispose();
    }

    protected abstract void paintNetwork(Graphics2D g);

    private void paintPhase(Graphics2D g) {
        g.setFont(getFont().deriveFont(Font.BOLD, 15f));
        g.setColor(animation.isBackward() ? Colors.GRAD_NEGATIVE.darker() : Colors.TEXT);
        g.drawString(animation.phaseText(snapshot.layerNames()), 20, 24);
    }

    /** Text zentriert um (x, y) zeichnen. */
    protected static void centerText(Graphics2D g, String text, double x, double y) {
        int w = g.getFontMetrics().stringWidth(text);
        int h = g.getFontMetrics().getAscent();
        g.drawString(text, (float) (x - w / 2.0), (float) (y + h / 2.0 - 2));
    }

    /** Kurze Formel unter dem Spaltennamen. */
    protected static String formula(String layerName) {
        return switch (layerName) {
            case "Eingabe" -> "x";
            case "Linear" -> "x · W + b";
            case "ReLU" -> "max(0, x)";
            case "Tanh" -> "tanh(x)";
            case "Sigmoid" -> "σ(x) = 1 / (1 + e^(−x))";
            default -> "";
        };
    }

    /** Weich beschleunigen und abbremsen statt gleichmäßig: wirkt flüssiger. */
    protected static double ease(double t) {
        t = Math.max(0, Math.min(1, t));
        return t * t * (3 - 2 * t);
    }

    protected static double lerp(double a, double b, double t) {
        return a + (b - a) * t;
    }
}
