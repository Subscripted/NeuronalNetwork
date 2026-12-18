package de.lorenz.nn.viz;

import java.awt.Color;

/** Farbskalen: Werte rot/blau, Gradienten orange/lila. */
public final class Colors {

    public static final Color POSITIVE = new Color(214, 39, 40);
    public static final Color NEGATIVE = new Color(31, 119, 180);
    public static final Color GRAD_POSITIVE = new Color(255, 127, 14);
    public static final Color GRAD_NEGATIVE = new Color(148, 103, 189);
    public static final Color HIDDEN = new Color(232, 232, 232);
    public static final Color TEXT = new Color(40, 40, 40);
    public static final Color MUTED = new Color(120, 120, 120);
    public static final Color HIGHLIGHT = new Color(255, 200, 0);

    private Colors() {
    }

    /** Wert v relativ zu scale: -scale = voll blau, 0 = weiß, +scale = voll rot. */
    public static Color value(float v, float scale) {
        return diverging(v, scale, POSITIVE, NEGATIVE);
    }

    public static Color gradient(float v, float scale) {
        return diverging(v, scale, GRAD_POSITIVE, GRAD_NEGATIVE);
    }

    /** 0 = weiß, 1 = schwarz (für die MNIST-Pixel). */
    public static Color ink(float v) {
        int g = Math.round(255 * (1 - clamp(v, 0, 1)));
        return new Color(g, g, g);
    }

    public static int valueRgb(float v, float scale) {
        return value(v, scale).getRGB();
    }

    public static int gradientRgb(float v, float scale) {
        return gradient(v, scale).getRGB();
    }

    public static Color withAlpha(Color c, int alpha) {
        return new Color(c.getRed(), c.getGreen(), c.getBlue(), alpha);
    }

    public static float maxAbs(float[] values) {
        float max = 0;
        for (float v : values) {
            max = Math.max(max, Math.abs(v));
        }
        return max == 0 ? 1e-6f : max;
    }

    private static Color diverging(float v, float scale, Color pos, Color neg) {
        float t = clamp(scale == 0 ? 0 : v / scale, -1, 1);
        Color target = t >= 0 ? pos : neg;
        float a = Math.abs(t);
        return new Color(
                Math.round(255 + (target.getRed() - 255) * a),
                Math.round(255 + (target.getGreen() - 255) * a),
                Math.round(255 + (target.getBlue() - 255) * a));
    }

    private static float clamp(float v, float min, float max) {
        return Math.max(min, Math.min(max, v));
    }
}
