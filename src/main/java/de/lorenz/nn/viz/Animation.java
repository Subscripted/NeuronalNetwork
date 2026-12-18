package de.lorenz.nn.viz;

import java.util.List;

/**
 * Wo die Animation eines Snapshots gerade steht.
 * Bei n Spalten gibt es n-1 Übergänge. Die Animation läuft erst alle Übergänge vorwärts
 * (Spalte 0 -> 1 -> ... -> n-1), dann rückwärts (n-1 -> ... -> 0).
 *
 * @param transitions Anzahl Übergänge (Spalten - 1)
 * @param progress    0 = Anfang, 1 = fertig
 */
public record Animation(int transitions, double progress) {

    /** Ab diesem Anteil eines Übergangs gilt das Ziel als erreicht. */
    private static final double ARRIVE = 0.85;

    public static Animation done(int transitions) {
        return new Animation(transitions, 1);
    }

    public boolean isDone() {
        return progress >= 1 || transitions == 0;
    }

    private int segment() {
        int total = 2 * transitions;
        return Math.min((int) (progress * total), total - 1);
    }

    /** Anteil innerhalb des aktuellen Übergangs (0..1). */
    public double fraction() {
        return progress * 2 * transitions - segment();
    }

    public boolean isForward() {
        return !isDone() && segment() < transitions;
    }

    public boolean isBackward() {
        return !isDone() && segment() >= transitions;
    }

    /** Welcher Übergang gerade läuft: Übergang i verbindet Spalte i und i+1. -1 wenn fertig. */
    public int activeTransition() {
        if (isDone()) {
            return -1;
        }
        int s = segment();
        return s < transitions ? s : 2 * transitions - 1 - s;
    }

    /** Ist der Wert in dieser Spalte schon berechnet? */
    public boolean valueVisible(int column) {
        if (isDone() || isBackward() || column == 0) {
            return true;
        }
        int s = segment();
        return column <= s || (column == s + 1 && fraction() >= ARRIVE);
    }

    /** Ist der Gradient in dieser Spalte schon angekommen? */
    public boolean gradientVisible(int column) {
        if (isDone()) {
            return true;
        }
        if (!isBackward()) {
            return false;
        }
        int from = activeTransition() + 1;   // der Gradient wandert von Spalte from nach from-1
        return column >= from || (column == from - 1 && fraction() >= ARRIVE);
    }

    public String phaseText(List<String> names) {
        if (isDone()) {
            return "Fertig – der Optimizer passt jetzt die Gewichte an";
        }
        int t = activeTransition();
        if (isForward()) {
            return "Vorwärts: Werte laufen durch " + names.get(t + 1) + "  (Spalte " + t + " → " + (t + 1) + ")";
        }
        return "Rückwärts: Gradient läuft zurück durch " + names.get(t + 1) + "  (Spalte " + (t + 1) + " → " + t + ")";
    }
}
