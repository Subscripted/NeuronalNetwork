package de.lorenz.nn.viz;

import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSlider;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.UIManager;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.event.ActionEvent;
import java.util.function.Supplier;

/**
 * Fenster, das ein Netz beim Lernen zeigt: Werte laufen vorwärts, Gradienten laufen zurück.
 * Starten: main() ausführen (Arbeitsverzeichnis = Projektordner, damit data/mnist_train.csv gefunden wird).
 *
 * Tastatur: Leertaste = Play/Pause, Pfeil rechts = ein Schritt, Pfeil links/hoch/runter = anderes Beispiel.
 */
public class VizApp extends JFrame {

    private static final String XOR = "XOR (2-4-1)";
    private static final String MNIST = "MNIST (784-128-10)";

    private final NetworkPanel networkPanel = new NetworkPanel();
    private final MnistPanel mnistPanel = new MnistPanel();
    private final MnistNeuronPanel mnistNeuronPanel = new MnistNeuronPanel();
    private final javax.swing.JTabbedPane mnistTabs = new javax.swing.JTabbedPane();
    private final LossPanel lossPanel = new LossPanel();
    private final CardLayout cards = new CardLayout();
    private final JPanel center = new JPanel(cards);

    private final JComboBox<String> scenarioBox = new JComboBox<>(new String[]{XOR, MNIST});
    private final JButton playButton = new JButton("Play");
    private final JButton stepButton = new JButton("Schritt");
    private final JButton resetButton = new JButton("Neu starten");
    private final JSlider durationSlider = new JSlider(0, 3000, 1500);
    private final JLabel durationLabel = new JLabel();
    private final JLabel sampleLabel = new JLabel();
    private final javax.swing.JCheckBox holdBox = new javax.swing.JCheckBox("Bild festhalten");
    private final JButton previousButton = new JButton("◀");
    private final JButton nextButton = new JButton("▶");
    private final JLabel stepLabel = new JLabel("Schritt –");
    private final JLabel lossLabel = new JLabel(" ");
    private final JLabel epochLabel = new JLabel(" ");
    private final JLabel resultsLabel = new JLabel(" ");
    private final java.util.Deque<String> results = new java.util.ArrayDeque<>();
    private final javax.swing.JSpinner epochSpinner = new javax.swing.JSpinner(
            new javax.swing.SpinnerNumberModel(5, 0, 100000, 1));
    private final JLabel statusLabel = new JLabel(" ");

    private Trainer trainer;
    private Scenario scenario;
    private Snapshot previous;          // für das Überblenden zum neuen Snapshot
    private Snapshot displayed;
    private static final int BLEND_MS = 180;
    private VizPanel activePanel = networkPanel;
    private Snapshot current;
    private long animationStart;
    private long animationDuration;
    private int sample = 0;

    public VizApp() {
        super("Neuronales Netz – vorwärts und rückwärts");
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        setLayout(new BorderLayout());

        center.add(networkPanel, XOR);
        mnistTabs.addTab("Neuronen", mnistNeuronPanel);
        mnistTabs.addTab("Schichten & Gewichte", mnistPanel);
        mnistTabs.addChangeListener(e -> {
            activePanel = (VizPanel) mnistTabs.getSelectedComponent();
            refresh();
        });
        center.add(mnistTabs, MNIST);
        add(center, BorderLayout.CENTER);
        add(buildSidebar(), BorderLayout.EAST);
        add(buildControls(), BorderLayout.SOUTH);
        bindKeys();

        // 30 Bilder pro Sekunde: Animation des aktuellen Snapshots weiterlaufen lassen
        new Timer(16, e -> refresh()).start();   // ~60 Bilder pro Sekunde

        setSize(1500, 920);
        setLocationRelativeTo(null);
        startScenario();
    }

    // ---------- Aufbau ----------

    private JComponent buildControls() {
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 10, 8));
        bar.setBorder(BorderFactory.createMatteBorder(1, 0, 0, 0, UIManager.getColor("Separator.foreground")));

        bar.add(new JLabel("Netz:"));
        bar.add(scenarioBox);
        bar.add(Box.createHorizontalStrut(10));
        bar.add(playButton);
        bar.add(stepButton);
        bar.add(resetButton);
        bar.add(Box.createHorizontalStrut(10));

        bar.add(new JLabel("Epochen:"));
        epochSpinner.setPreferredSize(new Dimension(70, 26));
        epochSpinner.setToolTipText("Nach so vielen Epochen anhalten, 0 = endlos");
        bar.add(epochSpinner);
        bar.add(Box.createHorizontalStrut(10));

        bar.add(new JLabel("Animation:"));
        durationSlider.setPreferredSize(new Dimension(180, 30));
        bar.add(durationSlider);
        durationLabel.setPreferredSize(new Dimension(190, 20));
        bar.add(durationLabel);
        bar.add(Box.createHorizontalStrut(10));

        bar.add(new JLabel("Beispiel:"));
        bar.add(previousButton);
        sampleLabel.setPreferredSize(new Dimension(70, 20));
        sampleLabel.setHorizontalAlignment(JLabel.CENTER);
        bar.add(sampleLabel);
        bar.add(nextButton);
        holdBox.setToolTipText("Immer dieses Beispiel zeigen, während weiter trainiert wird");
        bar.add(holdBox);

        scenarioBox.addActionListener(e -> startScenario());
        resetButton.addActionListener(e -> startScenario());
        playButton.addActionListener(e -> togglePlay());
        stepButton.addActionListener(e -> singleStep());
        durationSlider.addChangeListener(e -> updateDuration());
        epochSpinner.addChangeListener(e -> {
            if (trainer != null) {
                trainer.setMaxEpochs((Integer) epochSpinner.getValue());
            }
        });
        previousButton.addActionListener(e -> changeSample(-1));
        nextButton.addActionListener(e -> changeSample(+1));
        holdBox.addActionListener(e -> updateFocus());

        updateDuration();
        updateSampleLabel();
        return bar;
    }

    private JComponent buildSidebar() {
        JPanel side = new JPanel(new BorderLayout());
        side.setPreferredSize(new Dimension(330, 0));
        side.setBorder(BorderFactory.createMatteBorder(0, 1, 0, 0, UIManager.getColor("Separator.foreground")));

        JPanel info = new JPanel();
        info.setLayout(new BoxLayout(info, BoxLayout.Y_AXIS));
        info.setBorder(BorderFactory.createEmptyBorder(12, 12, 4, 12));
        stepLabel.setFont(stepLabel.getFont().deriveFont(Font.BOLD, 16f));
        info.add(stepLabel);
        info.add(Box.createVerticalStrut(4));
        info.add(epochLabel);
        info.add(Box.createVerticalStrut(4));
        info.add(lossLabel);
        info.add(Box.createVerticalStrut(6));
        info.add(statusLabel);
        info.add(Box.createVerticalStrut(10));
        info.add(resultsLabel);
        info.add(Box.createVerticalStrut(12));
        info.add(new JLabel("<html><body style='width:220px'>"
                + "<b>So liest du das:</b><br>"
                + "1. <b>Vorwärts</b>: Die Eingabe läuft Spalte für Spalte nach rechts. "
                + "Jede Spalte ist die Ausgabe eines Moduls.<br>"
                + "2. Am Ende wird der <b>Loss</b> berechnet.<br>"
                + "3. <b>Rückwärts</b>: Der Gradient läuft von rechts nach links zurück. "
                + "Er sagt, in welche Richtung sich jeder Wert ändern müsste, damit der Loss kleiner wird.<br>"
                + "4. Der <b>Optimizer</b> verschiebt die Gewichte ein Stück gegen ihren Gradienten."
                + "</body></html>"));

        side.add(info, BorderLayout.NORTH);
        side.add(lossPanel, BorderLayout.CENTER);
        return side;
    }

    private void bindKeys() {
        JComponent root = getRootPane();
        bindKey(root, "SPACE", "play", this::togglePlay);
        bindKey(root, "RIGHT", "step", this::singleStep);
        bindKey(root, "LEFT", "previous", () -> changeSample(-1));
        bindKey(root, "UP", "previous2", () -> changeSample(-1));
        bindKey(root, "DOWN", "next", () -> changeSample(+1));
    }

    private static void bindKey(JComponent root, String key, String name, Runnable action) {
        root.getInputMap(JComponent.WHEN_IN_FOCUSED_WINDOW).put(KeyStroke.getKeyStroke(key), name);
        root.getActionMap().put(name, new AbstractAction() {
            @Override
            public void actionPerformed(ActionEvent e) {
                action.run();
            }
        });
    }

    // ---------- Steuerung ----------

    private void startScenario() {
        if (trainer != null) {
            trainer.stop();
        }
        String choice = (String) scenarioBox.getSelectedItem();
        Supplier<Scenario> factory = MNIST.equals(choice) ? MnistScenario::new : XorScenario::new;
        activePanel = MNIST.equals(choice) ? (VizPanel) mnistTabs.getSelectedComponent() : networkPanel;
        cards.show(center, choice);

        current = null;
        sample = 0;
        lossPanel.clear();
        stepLabel.setText("Schritt –");
        epochLabel.setText(" ");
        lossLabel.setText(" ");
        results.clear();
        resultsLabel.setText(" ");
        updateSampleLabel();

        scenario = factory.get();
        holdBox.setSelected(false);
        previousButton.setEnabled(true);
        nextButton.setEnabled(true);
        previous = null;
        displayed = null;
        epochSpinner.setValue(scenario.defaultEpochs());
        trainer = new Trainer(scenario, this::onSnapshot, this::setStatus, this::onEpoch);
        trainer.setDelayMs(durationSlider.getValue());
        trainer.setMaxEpochs(scenario.defaultEpochs());
        trainer.start();
        trainer.step();                 // ein erster Schritt, damit sofort etwas zu sehen ist
        playButton.setText("Play");
    }

    private void togglePlay() {
        if (trainer.isPaused()) {
            trainer.play();
            playButton.setText("Pause");
            setStatus("Training läuft …");
        } else {
            trainer.pause();
            playButton.setText("Play");
            setStatus("Pausiert – Schritt oder Pfeil rechts für einen einzelnen Schritt");
        }
    }

    private void singleStep() {
        if (!trainer.isPaused()) {
            togglePlay();
        }
        trainer.step();
    }

    private void updateDuration() {
        int ms = durationSlider.getValue();
        durationLabel.setText(ms == 0
                ? "aus (volle Geschwindigkeit)"
                : String.format("%.1f s pro Schritt", ms / 1000.0));
        if (trainer != null) {
            trainer.setDelayMs(ms);
        }
    }

    /** Statuszeile mit Zeilenumbruch, damit nichts abgeschnitten wird. */
    private void setStatus(String text) {
        statusLabel.setText("<html><body style='width:220px'>" + text + "</body></html>");
    }

    /** Läuft im Swing-Thread, wenn eine Epoche fertig ist. */
    private void onEpoch(Trainer.EpochResult result) {
        results.addLast(String.format("Epoche %d: Test %.2f %%", result.epoch(), result.accuracy()));
        if (results.size() > 10) {
            results.removeFirst();      // nur die letzten 10 anzeigen
        }
        resultsLabel.setText("<html><b>Genauigkeit</b><br>" + String.join("<br>", results) + "</html>");
        if (result.finished()) {
            playButton.setText("Play");
            setStatus(String.format("Fertig nach %d Epochen – Test %.2f %%. "
                    + "Für mehr Epochen oben die Zahl erhöhen und Play drücken.", result.epoch(), result.accuracy()));
        } else if (!trainer.isPaused()) {
            setStatus("Training läuft …");
        }
    }

    /** „Bild festhalten“ an- oder ausschalten: das gerade gezeigte Beispiel wird an den Trainer übergeben. */
    private void updateFocus() {
        boolean hold = holdBox.isSelected();
        previousButton.setEnabled(!hold);
        nextButton.setEnabled(!hold);
        if (!hold || current == null) {
            trainer.setFocus(null);
            return;
        }
        float[] input = current.row(current.values(), 0, sample);
        int label = current.labels() != null ? current.labels()[sample] : -1;
        float[] target = null;
        if (current.targets() != null) {
            int w = current.width(current.columns() - 1);
            target = java.util.Arrays.copyOfRange(current.targets(), sample * w, sample * w + w);
        }
        trainer.setFocus(scenario.single(input, label, target));
        setStatus("Bild festgehalten – es wird weiter mit allen Daten trainiert, angezeigt wird nur dieses Beispiel");
    }

    private void changeSample(int delta) {
        if (current == null) {
            return;
        }
        int n = current.batchSize();
        sample = (sample + delta + n) % n;
        updateSampleLabel();
        refresh();
    }

    private void updateSampleLabel() {
        int n = current == null ? 0 : current.batchSize();
        sampleLabel.setText(n == 0 ? "–" : (sample + 1) + " / " + n);
    }

    // ---------- Snapshots anzeigen ----------

    /** Läuft im Swing-Thread (der Trainer schickt über invokeLater). */
    private void onSnapshot(Snapshot snapshot) {
        previous = displayed;   // vom gerade sichtbaren Zustand aus weich überblenden
        current = snapshot;
        if (sample >= snapshot.batchSize()) {
            sample = 0;
        }
        lossPanel.add(snapshot.newLosses());
        stepLabel.setText("Epoche " + snapshot.epoch()
                + (trainer.getMaxEpochs() > 0 && snapshot.epoch() <= trainer.getMaxEpochs()
                ? " / " + trainer.getMaxEpochs() : ""));
        epochLabel.setText("Schritt " + snapshot.stepInEpoch() + " / " + snapshot.stepsPerEpoch()
                + "   (insgesamt " + snapshot.step() + ")");
        lossLabel.setText("Loss " + (snapshot.loss() >= 1e-4f
                ? String.format("%.5f", snapshot.loss()) : String.format("%.2e", snapshot.loss())));
        updateSampleLabel();

        animationStart = System.currentTimeMillis();
        int ms = durationSlider.getValue();
        // im Play-Modus etwas kürzer als die Wartezeit, damit die Animation fertig ist, bevor der nächste kommt
        animationDuration = trainer.isPaused() ? ms : (long) (ms * 0.9);
        refresh();
    }

    private void refresh() {
        if (current == null) {
            return;
        }
        double progress = animationDuration == 0
                ? 1
                : Math.min(1, (System.currentTimeMillis() - animationStart) / (double) animationDuration);
        // Ohne Animation (volle Geschwindigkeit) und mit festgehaltenem Bild: weich zum neuen Stand überblenden,
        // statt bei jedem Snapshot zu springen. Bei wechselnden Bildern wäre Überblenden sinnlos.
        Snapshot shown = current;
        if (animationDuration == 0 && holdBox.isSelected() && previous != null
                && previous.batchSize() == current.batchSize()) {
            float t = (float) ease((System.currentTimeMillis() - animationStart) / (double) BLEND_MS);
            shown = Snapshot.blend(previous, current, t);
        }
        displayed = shown;
        activePanel.show(shown, new Animation(current.columns() - 1, progress), sample);
    }

    private static double ease(double t) {
        t = Math.max(0, Math.min(1, t));
        return t * t * (3 - 2 * t);
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> new VizApp().setVisible(true));
    }
}
