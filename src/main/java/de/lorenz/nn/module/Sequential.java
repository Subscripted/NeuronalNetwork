package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;

import java.util.*;

public class Sequential extends Module {

    private final List<Module> modules;

    public Sequential(Module... modules) {
        this.modules = List.of(modules);
    }

    @Override
    public Tensor forward(Tensor input) {
        Tensor output = input;
        for (Module module : modules) {
            output = module.forward(output);
        }
        return output;
    }

    /**
     * Wie forward, gibt aber alle Zwischenergebnisse zurück:
     * Index 0 ist die Eingabe, Index i die Ausgabe von Modul i-1, der letzte Eintrag die Ausgabe des Netzes.
     * Nach loss.backward() steht in jedem dieser Tensoren der Gradient, der dort zurückgeflossen ist.
     */
    public List<Tensor> forwardWithTrace(Tensor input) {
        List<Tensor> trace = new ArrayList<>();
        trace.add(input);
        Tensor output = input;
        for (Module module : modules) {
            output = module.forward(output);
            trace.add(output);
        }
        return trace;
    }

    /** Die Module in Reihenfolge (nicht veränderbar). */
    public List<Module> modules() {
        return modules;
    }

    @Override
    public Map<String, Tensor> namedParameters() {
        Map<String, Tensor> params = new LinkedHashMap<>();
        for (int i = 0; i < modules.size(); i++) {
            String prefix = i + ".";
            modules.get(i).namedParameters()
                    .forEach((name, tensor) -> params.put(prefix + name, tensor));
        }
        return params;
    }
}
