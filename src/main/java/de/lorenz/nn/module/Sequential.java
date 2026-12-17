package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;

import java.security.KeyStore;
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
