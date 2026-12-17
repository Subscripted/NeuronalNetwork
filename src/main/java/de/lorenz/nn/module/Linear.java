package de.lorenz.nn.module;

import de.lorenz.nn.tensor.Tensor;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

public class Linear extends Module{

    private final Tensor weights;
    private final Tensor bias;


    public Linear(int inFeatures, int outFeatures){
        weights = Tensor.rand(-1, 1, inFeatures, outFeatures);
        bias = Tensor.zeros(1, outFeatures);
    }

    @Override
    public Tensor forward(Tensor input) {
        return input.matmul(weights).addRow(bias);
    }

    @Override
    public Map<String, Tensor> namedParameters(){
        Map<String, Tensor> params = new LinkedHashMap<>();
        params.put("weight", weights);
        params.put("bias", bias);
        return params;
    }
}
