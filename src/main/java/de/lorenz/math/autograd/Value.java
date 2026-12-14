package de.lorenz.math.autograd;

import lombok.AccessLevel;
import lombok.Getter;
import lombok.RequiredArgsConstructor;
import lombok.experimental.FieldDefaults;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

@FieldDefaults(level = AccessLevel.PRIVATE)
public class Value {

    @Getter
    double data;
    @Getter
    double grad = 0.00;


    private List<Value> parents = List.of();
    private Runnable backwardStep = () -> {
    };


    public Value(double data) {
        this.data = data;
    }


    public Value add(Value v) {
        Value out = new Value(this.data + v.data);
        out.parents = List.of(this, v);

        out.backwardStep = () -> {
            this.grad += out.grad;
            v.grad += out.grad;
        };
        return out;
    }

    public Value mul(Value v) {
        Value out = new Value(this.data * v.data);
        out.parents = List.of(this, v);

        out.backwardStep = () -> {
            this.grad += v.data * out.grad;
            v.grad += this.data * out.grad;
        };
        return out;
    }

    public Value pow(double v) {
        Value out = new Value(Math.pow(this.data, v));
        out.parents = List.of(this);

        out.backwardStep = () -> {
            this.grad += v * Math.pow(this.data, v - 1) * out.grad;
        };
        return out;
    }

    public void zeroGrad() {
        this.grad = 0.00;
    }

    //standardform des Gradientenabstiegs
    public void step(double learningRate) {
        this.data -= learningRate * grad;
    }

    private static void buildTopo(Value v, List<Value> topo, Set<Value> visited) {
        if (visited.contains(v)) return;

        visited.add(v);
        for (Value parent : v.parents) {
            buildTopo(parent, topo, visited);
        }
        topo.add(v);
    }

    public void backward() {
        List<Value> topo = new ArrayList<>();
        Set<Value> visited = new HashSet<>();
        buildTopo(this, topo, visited);

        this.grad = 1;
        for (int i = topo.size() - 1; i >= 0; i--) {
            topo.get(i).backwardStep.run();
        }
    }

    public Value exp() {
        Value out = new Value(Math.exp(this.data));
        out.parents = List.of(this, this);
        out.backwardStep = () -> {
            this.grad += out.data * out.grad;
        };
        return out;
    }


    public Value tanh() {
        Value out = new Value(Math.tanh(this.data));
        out.parents = List.of(this, this);
        out.backwardStep = () -> {
            this.grad += (1 - out.data * out.data) * out.grad;
        };
        return out;
    }

    public Value relu() {
        Value out = new Value(Math.max(0, data));
        out.parents = List.of(this, this);
        out.backwardStep = () -> {
            this.grad += (this.data > 0 ? 1 : 0) * out.grad;
        };
        return out;
    }

    public Value sigmoid() {
        Value out = new Value(1 / (1 + Math.exp(-data)));
        out.parents = List.of(this, this);
        out.backwardStep = () -> {
            this.grad += out.data * (1 - out.data) * out.grad;
        };
        return out;
    }

    public Value neg(){
        return this.mul(new Value(-1));
    }

    public Value sub(Value v) {
        return this.add(v.neg());
    }

    public Value div (Value v) {
        return this.mul(v.pow(-1));
    }

    public Value add(double d) { return add(new Value(d)); }
    public Value sub(double d) { return sub(new Value(d)); }
    public Value mul(double d) { return mul(new Value(d)); }
    public Value div(double d) { return div(new Value(d)); }

    @Override
    public String toString() {
        return "Value(data=" + data + ", grad=" + grad + ")";
    }
}
