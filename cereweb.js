const Role = {
    INPUT: 0,
    HIDDEN: 1,
    OUTPUT: 2,
  };
  
  const activations = [
    {
      // Linear
      function(x) {
        return x;
      },
      derivative(x) {
        return 1;
      },
    },
    {
      // Sigmoid
      function(x) {
        return 1 / (1 + Math.exp(-x));
      },
      derivative(x) {
        const s = 1 / (1 + Math.exp(-x));
        return s * (1 - s);
      },
    },
    {
      // Tanh
      function(x) {
        return Math.tanh(x);
      },
      derivative(x) {
        const t = Math.tanh(x);
        return 1 - t * t;
      },
    },
    {
      // ReLU
      function(x) {
        return Math.max(0, x);
      },
      derivative(x) {
        return x > 0 ? 1 : 0;
      },
    },
    {
      // Leaky ReLU
      function(x, alpha = 0.01) {
        return x > 0 ? x : alpha * x;
      },
      derivative(x, alpha = 0.01) {
        return x > 0 ? 1 : alpha;
      },
    },
    {
      // Softplus
      function(x) {
        return x > 20 ? x : Math.log1p(Math.exp(x));
      },
      derivative(x) {
        return 1 / (1 + Math.exp(-x));
      },
    },
    {
      // ELU
      function(x, alpha = 1.0) {
        return x > 0 ? x : alpha * (Math.exp(x) - 1);
      },
      derivative(x, alpha = 1.0) {
        return x > 0 ? 1 : alpha * Math.exp(x);
      },
    },
    {
      // SELU
      function(x) {
        const alpha = 1.6732632423543772848170429916717;
        const scale = 1.0507009873554804934193349852946;
        return scale * (x > 0 ? x : alpha * (Math.exp(x) - 1));
      },
      derivative(x) {
        const alpha = 1.6732632423543772848170429916717;
        const scale = 1.0507009873554804934193349852946;
        return scale * (x > 0 ? 1 : alpha * Math.exp(x));
      },
    },
    {
      // SIREN
      function(x, omega0 = 30.0) {
        return Math.sin(omega0 * x);
      },
      derivative(x, omega0 = 30.0) {
        return omega0 * Math.cos(omega0 * x);
      },
    },
  ];
  
  export function layersToNetwork(layerSizes) {
    const neurons = [];
    let previousLayer = [];
  
    for (let layerIndex = 0; layerIndex < layerSizes.length; layerIndex++) {
      const currentLayer = [];
  
      let role = Role.HIDDEN;
      if (layerIndex === 0) {
        role = Role.INPUT;
      } else if (layerIndex === layerSizes.length - 1) {
        role = Role.OUTPUT;
      }
  
      const activation = role === Role.HIDDEN ? 4 : 1;
      const incomingCount = previousLayer.length;
  
      let weightScale = 0;
      if (incomingCount > 0) {
        weightScale =
          role === Role.HIDDEN
            ? Math.sqrt(6 / incomingCount)
            : Math.sqrt(3 / incomingCount);
      }
  
      for (
        let neuronIndex = 0;
        neuronIndex < layerSizes[layerIndex];
        neuronIndex++
      ) {
        const connections = [];
  
        for (const sourceNeuron of previousLayer) {
          const randomWeight = (Math.random() * 2 - 1) * weightScale;
          connections.push(new Connection(sourceNeuron, randomWeight));
        }
  
        const bias = 0;
        const neuron = new Neuron(connections, bias, role, activation);
  
        neurons.push(neuron);
        currentLayer.push(neuron);
      }
  
      previousLayer = currentLayer;
    }
  
    return new NeuralNetwork(neurons);
  }
  
  export class NeuralNetwork {
    constructor(neurons) {
      this.neurons = neurons;
    }
  
    process(inputs) {
      this.reset();
  
      let i = 0;
      for (let neuron of this.neurons) {
        if (neuron.role === 0) {
          neuron.output = inputs[i];
          i++;
        }
      }
  
      let outputs = [];
      for (const neuron of this.neurons) {
        if (neuron.role === 2) {
          outputs.push(neuron.getOutput());
        }
      }
  
      return outputs;
    }
  
    reset() {
      for (let neuron of this.neurons) {
        neuron.output = null;
        neuron.sum = 0;
        neuron.gradient = 0;
      }
    }
  
    train(inputs, expected_outputs, strength) {
      let network_outputs = this.process(inputs);
  
      let output_i = 0;
      for (let i = 0; i < this.neurons.length; i++) {
        let neuron = this.neurons[i];
        if (neuron.role === 0) continue;
        if (neuron.role === 1) continue;
  
        let error = expected_outputs[output_i] - network_outputs[output_i];
        neuron.gradient = error * neuron.derivative(neuron.sum);
        output_i++;
      }
  
      for (let i = this.neurons.length - 1; i >= 0; i--) {
        let neuron = this.neurons[i];
        if (neuron.role === 0) break;
  
        for (let j = 0; j < neuron.connections.length; j++) {
          let connection = neuron.connections[j];
          if (connection.source.role === 0) continue;
          connection.source.gradient += connection.weight * neuron.gradient;
        }
  
        if (neuron.role === 2) continue;
        neuron.gradient *= neuron.derivative(neuron.sum);
      }
  
      for (let i = 0; i < this.neurons.length; i++) {
        let neuron = this.neurons[i];
        if (neuron.role === 0) continue;
  
        for (let j = 0; j < neuron.connections.length; j++) {
          let connection = neuron.connections[j];
          connection.weight +=
            neuron.gradient * strength * connection.source.output;
        }
  
        neuron.bias += neuron.gradient * strength;
      }
    }
  }
  
  export class Neuron {
    constructor(connections, bias, role, activation) {
      this.connections = connections;
      this.bias = bias;
      this.role = role;
      this.activation = activation;
  
      this.output = null;
      this.sum = 0;
      this.gradient = 0;
    }
  
    getOutput() {
      if (this.output != null) {
        return this.output;
      }
  
      if (this.role === 0) {
        return this.output;
      }
  
      this.sum = 0;
      for (const connection of this.connections) {
        this.sum += connection.getValue();
      }
      this.sum += this.bias;
      this.output = this.function(this.sum);
  
      return this.output;
    }
  
    function(x) {
      return activations[this.activation].function(x);
    }
  
    derivative(x) {
      return activations[this.activation].derivative(x);
    }
  }
  
  export class Connection {
    constructor(source, weight) {
      this.source = source;
      this.weight = weight;
    }
  
    getValue() {
      return this.source.getOutput() * this.weight;
    }
  }
  