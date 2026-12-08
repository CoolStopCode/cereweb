export const Role = {
  INPUT: 0,
  HIDDEN: 1,
  OUTPUT: 2,
};

export const Activation = {
  LINEAR: 0,
  SIGMOID: 1,
  TANH: 2,
  RELU: 3,
  LEAKYRELU: 4,
  SOFTPLUS: 5,
  ELU: 6,
  SELU: 7,
  SIREN: 8
}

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

export async function brainToNetwork(brain) {
  let data = await brain.text();

  let data_layers = data.split('|')
  let layers = []
  for (let i = 0; i < data_layers.length; i++) {
    let data_layer = data_layers[i].split('_')
    let layer = []
    for (let j = 0; j < data_layer.length; j += 3) {
      let connections_data = data_layer[j + 0].split(',').filter(Boolean).map(Number) // Array of weights
      let connections = connections_data.map(
        (connection_data, k) => new Connection(layers[i - 1][k], connection_data)
      )
      let bias       = Number(data_layer[j + 1])
      let role       = i === 0 ? Role.INPUT : i === data_layers.length - 1 ? Role.OUTPUT : Role.HIDDEN
      let activation = Number(data_layer[j + 2])
      let neuron = new Neuron(connections, bias, role, activation)
      layer.push(neuron)
    }
    layers.push(layer)
  }

  return new NeuralNetwork(layers)
}

export function networkToBrain(network) {
  let layers = [];

  for (const layer of network.layers) {
    let neurons = [];
    for (const neuron of layer) {
      let weights = neuron.connections.map(connection => connection.weight).join(',');
      neurons.push(`${weights}_${neuron.bias}_${neuron.activation}`);
    }
    layers.push(neurons.join('_'));
  }

  return new Blob([layers.join('|')], { type: 'text/plain' });
}  

export function layersToNetwork(layerSizes, hiddenActivation = Activation.SIREN, outputActivation = Activation.SIGMOID) {
  const layers = [];
  let previousLayer = [];

  const isSiren = hiddenActivation === Activation.SIREN;

  for (let layerIndex = 0; layerIndex < layerSizes.length; layerIndex++) {
    const currentLayer = [];

    let role = Role.HIDDEN;
    if (layerIndex === 0) {
      role = Role.INPUT;
    } else if (layerIndex === layerSizes.length - 1) {
      role = Role.OUTPUT;
    }

    const activation =
      role === Role.HIDDEN ? hiddenActivation : outputActivation;

    const incomingCount = previousLayer.length;

    let weightScale = 0;
    if (incomingCount > 0) {
      if (role === Role.HIDDEN) {
        if (isSiren) {
          weightScale =
            layerIndex === 1
              ? 1 / incomingCount
              : Math.sqrt(6 / (5 * incomingCount));
        } else {
          weightScale = Math.sqrt(6 / incomingCount);
        }
      } else {
        weightScale = Math.sqrt(3 / incomingCount);
      }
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
      currentLayer.push(neuron);
    }

    layers.push(currentLayer);
    previousLayer = currentLayer;
  }

  return new NeuralNetwork(layers);
}   

export class NeuralNetwork {
  constructor(layers) {
    this.layers = layers;
  }

  process(inputs) {
    this.reset();

    const inputLayer = this.layers[0];
    const outputLayer = this.layers[this.layers.length - 1];

    for (let i = 0; i < inputLayer.length; i++) {
      const inputNeuron = inputLayer[i]
      const input = inputs[i]
      inputNeuron.output = input;
    }
    
    let outputs = []
    for (const outputNeuron of outputLayer) {
      outputs.push(outputNeuron.getOutput())
    }

    return outputs;
  }

  reset() {
    for (const layer of this.layers) {
      for (const neuron of layer) {
        neuron.output = null;
        neuron.sum = 0;
        neuron.gradient = 0;
      }
    }
  }

  train(inputs, expected_outputs, strength) {
    let network_outputs = this.process(inputs);

    const inputLayer = this.layers[0];
    const middleLayers = this.layers.slice(1, -1)
    const outputLayer = this.layers[this.layers.length - 1];
    const propegationLayers = [...middleLayers, outputLayer]

    for (let i = 0; i < outputLayer.length; i++) { // Calculate output gradients
      const neuron = outputLayer[i];
      let error = expected_outputs[i] - network_outputs[i];
      neuron.gradient = error;
    }

    for (let i = propegationLayers.length - 1; i >= 0; i--) { // Calculate other neuron gradients
      const layer = propegationLayers[i];
      for (let j = 0; j < layer.length; j++) {
        const neuron = layer[j];
        neuron.gradient *= neuron.derivative(neuron.sum);
        for (let k = 0; k < neuron.connections.length; k++) {
          const connection = neuron.connections[k];
          connection.source.gradient += connection.weight * neuron.gradient;
        }
      }
    }

    for (let i = 0; i < propegationLayers.length; i++) { // Adjust network
      const layer = propegationLayers[i];
      for (let j = 0; j < layer.length; j++) {
        const neuron = layer[j];
        for (let k = 0; k < neuron.connections.length; k++) {
          const connection = neuron.connections[k];
          connection.weight += neuron.gradient * connection.source.output * strength;
        }
        neuron.bias += neuron.gradient * strength;
      }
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

    if (this.role == Role.INPUT) {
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
