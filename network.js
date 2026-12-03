export async function jsonToNetwork(jsonPath) {
    const jsonData = await loadJSON(jsonPath);
    const data = typeof jsonData === 'string' ? JSON.parse(jsonData) : jsonData;
    const neurons = [];
  
    // Push neurons
    for (let i = 0; i < data.neurons.length; i++) {
      const neuronData = data.neurons[i];
      neurons.push(new Neuron([], neuronData.bias, neuronData.role));
    }
  
    // Link connections
    for (let i = 0; i < data.neurons.length; i++) {
      const neuronData = data.neurons[i];
      for (let j = 0; j < neuronData.connections.length; j++) {
        const connectionData = neuronData.connections[j];
        const sourceNeuron = neurons[connectionData.source];
        neurons[i].connections.push(
          new Connection(sourceNeuron, connectionData.weight)
        );
      }
    }
  
    return new NeuralNetwork(neurons);
  }
  
  async function loadJSON(filePath) {
    const response = await fetch(filePath);
    return await response.json();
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
      }
    }
  }
  
  export class Neuron {
    constructor(connections, bias, role) {
      this.connections = connections;
      this.bias = bias;
      this.role = role;
      this.output = null;
    }
  
    getOutput() {
      if (this.output == null && this.role !== 0) {
        let sum = 0;
        for (const connection of this.connections) {
          sum += connection.getValue();
        }
        sum += this.bias;
  
        if (this.role === 1) {
          this.output = leakyReLu(sum);
        }
        if (this.role === 2) {
          this.output = sigmoid(sum);
        }
      }
  
      return this.output;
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
  
  function leakyReLu(x) {
    return Math.max(0.1 * x, x);
  }
  
  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }
  