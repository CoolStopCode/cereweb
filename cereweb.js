export async function jsonToNetwork(filePath) {
    const response = await fetch(filePath);
    const jsonData = await response.json();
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
  
  export function networkToJson(network) {
    const neuronsData = [];
  
    for (let i = 0; i < network.neurons.length; i++) {
      const neuron = network.neurons[i];
      const connectionsData = [];
  
      for (let j = 0; j < neuron.connections.length; j++) {
        const connection = neuron.connections[j];
        const sourceIndex = network.neurons.indexOf(connection.source);
  
        connectionsData.push({
          source: sourceIndex,
          weight: connection.weight,
        });
      }
  
      neuronsData.push({
        bias: neuron.bias,
        role: neuron.role,
        connections: connectionsData,
      });
    }
  
    return JSON.stringify({ neurons: neuronsData }, null, 2);
  }
  
  export function layersToNetwork(layer_sizes) {
    let neurons = [];
    let previousLayer = [];
  
    for (let i = 0; i < layer_sizes.length; i++) {
      let currentLayer = [];
      let role = i === 0 ? 0 : i === layer_sizes.length - 1 ? 2 : 1;
  
      for (let j = 0; j < layer_sizes[i]; j++) {
        let bias = role === 0 ? 0 : (Math.random() * 2 - 1) * 0.5;
        let connections = [];
  
        for (let k = 0; k < previousLayer.length; k++) {
          let weight = (Math.random() * 2 - 1) * 0.5;
          connections.push(new Connection(previousLayer[k], weight));
        }
  
        let neuron = new Neuron(connections, bias, role);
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
        neuron.gradient = error * neuron.getDerivative();
        output_i++;
      }
  
      for (let i = this.neurons.length - 1; i >= 0; i--) {
        let neuron = this.neurons[i];
        if (neuron.role === 0) continue;
  
        for (let j = 0; j < neuron.connections.length; j++) {
          let connection = neuron.connections[j];
          if (connection.source.role === 0) continue;
          connection.source.gradient += connection.weight * neuron.gradient;
        }
  
        if (neuron.role === 2) continue;
        neuron.gradient *= neuron.getDerivative();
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
    constructor(connections, bias, role) {
      this.connections = connections;
      this.bias = bias;
      this.role = role;
      this.output = null;
      this.sum = 0;
      this.gradient = 0;
    }
  
    getOutput() {
      if (this.output == null) {
        if (this.role === 0) {
          return this.output;
        }
  
        this.sum = 0;
        for (const connection of this.connections) {
          this.sum += connection.getValue();
        }
        this.sum += this.bias;
  
        if (this.role === 1) {
          this.output = Math.max(0.1 * this.sum, this.sum); // leakyReLu
        }
        if (this.role === 2) {
          this.output = 1 / (1 + Math.exp(-this.sum)); // sigmoid
        }
      }
  
      return this.output;
    }
  
    getDerivative() {
      if (this.role === 0) {
        return 0;
      }
      if (this.role === 1) {
        return this.sum > 0 ? 1 : 0.1; // leakyReLu
      }
      if (this.role === 2) {
        return Math.exp(-this.sum) / Math.pow(1 + Math.exp(-this.sum), 2); // sigmoid
      }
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
  