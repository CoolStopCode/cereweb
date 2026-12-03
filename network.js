class NeuralNetwork {
    constructor(jsonInput) {
      const config =
        typeof jsonInput === 'string' ? JSON.parse(jsonInput) : jsonInput;
  
      load(config);
    }
  
    load(config) {
      this.nodes = structuredClone(config.nodes);
    }
  
    process(inputs) {
      reset();
    }
  
    reset() {
      for (node in this.nodes) {
        node.output = null;
      }
    }
  }
  
  class Neuron {
    constructor(connections, bias, role) {
      this.connections = connections;
      this.bias = bias;
      this.role = role;
      this.output = null;
    }
  
    getOutput() {
      if (this.output == null && this.role != 0) {
        let sum = 0;
        for (const connection in this.connections) {
          sum += connection.getValue();
        }
        sum += this.bias;
  
        if (this.role == 1) {
          this.output = leakyReLu(sum);
        }
        if (this.role == 2) {
          this.output = sigmoid(sum);
        }
      }
  
      return this.output;
    }
  }
  
  class Connection {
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
    return 1 / (1 + Math.pow(e, -1 * x));
  }
  