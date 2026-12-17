import { getActivation, getDerivative } from "./activations";

class Network {
  layers: Layer[];

  forward(inputs : Float32Array): Float32Array {
    this.layers[0].outputs = inputs
    for (let layer of this.layers) {
      
    }   
    return this.layers[this.layers.length - 1].outputs
  }

  backpropagate(inputs : Float32Array, expected_outputs : Float32Array): void {

  }
}

class Layer {
  activation: ActivationFn;
  d_activation: ActivationFn;
  weights: Float32Array;
  biases: Float32Array;

  forward(inputs: Float32Array): Float32Array {
    let outputs: Float32Array = new Float32Array(this.biases.length);
    for (let i = 0; i < outputs.length; i++) {
      for (let j = 0; j < inputs.length; j++) {
        outputs[i] += inputs[j] * this.weights[(i * inputs.length) + j];
      }
      outputs[i] += this.biases[i];
      outputs[i] = this.activation(outputs[i]);
    }
    return outputs;
  }
}