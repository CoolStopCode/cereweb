export type ActivationFn = (x: number) => number;

export interface Activation {
  name: string;
  fn: ActivationFn;
  dFn: ActivationFn;
}

export const activations: Record<string, Activation> = {
  linear: { name: "linear", fn: (x) => x, dFn: () => 1 },
  sigmoid: {
    name: "sigmoid",
    fn: (x) => 1 / (1 + Math.exp(-x)),
    dFn: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); },
  },
  tanh: {
    name: "tanh",
    fn: (x) => Math.tanh(x),
    dFn: (x) => 1 - Math.tanh(x) ** 2,
  },
  relu: { name: "relu", fn: (x) => Math.max(0, x), dFn: (x) => (x > 0 ? 1 : 0) },
  leakyRelu: { name: "leakyRelu", fn: (x) => (x > 0 ? x : 0.01 * x), dFn: (x) => (x > 0 ? 1 : 0.01) },
  softplus: {
    name: "softplus",
    fn: (x) => (x > 20 ? x : Math.log1p(Math.exp(x))),
    dFn: (x) => 1 / (1 + Math.exp(-x)),
  },
  elu: {
    name: "elu",
    fn: (x) => (x > 0 ? x : Math.exp(x) - 1),
    dFn: (x) => (x > 0 ? 1 : Math.exp(x)),
  },
  selu: {
    name: "selu",
    fn: (x) => {
      const a = 1.6732632423543772848170429916717;
      const s = 1.0507009873554804934193349852946;
      return s * (x > 0 ? x : a * (Math.exp(x) - 1));
    },
    dFn: (x) => {
      const a = 1.6732632423543772848170429916717;
      const s = 1.0507009873554804934193349852946;
      return s * (x > 0 ? 1 : a * Math.exp(x));
    },
  },
  siren: {
    name: "siren",
    fn: (x) => Math.sin(30 * x),
    dFn: (x) => 30 * Math.cos(30 * x),
  },
};

export function getActivation(name: string): ActivationFn {
  const act = activations[name];
  if (!act) throw new Error(`Unknown activation: ${name}`);
  return act.fn;
}

export function getDerivative(name: string): ActivationFn {
  const act = activations[name];
  if (!act) throw new Error(`Unknown activation: ${name}`);
  return act.dFn;
}   