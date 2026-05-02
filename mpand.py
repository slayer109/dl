class MPNeuron:
    def __init__(self, threshold, weights):
        self.threshold = threshold
        self.weights = weights

    def process(self, inputs):
        if sum(inputs) >= self.threshold:
            return 1
        return 0

def run_gate(gate_name, neuron, inputs):
    print(f"{gate_name} Gate:")
    for i in inputs:
        print(f"Input: {i} -> Output: {neuron.process(i)}")
    print("-" * 20)

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]


and_neuron = MPNeuron(weights=[1, 1], threshold=2)
or_neuron = MPNeuron(weights=[1, 1], threshold=1)

print(f"AND Gate Weights: {and_neuron.weights}")
print(f"OR Gate Weights:  {or_neuron.weights}")

run_gate("AND", and_neuron, inputs)
run_gate("OR", or_neuron, inputs)