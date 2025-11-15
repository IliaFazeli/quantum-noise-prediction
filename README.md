# Quantum Noise Prediction

This is a small prototype to explore whether a simple QNN (quantum neural network) can be used to predict noise in the expectation values of a small quantum circuit. 
It include:
- Circuit generation and execution with Qiskit Aer (with noisy and ideal simulators) 
- Mitiq ZNE (linear zero noise extrapolation) noise mitigation baseline
- EstimatorQNN + TorchConnector as the QNN
- Classical NN baseline

# Results

While the QNN often seems to slightly correct for the noise, the ZNE and classical NN provide much better mitigations. With classical NN doing even better than ZNE in most cases - it is clear that the data in this system is classical. 

## Quickstart

Create and activate a virtual env, install deps:
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
