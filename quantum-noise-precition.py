# Quantum Noise Prediction Prototype 
# ===============================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer.primitives import EstimatorV2 as Estimator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.quantum_info import Statevector, Pauli, SparsePauliOp
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

# ==========================================
# STEP 1: Setup noise and simulators
# ==========================================

n_features = 2 # Noisy expectation + depth 
n_qubits = 4  # One qubit per feature as needed for QNN, but also used for sampling circuits (can be varied)
np.random.seed(22) # For reproducibility
torch.manual_seed(22)
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ['ry', 'rz', 'rx', 'id','u'])
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.02, 2), ['cx']) # Relatively high error
observable = SparsePauliOp.from_list([("Z" + "I"*(n_qubits - 1), 1)])  # Measuring <Z> on only first qubit, resulting in a value in [-1, 1]


estimator_noisy = Estimator(options={"run_options": {"noise_model": noise_model}})
estimator_ideal = Estimator()

def execute_noisy_expectation(circuit: QuantumCircuit) -> float:
    """Run circuit on noisy simulator and return expectation value."""
    job = estimator_noisy.run([(circuit, observable, [])])
    result = job.result()
    noisy_value = float(result[0].data.evs)
    return noisy_value

def execute_ideal_expectation(circuit: QuantumCircuit) -> float:
    """Run circuit on noiseless simulator and return expectation value."""
    job = estimator_ideal.run([(circuit, observable, [])])
    result = job.result()
    ideal_value = float(result[0].data.evs)
    return ideal_value

# ==========================================
# STEP 2: Generate random small circuits either parametrically or randomly
# ==========================================

def random_circuit(n_qubits, depth):
    qc = QuantumCircuit(n_qubits)
    for _ in range(depth):
        for q in range(n_qubits):
            theta = np.random.uniform(0, 2*np.pi)
            phi = np.random.uniform(0, 2*np.pi)
            qc.u(theta, phi, 0, q)
        if n_qubits > 1:
            qc.cx(0, np.random.randint(1, n_qubits))
    return qc

# ==========================================
# STEP 3: Mitigated expectation as benchmark (MITIQ ZNE)
# ==========================================

from mitiq import zne
from mitiq.zne.scaling import fold_global
from mitiq.zne.inference import LinearFactory
from mitiq.interface.mitiq_qiskit import qiskit_utils

def mitigated_expectation(circuit: QuantumCircuit) -> float:
    """Use Mitiq ZNE (Linear extrapolation) to mitigate noise."""
    
    mitiq_circuit = circuit
    
    # Define executor: runs circuit on noisy simulator, measures <Z>
    def executor(circ) -> float:
        qiskit_circ = circ
        return execute_noisy_expectation(qiskit_circ)
    
    factory = LinearFactory(scale_factors=[1.0, 2.0, 3.0]) # simple but most effective extrapolation for this setup
    
    try:
        # Execute with ZNE
        mitigated_val = zne.execute_with_zne(
            circuit=mitiq_circuit,
            executor=executor,
            factory=factory,
            scale_noise=fold_global  # Global folding strategy
        )
        return float(mitigated_val)
    except Exception as e:
        print(f"ZNE failed: {e}. Returning noisy value.")
        return execute_noisy_expectation(circuit)


# ==========================================
# STEP 4: Generate training dataset
# ==========================================

num_samples = 100  # Small dataset for testing
X_features, Y_mitigated, Y_ideal, X_justnoisy = [], [], [], []


for _ in tqdm(range(num_samples)):
    n = n_qubits
    depth_min, depth_max = 2, 5
    d = np.random.randint(depth_min, depth_max) # Random depth between 2 and 4
    qc = random_circuit(n, d) 
    noisy_val = execute_noisy_expectation(qc)
    ideal_val = execute_ideal_expectation(qc)    
    mitigated_val = mitigated_expectation(qc)
    X_justnoisy.append([noisy_val])
    depth_scaled = 2 * (d - depth_min) / ((depth_max-1) - depth_min) - 1
    X_features.append([noisy_val, depth_scaled])  # Normalize depth feature
    Y_mitigated.append([mitigated_val])
    Y_ideal.append([ideal_val])



# ==========================================
# STEP 5: Build QNN regressor with EstimatorQNN
# ==========================================

from qiskit.circuit import ParameterVector
from qiskit.circuit.library import TwoLocal
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector


# Define n classical input
# Use same number of qubits as data-generation circuits
qnn_qubits = 2  # previously was n_features

# Make feature vector size match x ParameterVector length (n_features stays 2)
x = ParameterVector("x", n_features)

# Build feature_map that encodes two classical features across qnn_qubits
feature_map = QuantumCircuit(qnn_qubits)
# Example: encode each feature into all qubits by repeating/angle-embedding
for i in range(qnn_qubits):
    feature_map.ry(np.pi * x[0] * (i+1), i)
    feature_map.rz(np.pi * x[1] * (i+1), i)


# Simple variational layer
ansatz = TwoLocal(qnn_qubits, "ry", "cx", reps=2, insert_barriers=False)

# Combine circuits
qc = feature_map.compose(ansatz)
qc_decomposed = qc.decompose(reps=2)

# Use EstimatorQNN with Z observable
qnn = EstimatorQNN(
    circuit=qc_decomposed,
    input_params=feature_map.parameters, # Use noisy estimator for training instead of ideal
    weight_params=ansatz.parameters,
    estimator=estimator_noisy,
    observables=[SparsePauliOp.from_list([("Z"+ "I"*(qnn_qubits-1), 1)])],  # Measure <Z> across all qubits to account for each feature

)

# Wrap with TorchConnector
model = TorchConnector(qnn)

# Custom regressor module
class QuantumRegressor(nn.Module):
    def __init__(self, qnn_model):
        super().__init__()
        self.qnn = qnn_model
        self.linear = nn.Linear(1, 1) # Simple linear layer to scale QNN output
    
    def forward(self, x):
        # x shape: (batch_size, 4)
        qnn_out = self.qnn(x)  # Returns (batch_size, 4)
        return x[:, 0:1] + self.linear(qnn_out)  


regressor = QuantumRegressor(model)

X_tensor = torch.tensor(X_features, dtype=torch.float32)
Y_tensor = torch.tensor(Y_ideal, dtype=torch.float32).squeeze()


optimizer = Adam(regressor.parameters(), lr=0.02) # Manually tuning learning rate to improve convergence for small epoch without overshooting
loss_fn = nn.MSELoss()

# Training loop
print("\nTraining...")
for epoch in range(80):
    optimizer.zero_grad()
    pred = regressor(X_tensor).squeeze()
    loss = loss_fn(pred, Y_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.6f}")

print("\nTraining complete!")


# ==========================================
# STEP 6: Classical ML Model for Comparison
# ==========================================

class ClassicalRegressor(nn.Module):
    """Simple 3-layer neural network to compare against QNN"""
    def __init__(self, input_size=n_features, hidden_size=32):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Initialize classical model
classical_model = ClassicalRegressor(input_size=n_features, hidden_size=32)
classical_optimizer = Adam(classical_model.parameters(), lr=0.02)

# Training loop for classical model
print("\nTraining Classical Model...")
for epoch in range(80):
    classical_optimizer.zero_grad()
    pred_classical = classical_model(X_tensor).squeeze()
    loss_classical = loss_fn(pred_classical, Y_tensor)
    loss_classical.backward()
    classical_optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch}: loss = {loss_classical.item():.6f}")

print("\nClassical Training complete!")

# Get classical & quantum predictions
with torch.no_grad():
    predictions_classical = classical_model(X_tensor).squeeze().numpy()
with torch.no_grad():
    predictions = regressor(X_tensor).squeeze().numpy()


# ==========================================
# STEP 7: Evaluate
# ==========================================
X_justnoisy = np.array(X_justnoisy)
Y_ideal = np.array(Y_ideal)
Y_mitigated = np.array(Y_mitigated)
predictions = np.array(predictions)
predictions_classical = np.array(predictions_classical)


import matplotlib.pyplot as plt
plt.figure(figsize=(12, 7))
plt.scatter(X_justnoisy, Y_ideal, label="Ideal (Noiseless)", alpha=0.7, s=120, marker='o', color='green', edgecolors='darkgreen', linewidth=1.5)
plt.scatter(X_justnoisy, Y_mitigated, label="Mitigated Target (ZNE)", alpha=0.7, s=120, marker='s', color='blue', edgecolors='darkblue', linewidth=1.5)
plt.scatter(X_justnoisy, predictions, label="QNN Prediction", alpha=0.7, s=100, marker='x', color='red', linewidth=2.5)
plt.scatter(X_justnoisy, predictions_classical, label="Classical NN Prediction", alpha=0.7, s=100, marker='^', color='purple', edgecolors='indigo', linewidth=1.5)
plt.xlabel("Noisy Expectation Value", fontsize=12)
plt.ylabel("Expectation Value", fontsize=12)
plt.legend(fontsize=11, loc='best')
plt.title("Quantum vs Classical Noise Mitigation Comparison", fontsize=13)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Print statistics with classical comparison
print("\n" + "="*40)
print("COMPARISON STATISTICS")
print("="*40)
mse_noisy_vs_ideal = np.mean((X_justnoisy.squeeze() - Y_ideal.squeeze())**2)
mse_mitigated_vs_ideal = np.mean((Y_ideal.squeeze() - Y_mitigated.squeeze())**2)
mse_qnn_vs_ideal = np.mean((predictions.squeeze() - Y_ideal.squeeze())**2)
mse_classical_vs_ideal = np.mean((predictions_classical.squeeze() - Y_ideal.squeeze())**2)
mae_qnn_vs_mitigated = np.mean(np.abs(predictions.squeeze() - Y_mitigated.squeeze()))
mae_classical_vs_mitigated = np.mean(np.abs(predictions_classical.squeeze() - Y_mitigated.squeeze()))

print(f"Noisy MSE vs Ideal:                {mse_noisy_vs_ideal:.6f}")
print(f"Mitigated (Linear ZNE) vs Ideal:   {mse_mitigated_vs_ideal:.6f}")
print(f"QNN MSE vs Ideal:                  {mse_qnn_vs_ideal:.6f}")
print(f"Classical MSE vs Ideal:            {mse_classical_vs_ideal:.6f}")
print("="*40)

