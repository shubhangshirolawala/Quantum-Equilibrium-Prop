"""
Minimal QEP training on MNIST using NumPy/SciPy routines from the QEP notebook.
This script demonstrates how to use QEP Hamiltonian-based training for a simple MNIST classifier.

Requirements:
  pip install numpy scipy matplotlib tqdm scikit-learn
  pip install python-mnist

Note: This is a minimal, educational example. QEP is slow for large systems; this script uses a tiny subset of MNIST and a very small model.
"""
import numpy as np
import scipy as sp
from tqdm import tqdm
from sklearn.preprocessing import OneHotEncoder
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
# --- QEP routines (adapted from notebook) ---
def empty_matrix(n_dim):
    return sp.sparse.csr_matrix((n_dim, n_dim), dtype='complex')

def expectation(psi, op):
    return np.real(np.sum(np.conj(psi) * (op @ psi)))

def ground_state(H):
    evals, evecs = sp.sparse.linalg.eigsh(H, k=1, which='SA')
    return evals[0], evecs[:, 0]

def QEP_Hamiltonian(H0, x, H_x_terms, theta, H_theta_terms, nu, H_nu_terms):
    H = H0.copy()
    for x_term, H_term in zip(x, H_x_terms):
        H += x_term * H_term
    for theta_term, H_term in zip(theta, H_theta_terms):
        H += theta_term * H_term
    if nu is not None:
        for nu_term, H_term in zip(nu, H_nu_terms):
            H += nu_term * H_term
    return H

def get_gradient_at_x(H, E, psi, error_signal, H_nu_terms, H_theta_terms, eta=1e-3):
    n_dim = H.shape[0]
    Out_operator = empty_matrix(n_dim)
    for weight, term in zip(error_signal, H_nu_terms):
        Out_operator += weight * term
    Out_expectation = expectation(psi, Out_operator)
    dpsi = sp.sparse.linalg.spsolve((E + 1j * eta) * sp.sparse.identity(n_dim) - H, Out_operator @ psi - Out_expectation * psi)
    grad = np.array([2 * np.real(np.sum(np.conj(psi) * (term @ dpsi))) for term in H_theta_terms])
    return grad

def gradient_for_batch(x_batch, y_batch, dC, theta, H0, H_x_terms, H_nu_terms, H_theta_terms):
    grad = np.zeros(len(theta))
    batchsize = x_batch.shape[0]
    for idx in range(batchsize):
        H = QEP_Hamiltonian(H0, x_batch[idx], H_x_terms, theta, H_theta_terms, None, None)
        E, psi = ground_state(H)
        y = np.array([expectation(psi, out_op) for out_op in H_nu_terms])
        error_signal = dC(y, y_batch[idx])
        grad += get_gradient_at_x(H, E, psi, error_signal, H_nu_terms, H_theta_terms)
    return grad / batchsize

# --- Simple model: 2-qubit system, 2 input pixels, 2 output classes ---
def get_simple_operators():
    # Pauli matrices
    X = sp.sparse.csr_matrix([[0, 1], [1, 0]], dtype='complex')
    Z = sp.sparse.csr_matrix([[1, 0], [0, -1]], dtype='complex')
    I = sp.sparse.identity(2, dtype='complex')
    # Operators for 2 qubits
    def op_on_qubit(op, idx, N):
        ops = [I] * N
        ops[idx] = op
        result = ops[0]
        for o in ops[1:]:
            result = sp.sparse.kron(result, o)
        return result
    N = 2
    X_ops = [op_on_qubit(X, i, N) for i in range(N)]
    Z_ops = [op_on_qubit(Z, i, N) for i in range(N)]
    return X_ops, Z_ops

from sklearn.decomposition import PCA

def load_tiny_mnist(n_samples=200):
    mnist = fetch_openml('mnist_784', version=1)
    images = mnist.data.values
    labels = mnist.target.astype(int).values

    # Only keep 0 and 1
    mask = (labels == 0) | (labels == 1)
    images = images[mask][:n_samples]
    labels = labels[mask][:n_samples]

    # PCA → 2D
    pca = PCA(n_components=2)
    X = pca.fit_transform(images / 255.0)

    # one-hot
    y_onehot = np.eye(2)[labels]

    return X, y_onehot

def dC(y, y_target):
    return 2 * (y - y_target)


def main():
    # Model: 2 qubits, 2 input pixels, 2 output classes
    X_ops, Z_ops = get_simple_operators()
    N = 2
    # Hamiltonian: H0 = 0, H_x_terms = [Z0, Z1], H_theta_terms = [X0, X1], H_nu_terms = [Z0, Z1]
    H0 = empty_matrix(2 ** N)
    H_x_terms = [Z_ops[0], Z_ops[1]]
    H_theta_terms = [X_ops[0], X_ops[1]]
    H_nu_terms = [Z_ops[0], Z_ops[1]]
    # Data
    X, y = load_tiny_mnist(n_samples=100)
    y_labels = np.argmax(y, axis=1)

    # SGD baseline setup
    sgd = SGDClassifier(loss="log_loss", max_iter=1, learning_rate="constant", eta0=0.1, tol=None, random_state=42, warm_start=True)
    # Pre-train to initialize classes
    sgd.partial_fit(X, y_labels, classes=np.array([0, 1]))

    # QEP setup
    theta = np.random.randn(2) * 0.1
    lr = 0.1
    n_epochs = 40
    batch_size = 4
    print("Training QEP and SGD on tiny MNIST subset (PCA 2D, 2 classes, 2 qubits)...")
    for epoch in range(n_epochs):
        perm = np.random.permutation(len(X))
        X, y, y_labels = X[perm], y[perm], y_labels[perm]
        # QEP training
        for i in range(0, len(X), batch_size):
            x_batch = X[i:i+batch_size]
            y_batch = y[i:i+batch_size]
            grad = gradient_for_batch(x_batch, y_batch, dC, theta, H0, H_x_terms, H_nu_terms, H_theta_terms)
            theta -= lr * grad
        # SGD training
        sgd.partial_fit(X, y_labels)

        # QEP evaluation
        correct_qep = 0
        for xi, yi in zip(X, y):
            H = QEP_Hamiltonian(H0, xi, H_x_terms, theta, H_theta_terms, None, None)
            _, psi = ground_state(H)
            out = np.array([expectation(psi, op) for op in H_nu_terms])
            pred = np.argmax(out)
            if pred == np.argmax(yi):
                correct_qep += 1
        acc_qep = correct_qep / len(X)

        # SGD evaluation
        acc_sgd = sgd.score(X, y_labels)

        print(f"Epoch {epoch+1:2d}: QEP acc={acc_qep:.2f}, SGD acc={acc_sgd:.2f}, theta={theta}")

if __name__ == "__main__":
    main()
    # train_loss = train_epoch(model, device, train_loader, optimizer, criterion)
