# 🧠 Simple Backpropagation Example (From Scratch)

This project demonstrates a **basic implementation of backpropagation** using a single neuron in Python. It is designed for beginners who want to understand how neural networks learn using the **Chain Rule**.

---

## 📌 Overview

We simulate a simple neural model:

* One input
* One weight
* One bias
* Mean Squared Error (MSE) loss

The goal is to:

1. Perform a **forward pass**
2. Compute the **loss**
3. Apply **backpropagation**
4. Update the weight using **gradient descent**

---

## ⚙️ Model Equation

```
z = w * x + b
y_hat = z
loss = (y_hat - y)^2
```

---

## 🔁 Backpropagation Steps

We compute gradients manually:

```
dL/dw = (dL/dy_hat) * (dy_hat/dz) * (dz/dw)
```

Where:

* `dL/dy_hat = 2 * (y_hat - y)`
* `dy_hat/dz = 1`
* `dz/dw = x`

---

## 💻 Code

```python
x = 3
w = 2
b = 1
y = 12
lr = 0.1

# Forward pass
z = w*x + b
y_hat = z
loss = (y_hat - y)**2

print(f"Initial prediction: {y_hat}, Initial loss: {loss}")

# Backward pass
dL_dyhat = 2*(y_hat - y)
print(f"Loss Derivative: {dL_dyhat}")

dyhat_dz = y_hat / z
print(f"Output Derivative: {dyhat_dz}")

dz_dw = x
print(f"Linear Derivative: {dz_dw}")

dl_dw = dL_dyhat * dyhat_dz * dz_dw
print(f"Weight Derivative: {dl_dw}")

# Update weight
w_new = w - lr * dl_dw
print(f"Updated weight: {w_new}")

# New prediction
z = w_new * x + b
y_hat = z
loss = (y_hat - y)**2

print(f"New prediction: {y_hat}, New loss: {loss}")
```

---

## 🚀 Output Example

```
Initial prediction: 7, Initial loss: 25
Loss Derivative: -10
Output Derivative: 1.0
Linear Derivative: 3
Weight Derivative: -30
Updated weight: 5.0
New prediction: 16.0, New loss: 16.0
```

---

## ⚠️ Note

* The derivative `dyhat_dz = y_hat / z` works here because `y_hat = z`, so it simplifies to **1**.
* In real neural networks, this step depends on the activation function (e.g., sigmoid, ReLU).

---

## 🎯 Learning Goals

* Understand **forward pass**
* Learn how **loss is computed**
* Apply **Chain Rule manually**
* See how **weights are updated**

---

## 📚 Next Steps

You can extend this project by:

* Adding **activation functions (sigmoid, ReLU)**
* Implementing **multiple neurons**
* Building a **multi-layer neural network**
* Using libraries like **PyTorch or TensorFlow**

---

## 👨‍💻 Author

I am Jenish patel, Created as part of learning **Chain Rule and Backpropogation in Machine Learning from scratch**.

---

⭐ If this helped you, consider giving it a star!
