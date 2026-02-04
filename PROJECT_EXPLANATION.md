# Deep BSDE for Black-Scholes Option Pricing
## Comprehensive Project Explanation

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Mathematical Foundations](#mathematical-foundations)
3. [Architecture](#architecture)
4. [Technical Implementation](#technical-implementation)
5. [Workflow](#workflow)
6. [Advanced Features](#advanced-features)
7. [Why This Project is Advanced](#why-this-project-is-advanced)
8. [Knowledge and Skills Demonstrated](#knowledge-and-skills-demonstrated)

---

## 🎯 Project Overview

This project implements a **Deep Backward Stochastic Differential Equation (Deep BSDE)** solver for pricing high-dimensional Black-Scholes options. Unlike traditional numerical methods (finite difference, Monte Carlo), this approach uses deep neural networks to solve PDEs through the lens of stochastic differential equations, making it particularly powerful for high-dimensional problems.

### Key Innovation
- **Solves high-dimensional option pricing problems** that are computationally intractable with classical methods
- **End-to-end differentiable framework** combining stochastic calculus with deep learning
- **Real-time interactive web interface** for parameter exploration and visualization

---

## 📐 Mathematical Foundations

### 1. **Black-Scholes Model**
The stock price follows a Geometric Brownian Motion (GBM):
```
dS_t = r·S_t·dt + σ·S_t·dW_t
```
where:
- `S_t`: Stock price at time t
- `r`: Risk-free interest rate
- `σ`: Volatility
- `W_t`: Standard Brownian motion

### 2. **Feynman-Kac Formula & BSDE Connection**
The option price `u(t, S_t)` satisfies the Black-Scholes PDE:
```
∂u/∂t + r·S·∂u/∂S + (1/2)·σ²·S²·∂²u/∂S² - r·u = 0
```

Through the Feynman-Kac formula, this PDE is equivalent to a **Backward Stochastic Differential Equation (BSDE)**:
```
dY_t = -r·Y_t·dt + Z_t·dW_t,    Y_T = payoff(S_T)
```
where:
- `Y_t = u(t, S_t)`: Option price process
- `Z_t = σ·S_t·∂u/∂S(t, S_t)`: Delta hedging strategy (gradient of option price)

### 3. **Deep BSDE Method** (Han, Jentzen, E 2017)
Instead of solving the PDE directly or using Monte Carlo, we:
1. **Learn Y₀** (initial option price) as a trainable parameter
2. **Learn Z(t, S_t)** using a deep neural network
3. **Minimize the loss**: `E[(Y_T - payoff(S_T))²]`

The network learns to:
- Predict the option price at t=0 (Y₀)
- Predict the hedging strategy Z(t, S_t) at each time step

**Why this is powerful**: Works in high dimensions where traditional PDE solvers fail due to the curse of dimensionality.

---

## 🏗️ Architecture

### **System Architecture Overview**
```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (HTML/JS)                        │
│  - User interface for parameter input                        │
│  - Real-time visualization with Plotly.js                    │
│  - WebSocket client for bidirectional communication         │
└────────────────────┬────────────────────────────────────────┘
                     │ WebSocket (JSON)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              Backend API (FastAPI + WebSockets)             │
│  - Asynchronous request handling                             │
│  - Thread pool for non-blocking training                     │
│  - Real-time data streaming to frontend                      │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│          Deep Learning Model (PyTorch)                       │
│  ┌─────────────────────────────────────────────────┐        │
│  │  DeepBSDE Class                                  │        │
│  │  - Y₀: Trainable initial option price            │        │
│  │  - ZNet: Deep network for hedging strategy       │        │
│  │  - Monte Carlo simulation engine                  │        │
│  └─────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

### **Component Breakdown**

#### **1. Frontend (Client-Side)**
- **Technology**: HTML5, JavaScript (ES6+), Plotly.js
- **Features**:
  - Dynamic parameter input forms
  - Real-time chart updates during training
  - WebSocket-based bidirectional communication
  - Responsive UI with live loss/price/stock price tracking

#### **2. Backend (Server-Side)**
- **Framework**: FastAPI (modern Python async web framework)
- **Protocol**: WebSocket for real-time data streaming
- **Concurrency**: 
  - Asyncio for event-driven I/O
  - ThreadPoolExecutor for CPU-bound training tasks
  - Thread-safe callback mechanism for data collection

#### **3. Neural Network Architecture**

**ZNet (Hedging Strategy Network)**:
```
Input:  [t, S₁, ..., S_d, r, σ, T, K, S₀]  →  (dim + 6) features
  ↓
Linear(dim+6 → 128) + ReLU
  ↓
[Linear(128 → 128) + ReLU] × (depth-1)
  ↓
Linear(128 → dim)
  ↓
Output: Z_t  →  (dim) hedging strategy vector
```

**DeepBSDE (Main Model)**:
- **Y₀**: Single trainable parameter (or fixed buffer)
- **ZNet**: Fully connected deep network
- **Simulation**: Euler-Maruyama discretization of SDEs

---

## ⚙️ Technical Implementation

### **1. Stochastic Simulation Engine**

```python
# Forward simulation of stock price (GBM)
S = S + r·S·dt + σ·S·dW

# Backward simulation of option price (BSDE)
Y = Y - r·Y·dt + Z·dW
```

**Key Implementation Details**:
- **Euler-Maruyama discretization** for numerical stability
- **Batch processing** for efficient GPU/CPU utilization
- **Device-agnostic** (automatically uses GPU if available)

### **2. Training Loop**

```python
for iteration in range(n_iterations):
    # 1. Generate stochastic paths
    Y_T, payoff, S_final = simulate_batch(batch_size)
    
    # 2. Compute loss (terminal condition mismatch)
    loss = mean((Y_T - payoff)²)
    
    # 3. Backpropagation through stochastic paths
    loss.backward()
    
    # 4. Update parameters (Y₀ and ZNet)
    optimizer.step()
```

**Advanced Aspects**:
- **Differentiation through stochastic processes** (pathwise derivatives)
- **Automatic differentiation** via PyTorch's autograd
- **Gradient accumulation** over Monte Carlo paths

### **3. Real-Time Streaming Architecture**

**Challenge**: Training runs in a separate thread, but WebSocket is async.

**Solution**: Thread-safe callback queue
```python
# Training thread collects data
callback(it, loss, price, avg_stock)

# Async task periodically sends to frontend
async def send_callbacks():
    while training:
        if callback_queue:
            await ws.send_json(data)
        await asyncio.sleep(0.05)  # 50ms polling
```

**Benefits**:
- Non-blocking training
- Real-time visualization
- Smooth user experience

### **4. Advanced Features**

#### **A. Flexible Initial Price Modes**
- **Trainable mode**: Y₀ starts at user input, can be optimized
- **Fixed mode**: Y₀ locked to user input, only Z-net trains
- Use case: Calibration vs. valuation scenarios

#### **B. High-Dimensional Support**
- Handles arbitrary dimensions (curse of dimensionality solved)
- Example: Basket options with 100+ underlying assets
- Traditional PDE solvers fail beyond 3-4 dimensions

#### **C. Multi-Asset Basket Options**
- Payoff: `max(min(S₁, ..., S_d) - K, 0)` (call) or `max(K - min(S₁, ..., S_d), 0)` (put)
- Network learns correlation structure implicitly

---

## 🔄 Complete Workflow

### **Step-by-Step Execution Flow**

1. **User Input** (Frontend)
   - User fills form: dimension, maturity, volatility, strike, etc.
   - User optionally sets initial premium and mode (fixed/trainable)
   - Clicks "Start Training"

2. **WebSocket Connection** (Backend)
   - FastAPI accepts WebSocket connection
   - Receives JSON configuration
   - Validates and extracts parameters

3. **Model Initialization** (Backend)
   - Creates `DeepBSDE` instance with user parameters
   - Initializes Y₀ (trainable parameter or fixed buffer)
   - Builds ZNet architecture (configurable depth/hidden_dim)
   - Sets up Adam optimizer

4. **Initial State Broadcast** (Backend → Frontend)
   - Sends iteration 0: initial Y₀ value and S₀
   - Frontend displays starting point

5. **Training Loop** (Backend, Thread Pool)
   ```
   For each iteration:
     a. Generate batch_size Monte Carlo paths
        - Forward simulate stock: S_0 → S_T
        - Backward simulate option: Y_0 → Y_T
        - Network predicts Z(t, S_t) at each time step
     
     b. Compute loss = E[(Y_T - payoff(S_T))²]
     
     c. Backpropagation
        - Gradients flow through stochastic simulation
        - Updates Y₀ and ZNet weights
     
     d. Collect metrics (loss, Y₀, avg_stock)
     e. Callback to main thread (thread-safe queue)
   ```

6. **Real-Time Streaming** (Backend → Frontend)
   - Async task polls callback queue every 50ms
   - Sends JSON updates: `{iteration, loss, price, avg_stock}`
   - Frontend receives and updates charts in real-time

7. **Visualization** (Frontend)
   - **Loss chart**: Logarithmic scale, shows convergence
   - **Price chart**: Evolution of Y₀ (learned option price)
   - **Stock chart**: Average terminal stock price over training

8. **Completion** (Backend → Frontend)
   - Training finishes
   - Final message: `{done: true, final_price, final_avg_stock}`
   - WebSocket closes gracefully

### **Data Flow Diagram**
```
User Input → FastAPI → DeepBSDE.init()
                       ↓
                   Training Thread
                       ↓
            Monte Carlo Simulation
                       ↓
            Neural Network (ZNet)
                       ↓
              Loss Computation
                       ↓
            Backpropagation (autograd)
                       ↓
            Parameter Update (Adam)
                       ↓
            Callback Queue (thread-safe)
                       ↓
            Async Streaming Task
                       ↓
            WebSocket → Frontend
                       ↓
            Plotly.js Charts
```

---

## 🚀 Advanced Features

### **1. High-Dimensional Problem Solving**
- **Traditional methods**: Exponential complexity O(N^d) where d = dimension
- **Deep BSDE**: Polynomial complexity O(N) regardless of dimension
- **Example**: 100-dimensional basket option (impossible with PDE, trivial here)

### **2. End-to-End Differentiable Framework**
- Entire pipeline (SDE → BSDE → loss) is differentiable
- Gradients flow through stochastic processes
- Enables gradient-based optimization of Y₀ and Z-net

### **3. Real-Time Interactive Visualization**
- Live updates during training (50ms latency)
- Multiple synchronized charts
- User can experiment with parameters instantly

### **4. Flexible Training Modes**
- **Trainable**: Learn optimal option price from scratch
- **Fixed**: Given known price, learn optimal hedging strategy
- Useful for both pricing and calibration

### **5. Production-Ready Architecture**
- Async/await for non-blocking I/O
- Thread-safe concurrency
- Error handling and graceful degradation
- Scalable WebSocket design

---

## 💡 Why This Project is Advanced

### **1. Interdisciplinary Knowledge**
Combines:
- **Stochastic Calculus**: SDEs, BSDEs, Feynman-Kac formula
- **Numerical Methods**: Euler-Maruyama, Monte Carlo simulation
- **Deep Learning**: Neural networks, backpropagation, optimization
- **Web Development**: Async programming, real-time communication
- **Software Engineering**: Concurrency, threading, design patterns

### **2. Research-Level Mathematics**
- Implements **cutting-edge algorithm** (Deep BSDE, 2017-2018)
- Solves problems that are **intractable with classical methods**
- Requires deep understanding of:
  - Stochastic differential equations
  - Backward SDE theory
  - Measure theory and probability spaces
  - Numerical stability in stochastic systems

### **3. Advanced Software Architecture**
- **Async/Concurrent Programming**: 
  - Asyncio event loop
  - ThreadPoolExecutor for CPU-bound tasks
  - Thread-safe data structures
- **Real-Time Communication**: WebSocket protocol
- **Separation of Concerns**: Frontend, backend, ML model
- **Production Patterns**: Error handling, resource management

### **4. Performance Optimization**
- **GPU acceleration** (automatic CUDA support)
- **Batch processing** for parallel simulation
- **Efficient memory management** (tensor operations)
- **Low-latency streaming** (50ms update rate)

### **5. Extensibility**
- Modular architecture (easy to add new payoff functions)
- Configurable network architecture
- Support for different option types (call/put, basket, etc.)
- Can be extended to other PDEs (Hamilton-Jacobi-Bellman, etc.)

---

## 📚 Knowledge and Skills Demonstrated

### **Mathematics**
- [x] Stochastic differential equations (SDEs)
- [x] Backward stochastic differential equations (BSDEs)
- [x] Feynman-Kac formula
- [x] Black-Scholes model and PDE
- [x] Numerical methods for SDEs (Euler-Maruyama)
- [x] Monte Carlo methods
- [x] Risk-neutral pricing theory

### **Deep Learning**
- [x] PyTorch framework
- [x] Automatic differentiation (autograd)
- [x] Neural network architecture design
- [x] Training loops and optimization (Adam)
- [x] Backpropagation through stochastic processes
- [x] GPU computing (CUDA)

### **Software Engineering**
- [x] Python programming (advanced)
- [x] Object-oriented design
- [x] Async/await programming (asyncio)
- [x] Concurrency and threading
- [x] RESTful/WebSocket APIs
- [x] Error handling and debugging

### **Web Development**
- [x] FastAPI framework
- [x] WebSocket programming
- [x] HTML/CSS/JavaScript
- [x] Real-time data visualization (Plotly.js)
- [x] Frontend-backend communication

### **Computational Finance**
- [x] Option pricing theory
- [x] Greeks (Delta hedging via Z-net)
- [x] Multi-asset derivatives
- [x] High-dimensional problems

---

## 🎓 Educational Value

This project demonstrates:
1. **Theoretical understanding**: Deep grasp of stochastic calculus and PDE theory
2. **Practical implementation**: Ability to translate theory into working code
3. **Modern tools**: Proficiency with state-of-the-art frameworks
4. **System design**: Architecture for production-ready applications
5. **Problem-solving**: Tackling high-dimensional problems that classical methods cannot

---

## 🔬 Comparison with Traditional Methods

| Method | Dimensions | Complexity | Accuracy | Speed |
|--------|-----------|------------|----------|-------|
| **Finite Difference** | ≤ 3 | O(N^d) | High | Slow |
| **Monte Carlo** | Any | O(N·M) | Medium | Medium |
| **Deep BSDE** | Any | O(N) | High | Fast* |

*After training; training takes time but inference is instant

---

## 🎯 Key Achievements

1. ✅ **Solves high-dimensional problems** (100+ dimensions)
2. ✅ **Real-time interactive interface** for experimentation
3. ✅ **Production-ready architecture** with proper concurrency
4. ✅ **Extensible design** for future enhancements
5. ✅ **Mathematically rigorous** implementation of Deep BSDE method
6. ✅ **Comprehensive visualization** of training dynamics

---

## 📖 References & Further Reading

- **Original Paper**: Han, J., Jentzen, A., & E, W. (2018). "Solving high-dimensional partial differential equations using deep learning"
- **Black-Scholes Model**: Black, F., & Scholes, M. (1973). "The pricing of options and corporate liabilities"
- **BSDE Theory**: Pardoux, E., & Peng, S. (1990). "Adapted solution of a backward stochastic differential equation"

---

## 🚀 Future Enhancements

Potential extensions:
1. Other payoff functions (Asian, barrier, American options)
2. Stochastic volatility models (Heston, SABR)
3. Jump-diffusion processes
4. Multi-dimensional visualization (heatmaps for Z-net)
5. Model comparison tools (vs. analytical solutions)
6. Parallel training (multiple models simultaneously)

---

*This project represents a synthesis of advanced mathematics, deep learning, and software engineering, solving real-world financial problems with cutting-edge computational methods.*

