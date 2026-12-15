# Mathematical Model: QUBO & QAOA Formulation for Battery-Constrained EV Routing

## 1. Graph Formulation

Let the road network be represented as a weighted directed graph $G = (V, A)$, where:
- $V = \{0, 1, \dots, N-1\}$ is the set of road intersections/locations.
- $s \in V$ is the origin (source) node and $d \in V \setminus \{s\}$ is the destination node.
- $A \subseteq V \times V$ is the set of directed road segments. For an undirected road $\{u, v\}$, both $(u, v) \in A$ and $(v, u) \in A$ are included.
- Each arc $a = (u, v) \in A$ carries:
  - Travel distance $d_a > 0$ (km),
  - Energy consumption $e_a \ge 0$ (kWh),
  - Optional travel time $\tau_a$ (hr) and road cost $r_a$.
- $\mathcal{C} \subseteq V \setminus \{d\}$ denotes the set of nodes equipped with EV charging stations.

Let $T \in \mathbb{Z}_{\ge 1}$ denote the maximum hop horizon (number of road segments in a route, $T \le N - 1$). Using forward/backward shortest-path reachability from $s$ and to $d$ (excluding re-entry to $s$ and exit from $d$), we construct the pruned arc set $A_t \subseteq A$ at each step $t \in \{0, 1, \dots, T-1\}$ and eligible station set $\mathcal{C}_t = \{u \in \mathcal{C} : \exists (u, v) \in A_t\}$.

---

## 2. Electric Vehicle Battery & Explicit Charging Model

Let the EV battery parameters be:
- Battery capacity: $C_{\text{bat}} > 0$ (kWh),
- Initial state of charge: $\text{SoC}_0 \in (0, 100]\%$, giving $B_{\text{init}} = \frac{\text{SoC}_0}{100} C_{\text{bat}}$ (kWh),
- Minimum battery reserve: $\text{SoC}_{\min} \in [0, \text{SoC}_0)$, giving $B_{\min} = \frac{\text{SoC}_{\min}}{100} C_{\text{bat}}$ (kWh),
- Charging power $P_{\text{chg}}$ (kW), efficiency $\eta \in (0, 1]$, and session duration $\Delta t_{\text{chg}}$ (hr).

**Explicit Partial Charging Model:** Choosing to charge at an eligible station $v \in \mathcal{C}$ before departing $v$ adds a finite energy increment:
$$\Delta B_{\text{chg}} = \eta \cdot P_{\text{chg}} \cdot \Delta t_{\text{chg}}$$
strictly subject to the upper capacity limit $B_v^{\text{dep}} = B_v^{\text{arr}} + \Delta B_{\text{chg}} \le C_{\text{bat}}$. Visiting a charging station does **not** automatically reset the battery to $100\%$; charging is an explicit binary decision variable.

### Battery Discretization
Using $m \in \{2, 3\}$ discretization qubits, the usable battery window $[B_{\min}, C_{\text{bat}}]$ is partitioned into $L = 2^m$ discrete levels $\tilde{b} \in \{0, 1, \dots, L-1\}$ with step size:
$$\delta B = \frac{C_{\text{bat}} - B_{\min}}{L - 1}$$
Conservative integer quantization maps continuous quantities onto the discrete grid:
$$\tilde{b}_0 = \left\lfloor \frac{B_{\text{init}} - B_{\min}}{\delta B} \right\rfloor, \qquad \tilde{\Delta} = \left\lfloor \frac{\Delta B_{\text{chg}}}{\delta B} \right\rfloor, \qquad \tilde{e}_a = \left\lceil \frac{e_a}{\delta B} \right\rceil$$
(exact multiples are preserved without rounding up). Any discrete level $\tilde{b}_t \in \{0, \dots, L-1\}$ inherently satisfies $B_{\min} \le B_t \le C_{\text{bat}}$.

---

## 3. Binary Decision Variables

The QUBO uses explicit binary variables over steps $t \in \{0, \dots, T-1\}$:

1. **Road-edge selection ($x_{a,t} \in \{0, 1\}$):** Equals $1$ if arc $a = (u, v) \in A_t$ is traversed at step $t$.
2. **Destination absorbing wait ($w_t \in \{0, 1\}$):** Present for steps $t \ge \text{dist}_{\min}(s, d)$; equals $1$ if the EV has already arrived at $d$ prior to step $t$ and remains parked at $d$ (zero distance, zero energy).
3. **Battery-state discretization ($b_{t,j} \in \{0, 1\}$):** For step $t \in \{1, \dots, T\}$ and bit $j \in \{0, \dots, m-1\}$, encodes the arrival battery level:
   $$\tilde{b}_t = \sum_{j=0}^{m-1} 2^j b_{t,j} \in \{0, 1, \dots, L-1\}$$
   *(When $s \notin \mathcal{C}$, $\tilde{b}_1 = \tilde{b}_0 - \sum_{a \in A_0} \tilde{e}_a x_{a,0}$ can be substituted algebraically without loss of equivalence, saving $m$ qubits.)*
4. **Charging decisions ($c_{v,t} \in \{0, 1\}$):** For $v \in \mathcal{C}_t$, equals $1$ if the EV charges by $\tilde{\Delta}$ units at node $v$ prior to departing on step $t$.

---

## 4. Objective Function & Constraints

### Primary Objective
Minimize total travel distance:
$$\min \sum_{t=0}^{T-1} \sum_{a \in A_t} d_a x_{a,t}$$

### System Constraints
1. **One action per step (Source & Destination enforcement):**
   $$\sum_{a \in A_t} x_{a,t} + w_t = 1 \qquad \forall t \in \{0, \dots, T-1\}$$
   Since $A_0 \subseteq \delta^+(s)$ and $A_{T-1} \subseteq \delta^-(d)$, routes start at $s$ and arrive at $d$ by step $T-1$.

2. **Flow conservation across steps:** For each $t \in \{0, \dots, T-2\}$ and reachable node $v \neq s$:
   - For intermediate nodes $v \notin \{s, d\}$:
     $$\sum_{a \in A_t \cap \delta^-(v)} x_{a,t} - \sum_{a' \in A_{t+1} \cap \delta^+(v)} x_{a',t+1} = 0$$
   - For destination $d$:
     $$\sum_{a \in A_t \cap \delta^-(d)} x_{a,t} + w_t - w_{t+1} = 0$$

3. **Simple-path / subtour prevention:** Each intermediate node $v \notin \{s, d\}$ is entered at most once:
   $$\sum_{t=0}^{T-1} \sum_{a \in A_t \cap \delta^-(v)} x_{a,t} \le 1$$

4. **Charging eligibility:** Charging at $v$ at step $t$ is permitted only when departing from $v$:
   $$c_{v,t} \le \sum_{a \in A_t \cap \delta^+(v)} x_{a,t}, \qquad \sum_{v \in \mathcal{C}_t} c_{v,t} \le 1$$

5. **Battery capacity guard during charging:**
   $$\tilde{b}_t + \tilde{\Delta} \sum_{v \in \mathcal{C}_t} c_{v,t} \le L - 1$$

6. **Battery-state transitions & minimum reserve:**
   $$\tilde{b}_{t+1} = \tilde{b}_t + \sum_{v \in \mathcal{C}_t} \tilde{\Delta} c_{v,t} - \sum_{a \in A_t} \tilde{e}_a x_{a,t} \qquad \forall t \in \{0, \dots, T-1\}$$
   Because $\tilde{b}_{t+1} \in \{0, \dots, L-1\}$, any transition dropping below $B_{\min}$ ($\tilde{b}_{t+1} < 0$) or exceeding $C_{\text{bat}}$ ($\tilde{b}_{t+1} > L-1$) has no valid binary representation.

---

## 5. QUBO Formulation & Penalty-Weight Strategy

Let $D_{\max} = \sum_{t=0}^{T-1} \max_{a \in A_t} d_a$ be an upper bound on the objective distance of any route. Because all constraint variables and battery transitions are integer-valued, any violated constraint contributes at least $+1$ to its squared or bilinear penalty expression. Setting:
$$P = \alpha_{\text{pen}} D_{\max} + 5.0 \qquad (\alpha_{\text{pen}} \ge 1.05)$$
ensures $P > D_{\max}$, guaranteeing strictly that every infeasible bitstring has higher QUBO energy than the optimal feasible route.

The total QUBO energy is:
$$H_{\text{QUBO}}(\mathbf{x}, \mathbf{w}, \mathbf{b}, \mathbf{c}) = H_{\text{obj}} + H_{\text{step}} + H_{\text{flow}} + H_{\text{simple}} + H_{\text{chg}} + H_{\text{cap}} + H_{\text{bat}}$$
where:
- $H_{\text{obj}} = \sum_{t=0}^{T-1} \sum_{a \in A_t} d_a x_{a,t}$
- $H_{\text{step}} = P \sum_{t=0}^{T-1} \left(\sum_{a \in A_t} x_{a,t} + w_t - 1\right)^2$
- $H_{\text{flow}} = P \sum_{t=0}^{T-2} \sum_{v \neq s} \left(\text{in}_{v,t} - \text{out}_{v,t+1}\right)^2$
- $H_{\text{simple}} = P \sum_{v \notin \{s,d\}} \sum_{(a,t) < (a',t'),\, \text{head}(a)=\text{head}(a')=v} x_{a,t} x_{a',t'}$ *(zero slack variables)*
- $H_{\text{chg}} = P \sum_{t, v \in \mathcal{C}_t} c_{v,t}\left(1 - \sum_{a \in A_t \cap \delta^+(v)} x_{a,t}\right) + P \sum_{t} \sum_{v < v' \in \mathcal{C}_t} c_{v,t} c_{v',t}$ *(zero slack variables)*
- $H_{\text{cap}}$: Zero-slack quadratic term $P \sum_{v \in \mathcal{C}_t} c_{v,t} b_{t, m-1}$ when $\tilde{\Delta} = L/2$, or $P (\tilde{b}_t + \tilde{\Delta}\sum_v c_{v,t} + \tilde{s}_t - (L-1))^2$ with minimal binary slack $\tilde{s}_t$ otherwise.
- $H_{\text{bat}} = P \sum_{t=0}^{T-1} \left(\tilde{b}_{t+1} - \tilde{b}_t - \sum_{v \in \mathcal{C}_t} \tilde{\Delta} c_{v,t} + \sum_{a \in A_t} \tilde{e}_a x_{a,t}\right)^2$

---

## 6. Ising Hamiltonian Conversion

Via Qiskit Optimization (`QuadraticProgramToQubo` followed by `qubo.to_ising()`), each binary variable $z_i \in \{0, 1\}$ is mapped to a spin operator $z_i = \frac{1 - Z_i}{2}$, yielding the diagonal Ising cost Hamiltonian:
$$H_C = \sum_{i} h_i Z_i + \sum_{i < j} J_{ij} Z_i Z_j$$
with constant energy offset $c_{\text{offset}}$ such that $\langle \mathbf{z} | H_C | \mathbf{z} \rangle + c_{\text{offset}} = H_{\text{QUBO}}(\mathbf{z})$ identically for every bitstring $\mathbf{z} \in \{0,1\}^n$.

---

## 7. QAOA & Constrained XY-Mixer Methodology

The QAOA ansatz prepares a depth-$p$ parameterized quantum state:
$$|\psi(\boldsymbol{\gamma}, \boldsymbol{\beta})\rangle = \prod_{\ell=1}^{p} \left[ U_M(\beta_\ell)\, U_C(\gamma_\ell) \right] |\psi_0\rangle$$
where $U_C(\gamma_\ell) = e^{-i \gamma_\ell \tilde{H}_C}$ uses the mean-coefficient-normalized Hamiltonian $\tilde{H}_C = H_C / \bar{c}$ for numerical stability.

### Standard X-Mixer vs. Constrained XY-Mixer
- **Standard X-Mixer:** $|\psi_0\rangle = |+\rangle^{\otimes n}$, $H_M = \sum_{i=0}^{n-1} X_i$. Searches the full $2^n$ Hilbert space.
- **Constrained XY-Mixer (Default):** Each step-action block $S_t = \{x_{a,t}\}_{a \in A_t} \cup \{w_t\}$ must satisfy $\sum_{q \in S_t} q = 1$ (Hamming weight $1$). Initializing $S_t$ in the equal-superposition W-state $|W_{|S_t|}\rangle$ and evolving under the periodic XY ring mixer:
  $$H_{M, S_t} = \frac{1}{2} \sum_{i \in S_t} \left( X_i X_{i+1} + Y_i Y_{i+1} \right)$$
  **commutes with the Hamming-weight operator** $\sum_{q \in S_t} Z_q$ and strictly preserves the one-action-per-step constraint in ideal simulation, while battery and charging qubits evolve under standard single-qubit $X$ mixers.

Classical optimization uses COBYLA with Conditional Value at Risk ($\text{CVaR}_\alpha$, default $\alpha = 0.05$) over the low-energy tail to improve feasible-solution concentration.

---

## 8. Limitations & Scope

1. **Small Graph Size:** The benchmarks focus on 5-, 6-, and 8-node networks (13–18 qubits). Larger dense road networks require corridor subgraph reduction or problem decomposition to remain tractable.
2. **Qubit Scaling:** Explicit step-indexed routing plus $m$-bit battery registers scale as $\mathcal{O}(|E|\cdot T + T \cdot m)$, which grows quickly with horizon $T$ and battery resolution $2^m$.
3. **Classical Simulation Bottlenecks:** Simulating $n$ qubits via Qiskit Aer statevector requires $\mathcal{O}(2^n)$ memory, and Monte Carlo noisy trajectory simulation scales linearly with shot count and two-qubit gate count.
4. **Penalty Coefficient Sensitivity:** Overly large $P$ widens the Ising spectral range and increases phase-wrapping sensitivity; overly small $P$ risks misranking infeasible states.
5. **Noise Model Assumptions:** The simulated NISQ noise uses uniform Markovian 1Q/2Q depolarizing errors and symmetric readout errors without hardware-topology SWAP routing overhead, crosstalk, or non-Markovian drift.
6. **No Demonstrated Quantum Advantage:** Classical Dijkstra and HiGHS MILP solve 5–8 node instances in milliseconds, whereas Aer simulation requires seconds. This framework studies formulation exactness, constraint-preserving mixers, and NISQ noise sensitivity rather than claiming quantum runtime superiority.
