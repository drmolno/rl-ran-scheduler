# ran-scheduler: learned vs classic downlink schedulers

> **This is a learning project.** I built it to explore radio resource
> management (RRM) and reinforcement learning (RL) hands-on, coming from a
> background in control, estimation and optimisation rather than telecom.
> The simulator is deliberately small and simplified. It is a sandbox for
> asking questions, not a validated system-level simulator, and the results
> should be read in that spirit.

## The question

*When does a learned scheduler beat the standard heuristics, and why?*

With full buffers, proportional fair (PF) scheduling is already
asymptotically optimal for its own objective: it is a greedy gradient step on
the sum of log average throughputs. An RL agent in that setting would mostly
rediscover PF. The interesting regime is where the heuristics are genuinely
heuristic:

* **bursty, delay-sensitive traffic** with hard deadlines, mixed with
  delay-tolerant traffic;
* **time-correlated fading**, where a policy could anticipate fades;
* **delayed CQI**, where the scheduler acts on stale channel reports and
  predicting the channel from history should help.

## Model (v1)

One cell, downlink, one resource per TTI (1 ms). Each TTI the scheduler gives
the resource to exactly one user.

| Component | Choice |
|---|---|
| Users | 6 users at different distances (mean SNR from -3 to 20 dB) |
| Fading | Rayleigh, per-user AR(1) (Gauss-Markov) complex gain, `h[t+1] = ρ h[t] + sqrt(1-ρ²) w[t]`, with `ρ = J0(2π f_D T)` from the Jakes/Clarke model |
| Rate | Capped Shannon, `min(log2(1+SNR), 5.55)` bit/s/Hz, times 5 MHz × 1 ms |
| CQI | Optionally delayed by `d` slots |
| Link adaptation | Rate chosen from the reported SNR plus an OLLA back-off; if it exceeds what the actual channel supports, the block fails (no HARQ in v1) |
| Traffic | 3 full-buffer users (eMBB-like) and 3 deadline users: Poisson arrivals of 2 kbit packets, deadline 5 slots, late packets dropped |
| Reward (RL) | PF utility gain of the full-buffer users minus a penalty per dropped deadline packet |

Metrics are reported separately: full-buffer throughput, Jain's fairness
index, deadline miss rate and block error rate.

## Baselines

1. **Round robin (RR)**: cycle through users with data. Channel-blind.
2. **Max C/I**: `argmax r_i`. Maximises cell throughput, very unfair.
3. **Proportional fair (PF)**: `argmax r_i / R_i`, with `R_i` an exponential
   moving average of delivered throughput.
4. **M-LWDF**: `argmax a_i W_i r_i / R_i` for deadline users, where `W_i` is
   the head-of-line delay and `a_i = -log(δ)/T`. A max-weight
   (Lyapunov-drift) policy: throughput-optimal, but not designed to minimise
   deadline misses.

## First results (baselines only)

![Load sweep](figures/baselines_load.png)

* At low load PF ≈ M-LWDF.
* At high load M-LWDF cuts deadline misses relative to PF (about 20% vs 34%
  at 0.6 packets/slot) at the cost of full-buffer throughput. It is a
  trade-off, not dominance.
* RR misses deadlines even at low load: with 6 users and a 5-slot deadline a
  user can wait longer than its deadline for its turn.
* A single slot of CQI delay increases PF's miss rate from about 18% to 34%
  (see `figures/baselines_cqi_delay.png`). None of the heuristics exploit
  channel correlation, which is where a learned or model-based (Kalman)
  scheduler could gain.

## Roadmap

- [x] Environment, four baselines, load and CQI-delay sweeps
- [ ] PPO (stable-baselines3) agent vs baselines
- [ ] Kalman channel predictor + PF as a model-based baseline for delayed CQI
- [ ] Per-user speeds (mixed pedestrians and vehicles): CQI goes stale at a
      different rate per user, which a learned or predictive scheduler can exploit
- [ ] Own DQN / policy-gradient agent in PyTorch
- [ ] Permutation-equivariant policy for a varying number of users: a shared
      per-user scoring network (a learned index policy, like PF's `r_i / R_i`),
      then self-attention between users; train on 6 users, test on 4 and 10
- [ ] Multiple resource blocks per TTI with frequency-selective fading

## Usage

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
pip install -e .

pytest                          # tests
python scripts/baselines_sweep.py --seeds 5
```

## Layout

```
src/ransched/
  channel.py      AR(1) fading, Doppler, rate mapping, delayed CQI
  traffic.py      full-buffer and deadline buffers
  env.py          Gymnasium environment (state, action, reward, OLLA)
  schedulers.py   RR, Max C/I, PF, M-LWDF
  evaluate.py     episodes on fixed seeds, metrics
scripts/          experiments and plots
tests/            sanity tests (channel statistics, buffers, env, OLLA)
```

## Acronyms and terms

| Term | Meaning |
|---|---|
| **3GPP** | 3rd Generation Partnership Project: the body that writes the LTE and 5G NR standards |
| **ACK / NACK** | Acknowledgement / negative acknowledgement: the receiver's report of whether a block was decoded |
| **AR(1)** | First-order autoregressive process; here a Gauss-Markov model of the fading gain |
| **BLER** | Block error rate: the fraction of transmitted blocks that fail to decode |
| **CN(0,1)** | Circularly symmetric complex Gaussian with zero mean and unit variance |
| **CQI** | Channel quality indicator: the user's quantised report of its channel quality |
| **DQN** | Deep Q-network: value-based deep RL with experience replay and a target network |
| **eMBB** | Enhanced mobile broadband: the high-throughput, delay-tolerant 5G service class |
| **EMA** | Exponential moving average |
| **f_D** | Maximum Doppler frequency, `v f_c / c` |
| **HARQ** | Hybrid automatic repeat request: retransmission with soft combining (not modelled in v1) |
| **HOL delay** | Head-of-line delay: how long the oldest packet in a queue has waited |
| **Jain's index** | Fairness measure `(Σx)² / (N Σx²)`: 1 if all users are equal, 1/N if one user takes everything |
| **J0** | Bessel function of the first kind, order 0; the autocorrelation of Jakes fading |
| **LTE** | Long Term Evolution: the 4G radio standard |
| **Max C/I** | Maximum carrier-to-interference scheduling: always serve the best channel |
| **MCS** | Modulation and coding scheme: sets how many bits fit in a resource |
| **M-LWDF** | Modified largest weighted delay first: a delay-aware PF scheduler |
| **MDP** | Markov decision process |
| **NR** | New Radio: the 5G radio standard |
| **OLLA** | Outer-loop link adaptation: an ACK/NACK-driven SNR offset that steers BLER to a target |
| **PF** | Proportional fair scheduling |
| **PPO** | Proximal policy optimisation: an on-policy actor-critic RL algorithm |
| **PRB** | Physical resource block: the smallest frequency-time unit a scheduler assigns (one per TTI in v1) |
| **RAN** | Radio access network |
| **RL** | Reinforcement learning |
| **RR** | Round robin |
| **RRM** | Radio resource management: scheduling, link adaptation, power control and similar |
| **SNR** | Signal-to-noise ratio |
| **TTI** | Transmission time interval: one scheduling period, 1 ms here |
| **URLLC** | Ultra-reliable low-latency communication: the 5G service class with tight deadlines |
| **VoIP / XR** | Voice over IP / extended reality: examples of delay-sensitive traffic |
