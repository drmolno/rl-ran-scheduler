# ran-scheduler: learned vs classic downlink schedulers

> **This is a learning project.** I built it to explore radio resource
> management (RRM) and reinforcement learning (RL) hands-on, coming from a
> background in control, estimation and optimisation rather than telecom.
> The simulator is deliberately small and simplified. It is a sandbox for
> asking questions, not a validated system-level simulator, and the results
> should be read in that spirit.

## The system: downlink scheduling in a cell

A mobile network is built from **cells**. Each cell is served by a base
station (in 5G called a gNB) that talks to the phones and other devices
(**UEs**, user equipment) in its coverage area. This project is about the
**downlink**: data flowing from the base station to the users, e.g. a video
being streamed or a voice call being received.

**The resource.** The base station has a fixed radio spectrum (here 5 MHz) and
splits it in time into short **TTIs** (transmission time intervals) of 1 ms.
In real LTE/NR the spectrum is also split into **PRBs** (physical resource
blocks) in frequency, and several users can be served in the same TTI. In
this project there is one resource per TTI, so the base station serves
exactly one user per millisecond.

**The scheduler** is the algorithm in the base station that decides, every
TTI, who gets the resource. It runs 1000 times per second, so it must be
fast and simple. It is the core of radio resource management (RRM), together
with link adaptation, power control and admission control.

**Why it is not trivial.** Users differ in two ways:

* **Channel quality.** A user close to the base station has a high
  signal-to-noise ratio (SNR) and can receive many bits per TTI. A user at
  the cell edge has a low SNR and gets few. On top of this, every user's
  channel fluctuates over milliseconds (**fast fading**) because the signal
  arrives over many reflected paths that interfere, and the pattern changes
  as the user moves. Faster movement means faster fluctuation (larger
  **Doppler** frequency).
* **Traffic.** Some users download large files and always have data
  waiting (**full buffer**). They care about throughput. Others send small
  packets that must arrive within a few milliseconds (voice, gaming,
  industrial control). A packet that misses its deadline is useless and is
  dropped.

So the scheduler balances three goals that conflict: **total throughput**
(serve users when their channel is good), **fairness** (don't starve users
with poor channels), and **latency** (serve deadline packets on time).

**The control loop.** The scheduler does not see the channel directly:

```
 ┌───────────────────────── Base station ─────────────────────────┐
 │                                                                │
 │   (2) Scheduler              (3) Link adaptation               │
 │   which user?      ───────►  how many bits? (+ OLLA)           │
 │   (uses CQI, queues,                │                          │
 │    waiting times)                   │                          │
 │        ▲                    ▲       │                          │
 └────────┼────────────────────┼───────┼──────────────────────────┘
          │                    │       │
   (1) CQI report      (4) ACK/NACK    │  data to the chosen user
          │                    │       ▼
 ┌────────┴────────────────────┴──────────────────────────────────┐
 │                        Users (UEs)                             │
 └────────────────────────────────────────────────────────────────┘
```

1. Each UE measures its channel and reports a quantised **CQI** (channel
   quality indicator). The report arrives a few TTIs late. (In this
   simulator the report is the exact SNR, not quantised, with an optional
   delay.)
2. The **scheduler** picks a user from the CQIs, the queue lengths, how long
   packets have waited and how much each user has received recently.
3. **Link adaptation** picks a modulation and coding scheme (**MCS**), i.e.
   how many bits to send, from the reported CQI. If the actual channel has
   become worse than reported, the block fails to decode.
4. The UE answers **ACK** (decoded) or **NACK** (failed). An outer loop
   (**OLLA**) uses these to back off the rate so that about 10% of blocks
   fail, a standard target.

In control terms: the scheduler is a feedback controller acting on delayed,
quantised measurements of a stochastic system (the fading channels) with
queue dynamics (the buffers).

**Measuring performance.** A few quantities appear throughout:

* **Rate** `r_i(t)`: how many bits user `i` *would* receive if served in
  TTI `t`. It follows from the user's current SNR via the MCS
  (roughly `log2(1 + SNR)` bits per second per Hz of bandwidth).
* **Throughput**: the bits a user *actually* receives per second, averaged
  over time. A user only gets bits in the TTIs it is served, so throughput
  depends both on the user's channel and on how often the scheduler picks it.
* **Average throughput** `R_i(t)`: the scheduler's running estimate of user
  `i`'s throughput, an exponential moving average over roughly the last
  100 TTIs. `R̄_i` (with a bar) is the long-run average it tracks.
* **Fairness**: how evenly throughput is shared. Jain's index is 1 when all
  users get the same and 1/N when one user gets everything.

Maximising total throughput alone means always serving the users with the
best channels and starving the cell edge. The standard compromise is to
maximise **Σᵢ log R̄_i**, the *proportional fairness* utility. Because of the
logarithm, raising any user's throughput by 1% is worth the same, so taking a
little from a user with a lot to give a lot (relatively) to a user with
little is a gain, and starving anyone (`log 0 = −∞`) is never optimal.

Formally (Kelly, 1997), an allocation of throughputs `x*` is *proportionally
fair* if for every other feasible allocation `x` the sum of relative changes
is not positive, `Σᵢ (x_i − x*_i) / x*_i ≤ 0`: no reallocation gains more in
percentage terms than it loses. Since the gradient of `Σᵢ log x_i` is
`1/x_i`, this is exactly the optimality condition for maximising
`Σᵢ log x_i`, which is why that sum is called the PF utility.

**Classic schedulers** are simple index rules: compute a score per user and
serve the user with the highest score. Round robin ignores the channel;
Max C/I serves the best channel (`argmax r_i`); proportional fair (PF) serves
the user whose channel is best *relative to its own recent average*
(`argmax r_i / R_i`); M-LWDF additionally weights by how long the user's
oldest packet has waited. They are described below.

## Why a learned scheduler?

The classic schedulers are hand-designed rules, each derived for an idealised
setting. Scheduling itself is a **sequential decision problem**: every TTI
the scheduler observes the state of the cell (channel reports, queues,
waiting times), takes an action (who to serve), and the action affects the
future (queues drain or grow, averages change, deadlines approach). That is a
Markov decision process (MDP), and **reinforcement learning (RL)** learns a
policy for an MDP from interaction with a simulator, without a hand-derived
rule. Applying machine learning to RRM is an active research topic for
5G-Advanced and 6G.

The catch is that a learned policy is only interesting where the
hand-designed rules are not already optimal.

## The question

*When does a learned scheduler beat the standard heuristics, and why?*

**Where the heuristics are already (near-)optimal.** The PF rule
`argmax r_i / R_i` is not arbitrary. Serving user `k` for one TTI raises its
average by about `ε·r_k` (ε = 1/window), so the utility Σᵢ log R_i rises by
about `ε·r_k / R_k`. Serving the user with the largest `r_k / R_k` therefore
gives the largest immediate gain: PF is a greedy stochastic-gradient step on
the PF utility. When every user always has data (full buffers) and the channel
statistics are stationary, it converges to the maximum of that objective.
The guarantee is asymptotic: it holds for long-run averages and in the limit
of a long averaging window (small step size), and with a finite window it
is near-optimal. An RL agent in that setting would mostly rediscover PF.

**Where they are genuinely heuristic.** With bursty traffic and deadlines,
PF has no notion of delay at all, and the guarantee is gone. M-LWDF adds
delay awareness and keeps queues stable whenever any scheduler can, but
stability is not the same as meeting short deadlines, and no closed-form
optimal policy is known. So the interesting regime is:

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
| Users | 6 users at different distances (mean SNR from -3 to 20 dB). *Mean SNR* is the SNR averaged over fast fading, set by path loss (distance); it is fixed per user |
| Fading | [Rayleigh fading](https://en.wikipedia.org/wiki/Rayleigh_fading), per-user [AR(1)](https://en.wikipedia.org/wiki/Autoregressive_model) (Gauss-Markov) complex gain, `h[t+1] = ρ h[t] + sqrt(1-ρ²) w[t]`, with `ρ = J0(2π f_D T)` from the Jakes/Clarke model (see "Jakes's model" and "Doppler power spectral density" on the Rayleigh fading page) |
| Rate | Capped [Shannon capacity](https://en.wikipedia.org/wiki/Shannon%E2%80%93Hartley_theorem), `min(log2(1+SNR), 5.55)` bit/s/Hz, times 5 MHz × 1 ms. Shannon's `log2(1+SNR)` is the highest error-free rate the noise allows (more SNR means more distinguishable signal levels per symbol); real codes and MCS tables operate a few dB below it, and the cap stands for the highest MCS |
| CQI | Optionally delayed by `d` slots |
| Link adaptation | Rate chosen from the reported SNR plus an OLLA back-off; if it exceeds what the actual channel supports, the block fails (no HARQ in v1) |
| Traffic | 3 full-buffer users (eMBB-like) and 3 deadline users: Poisson arrivals of 2 kbit packets, deadline 5 slots, late packets dropped |
| Reward (RL) | PF utility gain of the full-buffer users minus a penalty per dropped deadline packet |

**Two traffic classes with different objectives.** The full-buffer users have
no packets and no deadlines: their buffer is modelled as infinite, so a slot
given to them is always fully used, and what matters for them is throughput
and fairness (the PF utility, the sum of log average throughputs). The
deadline users have the opposite profile: their throughput is fixed by what
arrives, and what matters is the fraction of packets that miss the 5 ms
deadline. This mirrors the usual split between *elastic* traffic (downloads,
where more is better) and *delay-critical* traffic (voice, control, URLLC; in
5G each flow has a QoS class with a packet delay budget). The two classes
compete for the same slots, and the RL reward combines the two objectives
with an exchange rate `c` (see below).

**Capacity of one resource.** At very high SNR the rate saturates at the cap:
5.55 bit/s/Hz × 5 MHz × 1 ms ≈ 27.8 kbit per TTI, i.e. a peak cell
throughput of about 28 Mbit/s, or about 14 deadline packets in one TTI.
That is the order of magnitude of a real 5 MHz carrier with one antenna and
64-QAM. Real 5G cells reach far more with wider bandwidth (e.g. 100 MHz),
MIMO (several parallel data streams) and higher-order modulation; this
project keeps one small resource because the question is about *who* gets
it, not how big it is.

(The traffic mix follows the 5G usage scenarios: **eMBB**, enhanced mobile
broadband, i.e. high-throughput traffic like video and downloads, and
**URLLC**, ultra-reliable low-latency communication, i.e. small packets with
tight deadlines. The third scenario, mMTC, massive numbers of low-rate
machine devices, is not modelled.)

**Packets and slots.** A deadline packet (2000 bits) fits in one slot when
the spectral efficiency is at least 0.4 bit/s/Hz (SNR ≈ −5 dB). Buffers are
served bit by bit in FIFO order, so a user near the base station often clears
several packets in one slot, while the cell-edge user (−3 dB mean SNR) can't
fit a whole packet in about half of its slots and needs two or more. A
packet leaves the queue when its last bit is sent, or is dropped when its
deadline passes.

Metrics are reported separately: full-buffer throughput, Jain's fairness
index, deadline miss rate and block error rate.

## Baselines

1. **Round robin (RR)**: cycle through the users in a fixed order, skipping
   users with empty buffers. It ignores the channel, the traffic class and
   waiting times. Full-buffer users are always in the rotation; deadline
   users only when a packet is waiting. RR equalises time, not throughput,
   and because a user can wait for up to 5 other users before its turn, it
   misses deadlines even at low load.
2. **Max C/I**: `argmax r_i`. Maximises cell throughput, very unfair.
3. **Proportional fair (PF)**: `argmax r_i / R_i`, with `R_i` an exponential
   moving average of delivered throughput. It does not distinguish the
   traffic classes either, but deadline users receive little and so have a
   small `R_i`, which makes PF favour them whenever they have data, without
   any notion of urgency.
4. **M-LWDF**: `argmax a_i W_i r_i / R_i` for deadline users, where `W_i` is
   the head-of-line delay and `a_i = -log(δ)/T`. The weight `a_i` encodes
   how strict the user's delay requirement is: `T` is the delay target and
   `δ` the acceptable probability of exceeding it, so a shorter deadline or a
   stricter target gives more priority per slot of waiting. (If the delay
   tail decays like `e^(−θT)`, meeting `P(W > T) = δ` needs `θ = −log(δ)/T`.)
   Here all deadline users share `T` and `δ`, so `δ` sets the balance between
   the two traffic classes and is swept like PPO's drop penalty. A max-weight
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

![CQI delay sweep](figures/baselines_cqi_delay.png)

* With **delayed CQI** the scheduler acts on a channel report that is a few
  slots old. The channel may have faded since, so the chosen rate can be too
  high and the block fails. The **block error rate** (right panel) is the
  fraction of transmissions lost this way. It is 0 with fresh CQI and is held
  near the 10% target by OLLA otherwise (12–16% here). With fresh CQI no
  block can fail, which is why the load sweep above has no BLER panel.
* A single slot of CQI delay increases PF's miss rate from about 18% to 34%,
  and every scheduler loses throughput and fairness: OLLA's back-off lowers
  the rate, and decisions are made on stale channel values. None of the
  heuristics exploit the channel correlation to predict the current channel,
  which is where a learned or model-based (Kalman) scheduler could gain.

## First RL result: PPO vs baselines (fresh CQI, load 0.3)

**The RL problem (MDP).** Every TTI the agent sees the **state**, takes an
**action**, and receives a **reward**:

* **State:** 5 numbers per user, 30 in total, all scaled to [0, 1]: the
  reported rate (channel quality), the queue length, the head-of-line delay
  relative to the deadline, the PF average throughput `R_i`, and a flag for
  the traffic class. These are the same quantities the heuristics use.
* **Action:** which user gets the TTI (one of 6).
* **Reward:**

      r_t = Σ_{full-buffer i} log(R_i(t+1) / R_i(0)) − c · (packets dropped in slot t)

  The first term is the PF utility of the full-buffer (elastic) users;
  dividing by the initial value `R_i(0)` only shifts it by a constant, to
  keep numbers near 0. The second term charges `c` per dropped deadline
  packet. Summed over an episode, the return is the PF utility summed over
  all TTIs minus `c` times the number of drops.

  *Why the average `R_i` and not the bits delivered in this TTI?* Only one
  user is served per TTI, so the immediate delivered rate is 0 for all the
  others: a log of it would be −∞ every TTI, and fairness at the level of a
  single TTI is meaningless. A linear reward on delivered bits would instead
  reward total throughput only, whose optimal policy is Max C/I. Users
  experience throughput over hundreds of milliseconds, and the averaging
  window of `R_i` (100 TTIs) sets the time scale over which fairness is
  demanded. The immediate rate still drives the reward: serving user `k`
  moves `R_k` by `ε (r_k − R_k)`, so the action's effect shows up in
  `R(t+1)`.

The goal is a **policy**, a map from state to action, that maximises the
expected **discounted return** Σ γᵗ r_t. The **discount factor** γ = 0.99
means rewards about 100 TTIs ahead still count, which covers both the
5-TTI deadlines and the 100-TTI averaging window of `R_i`.

*Why discount at all?* Scheduling is a continuing task: a cell never stops,
and what we actually care about is the long-run average reward, with no
preference for "now" over "later". Discounting is a standard device that
makes the problem tractable: it keeps returns finite in a task without an
end, makes the Bellman equations a contraction (so value estimates
converge), and reduces the variance of the policy-gradient estimates,
because noisy rewards far in the future are down-weighted. The price is
bias: the agent effectively optimises over a horizon of about
`1/(1 − γ)` TTIs and ignores consequences beyond it. So γ is a heuristic,
tuned as a hyperparameter, not part of the problem. (The direct
alternative is average-reward RL, which is less common in standard
libraries.) All results are evaluated on the undiscounted metrics: throughput,
fairness, miss rate.

**The agent.** **PPO** (proximal policy optimisation) is a standard
policy-gradient RL algorithm. It is the usual first choice for discrete
actions because it is stable and needs little tuning. It trains two small
neural networks:

* the **policy** (actor): state → probability of serving each user;
* the **value function** (critic): state → predicted future return. It is
  used to judge whether an action turned out better or worse than expected.

Both are **MLPs** (multi-layer perceptrons, i.e. plain fully connected
networks) with two hidden layers of 64 units. PPO alternates between
running the current policy in the simulator and updating the networks by
gradient ascent; a clipped objective stops a single update from changing
the policy too much (the "proximal" part). The agent explores by sampling
users from the policy's probabilities; when evaluated, it serves the most
probable user.

Implementation details, all standard:

* **stable-baselines3** is a widely used PyTorch library of RL algorithms;
  **sb3-contrib** adds **MaskablePPO**, PPO with **action masking**: users
  with empty buffers get probability 0, so the agent never wastes a TTI on
  them. The heuristics skip empty users too, so both compete on equal terms.
* **Reward normalisation:** rewards are divided by a running estimate of the
  return's standard deviation. This only changes the scale, not the best
  policy, and keeps training stable when `c` is large.
* **Training length:** 1M TTIs per setting (about 17 minutes of simulated
  time, 500 episodes of 2 s, about 10 minutes on a laptop CPU). Training
  and evaluation use different random seeds.

**Comparing fairly.** The exchange rate `c` is a modelling choice, so
instead of fixing it we train one agent per value of `c` and compare
**trade-off curves**: deadline miss rate against PF utility. M-LWDF gets the
same treatment over its own parameter δ.

![Trade-off](figures/tradeoff_load0.3_cqid0.png)

* PPO's curve lies above and to the left of M-LWDF's: at the same deadline
  miss rate it achieves higher PF utility (throughput *and* fairness among
  the full-buffer users), and it has a higher return than PF and M-LWDF
  at every `c` tested.
* At the largest penalty (`c = 50`) it trades away fairness among the
  downloaders (Jain 0.63).
* **Caveats:** one scenario, one training seed per point, 5 evaluation
  seeds; the heuristics' other knobs (e.g. the PF averaging window) are
  not tuned. *Why* PPO wins is not established yet. A plausible hypothesis is
  that it waits for good channel states within a packet's deadline slack,
  using the fading correlation, where M-LWDF serves by urgency.
* **Fixed cell layout:** every episode, in training and evaluation, uses the
  same six users at the same mean SNRs in the same order. The agent can
  therefore memorise the cell ("user 5 is the weak deadline user") instead
  of inferring it from the observation, so part of its gain may be
  overfitting to this layout. The heuristics cannot do this: they apply the
  same formula to any cell.

Design note: a first reward used the per-slot *increment* of the utility,
which telescopes over an episode, so only the final throughput state
counted while drops counted in every slot. PPO trained on it lost to the
baselines on its own objective. See the docstring in `env.py`.

## Roadmap

- [x] Environment, four baselines, load and CQI-delay sweeps
- [x] PPO (stable-baselines3) agent vs baselines, drop-penalty sweep
- [ ] Explain the PPO gain: inspect decisions (does it wait for channel peaks within the deadline?)
- [ ] PPO with delayed CQI and other loads; multiple training seeds
- [ ] Randomise user positions (mean SNRs) and order per episode (domain
      randomisation); evaluate on layouts not seen in training, to test whether
      the agent learned a scheduling policy or just this cell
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
python scripts/train_ppo.py --drop-penalty 5 --timesteps 1000000   # ~10 min on CPU
python scripts/tradeoff_plot.py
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

## Further reading

* [Rayleigh fading](https://en.wikipedia.org/wiki/Rayleigh_fading) (Wikipedia):
  why multipath gives a complex Gaussian gain, the Doppler spectrum, and
  Jakes's model for simulating it.
* [Shannon–Hartley theorem](https://en.wikipedia.org/wiki/Shannon%E2%80%93Hartley_theorem)
  (Wikipedia): the capacity `B log2(1 + SNR)` of a noisy channel.
* D. Tse and P. Viswanath, *Fundamentals of Wireless Communication*,
  Cambridge University Press, 2005, chapter 2 (the wireless channel) and
  chapter 6 (multiuser diversity and proportional fair scheduling). A free
  PDF is available from the authors.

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

## License

MIT, see [LICENSE](LICENSE).
