"""Traffic and per-user buffers.

Two traffic classes:

* Full buffer (eMBB-like, delay tolerant): always has data. Models a big
  download; only throughput and fairness matter.
* Deadline (delay sensitive, URLLC/VoIP/XR-like): packets of fixed size arrive
  as a Poisson process; a packet not fully delivered within `deadline` slots
  of its arrival is dropped (counted as a deadline miss).

Buffers are FIFO and bit-granular: a slot may deliver part of a packet; the
packet leaves the queue when its last bit is sent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Packet:
    arrival: int      # slot index of arrival
    bits: float       # bits still to send


@dataclass
class UserBuffer:
    full_buffer: bool
    arrival_rate: float = 0.0   # packets per slot (Poisson mean)
    packet_bits: float = 0.0
    deadline: int = 0           # slots; packet must be done before age reaches this
    queue: deque = field(default_factory=deque)

    # --- per-step counters (reset by the env each slot) ---
    arrived: int = 0
    dropped: int = 0
    completed: int = 0

    def reset(self) -> None:
        self.queue.clear()

    def arrive(self, t: int, rng: np.random.Generator) -> None:
        self.arrived = 0
        if self.full_buffer:
            return
        k = rng.poisson(self.arrival_rate)
        for _ in range(k):
            self.queue.append(Packet(t, self.packet_bits))
        self.arrived = k

    def drop_expired(self, t: int) -> None:
        """Drop packets that can no longer make it: age >= deadline.

        Packets are FIFO by arrival, so expired ones are all at the head.
        A packet that arrived in slot a can be served in slots a .. a+deadline-1.
        """
        self.dropped = 0
        if self.full_buffer:
            return
        while self.queue and t - self.queue[0].arrival >= self.deadline:
            self.queue.popleft()
            self.dropped += 1

    def serve(self, capacity_bits: float) -> float:
        """Send up to `capacity_bits`; return bits actually delivered."""
        self.completed = 0
        if self.full_buffer:
            return capacity_bits
        delivered = 0.0
        while self.queue and capacity_bits > 0:
            head = self.queue[0]
            sent = min(head.bits, capacity_bits)
            head.bits -= sent
            capacity_bits -= sent
            delivered += sent
            if head.bits <= 0:
                self.queue.popleft()
                self.completed += 1
        return delivered

    # --- observables for schedulers ---
    def queue_bits(self) -> float:
        return np.inf if self.full_buffer else sum(p.bits for p in self.queue)

    def hol_delay(self, t: int) -> int:
        """Head-of-line delay in slots (0 if the queue is empty)."""
        if self.full_buffer or not self.queue:
            return 0
        return t - self.queue[0].arrival

    def has_data(self) -> bool:
        return self.full_buffer or bool(self.queue)
