from collections import defaultdict, deque
from typing import Deque, Dict, Tuple


class TransactionVelocityMonitor:
    """Tracks per-card sliding-window transaction count and spend volume."""

    def __init__(self, window_seconds: float = 300.0) -> None:
        self.window_seconds = window_seconds
        self._events: Dict[str, Deque[Tuple[float, float]]] = defaultdict(deque)

    def record(self, card_id: str, timestamp: float, amount: float) -> Dict[str, float]:
        q = self._events[card_id]
        q.append((timestamp, float(amount)))
        cutoff = timestamp - self.window_seconds
        while q and q[0][0] < cutoff:
            q.popleft()
        total_amt = sum(a for _, a in q)
        return {
            "tx_count": float(len(q)),
            "window_spend": round(total_amt, 2),
            "avg_ticket": round(total_amt / len(q), 2),
        }
