"""
"Invito" election strategy variant.

Three strategies shipped in this module:

- :class:`HeartbeatTimeoutDetection` — unchanged from the default;
  splits and merges are still detected via heartbeat timeout.
- :class:`LeaderInvitation` — **only the current leader** may start an
  election when it detects an anomaly.  Non-leaders silently ignore
  detected anomalies.
- :class:`LeadershipReconciliation` — highest **packet count** wins;
  ties are broken by highest node ID.  Only sub-swarm leaders send
  their data to the new leader (``FROM_SUB_LEADERS`` collection mode).

Usage::

    from src.strategies_invito import (
        HeartbeatTimeoutDetection,
        LeaderInvitation,
        LeadershipReconciliation,
    )

    UAVClass = make_uav_viz(
        cluster_index=0,
        waypoints=LEFT_WAYPOINTS,
        group_size=n_left,
        anomaly_strategy=HeartbeatTimeoutDetection(),
        invitation_strategy=LeaderInvitation(),
        reconciliation_strategy=LeadershipReconciliation(),
    )

.. important::
    :class:`LeadershipReconciliation` is **stateful** — each UAV instance
    must own a separate strategy instance.  Do **not** share one object
    across UAV classes.

    For full packet-count-based leader selection the election mixin should
    call ``reconciliation_strategy.record_candidate(sender_id, packet_count)``
    whenever it receives an ``"election"`` message that carries a
    ``"packet_count"`` field (broadcast by :class:`LeaderInvitation`).
    Without that hook candidates whose counts have not been recorded are
    assumed to have **0 packets**, so ties revert to highest-ID ordering.
"""
from __future__ import annotations

from typing import Dict, Set

from src.strategies import (
    AnomalyResult,
    CollectionMode,
    ElectionContext,
    InvitationStrategy,
    ReconciliationStrategy,
    AnomalyDetectionStrategy
)


# Re-use the same timeout constant the mixin uses by default.
# Strategies that need a different threshold can define their own.
_DEFAULT_PEER_TIMEOUT = 5.0


# ── Anomaly Detection ─────────────────────────────────────────────────────


class HeartbeatTimeoutDetection(AnomalyDetectionStrategy):
    """Detect splits via heartbeat timeout (member → lead interaction).

    A peer whose last heartbeat is older than ``peer_timeout`` seconds
    is considered out of range.  If the lost peer was the current leader,
    a ``"split"`` trigger is returned; otherwise the lost peers are
    reported but no election trigger is raised.

    Merge detection is handled separately by the mixin when a heartbeat
    from a previously-unknown peer arrives (see
    :pymethod:`ElectionMixin.handle_packet`).
    """

    def __init__(self, peer_timeout: float = _DEFAULT_PEER_TIMEOUT) -> None:
        self.peer_timeout = peer_timeout

    def check_for_anomaly(self, ctx: ElectionContext) -> AnomalyResult:
        lost: Set[int] = set()
        for peer_id, last_seen in ctx.peer_last_seen.items():
            if ctx.current_time - last_seen > self.peer_timeout:
                lost.add(peer_id)

        if not lost:
            return AnomalyResult()

        trigger = None
        if ctx.current_leader_id in lost:
            trigger = "split"

        return AnomalyResult(lost_peers=lost, trigger=trigger)


# ── Invitation ─────────────────────────────────────────────────────────────


class LeaderInvitation(InvitationStrategy):
    """Only the current leader may start a new election.

    When a non-leader node detects an anomaly (e.g. a peer disappears or a
    new peer appears after a merge), the event is silently discarded.
    Only the node that currently holds the leader role will broadcast an
    ``"election"`` message to kick off a new round.

    The outgoing election message carries a ``"packet_count"`` field
    (own packets + election buffer) so that :class:`LeadershipReconciliation`
    instances on other nodes can compare totals when choosing a winner.
    """

    def should_start_election(
        self, ctx: ElectionContext, anomaly: AnomalyResult,
    ) -> bool:
        if anomaly.trigger is None:
            return False
        # On a "split" the leader itself was lost, so the detecting node is
        # by definition a non-leader.  The leaderless partition must elect a
        # new leader, so any surviving member is allowed to start the round.
        if anomaly.trigger == "split":
            return True
        # For the "merge" trigger keep the leader-only rule:
        # both partitions still have a leader and only they negotiate.
        return ctx.is_leader

    def build_election_message(self, ctx: ElectionContext) -> dict:
        total = sum(ctx.packets.values()) + sum(ctx.election_buffer.values())
        return {
            "msg_type": "election",
            "sender_type": "uav",
            "sender_id": ctx.my_id,
            "packet_count": total,
        }


# ── Reconciliation ─────────────────────────────────────────────────────────


class LeadershipReconciliation(ReconciliationStrategy):
    """Highest *packet count* wins; ties broken by highest node ID.

    Collection mode is :attr:`CollectionMode.FROM_SUB_LEADERS`: after the
    election only the leaders of the sub-swarms that formed during the split
    send their buffered data to the new leader.  Ordinary members keep their
    data locally until the next reconciliation.

    Because the :meth:`choose_leader` interface does not carry remote
    candidates' packet counts, this strategy is **stateful**.  Call
    :meth:`record_candidate` with the sender ID and count whenever an
    incoming ``"election"`` message contains a ``"packet_count"`` field.
    Candidates whose counts have never been recorded are treated as having
    **0 packets** so that the tiebreaker (highest ID) still produces a
    deterministic result.
    """

    def __init__(self) -> None:
        # Maps node_id → total packets advertised in their election message
        self._known_counts: Dict[int, int] = {}

    def record_candidate(self, node_id: int, packet_count: int) -> None:
        """Store the packet count advertised by *node_id* in an election message.

        Should be called by the mixin (or a wrapper) each time an incoming
        ``"election"`` message with a ``"packet_count"`` key is processed.
        """
        self._known_counts[node_id] = packet_count

    def choose_leader(self, ctx: ElectionContext, candidates: Set[int]) -> int:
        # Refresh own count from live context every time we are asked to decide.
        self._known_counts[ctx.my_id] = (
            sum(ctx.packets.values()) + sum(ctx.election_buffer.values())
        )

        def _score(nid: int) -> tuple:
            # Primary key: packet count (higher → better leader).
            # Secondary key: node ID (higher → breaks ties deterministically).
            return (self._known_counts.get(nid, 0), nid)

        return max(candidates, key=_score)

    def get_collection_mode(self) -> CollectionMode:
        return CollectionMode.FROM_SUB_LEADERS
