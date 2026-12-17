# SPDX-License-Identifier: Apache-2.0
"""Extra TP4 routing and READY checks for the pinned GLM Direct Guard worker."""

import hashlib
import json
import re
from copy import deepcopy
from ipaddress import IPv4Address
from urllib.parse import urlsplit

from .ownership import FIRST, storage_layout

RANKS = 4
FAMILIES = {"glm53": (64, (0,)), "muse": (64, (0,))}
_READY_STATUSES = {
    ("MISS", None),
    ("HIT", "LOCAL_G2"),
    ("FETCHING", "LOCAL_G2"),
    ("FETCHABLE", "REMOTE_G2"),
    ("FETCHING", "REMOTE_G2"),
}


def geometry(env):
    family = env.get("D35_FAMILY", "glm53")
    width, groups = FAMILIES[family]
    group = int(env.get("D35_GROUP_ID", groups[0]))
    if group not in groups:
        raise ValueError(f"{family} needs one eligible group in {groups}, got {group}")
    return family, width, group


def verify_geometry(config):
    extra = config.extra_config
    if "d35_family" not in extra:
        return  # Unmodified upstream smoke exercises a synthetic group.
    expected = [(extra["d35_group_id"], extra["router_hint_block_size"])]
    observed = [(g.group_id, g.tokens_per_block) for g in config.groups]
    if observed != expected or config.cache.tokens_per_hash != expected[0][1]:
        raise ValueError(
            f"D35 {extra['d35_family']} expected group/width {expected}, "
            f"actual {observed} and hash width {config.cache.tokens_per_hash}. "
            "Match D35_GROUP_ID and both router cache_group_id values."
        )
    if not config.enable_kv_cache_events or not extra["self_describing_kv_events"]:
        raise ValueError("D35 requires enabled, self-describing KV cache events")


def _state_agent(env):
    if raw := env.get("KVA_STATE_AGENT"):
        state = json.loads(raw)
        if (
            not isinstance(state, dict)
            or state.get("raw_advertise_host") != env["D35_HOST"]
        ):
            raise ValueError("The state agent must advertise this worker's host")
        owners = state.get("cache_owner_ids")
        if (
            not isinstance(owners, dict)
            or set(owners) != {"0"}
            or not isinstance(owners["0"], str)
            or not re.fullmatch(
                r"[0-9a-f]{32}:[0-9a-f]{32}/[0-9a-f]{16}/[0-9a-f]{32}", owners["0"]
            )
        ):
            raise ValueError("Expected one canonical DP0 state-agent owner")
        return state
    return None


def event_command(command, env):
    """Preserve a supplied publisher or use the measured study's ZMQ topics."""
    state = _state_agent(env)
    topic = None
    if state:
        owner = state["cache_owner_ids"]["0"]
        topic = hashlib.sha256(owner.encode()).hexdigest()[:16]
    command = list(command)
    args = [
        i
        for i, arg in enumerate(command)
        if arg.split("=")[0].replace("_", "-") == "--kv-events-config"
    ]
    if len(args) > 1:
        raise ValueError("multiple KV event configurations")
    if args:
        (i,) = args
        arg = command[i]
        config = json.loads(arg.split("=", 1)[1] if "=" in arg else command[i + 1])
    else:
        slot = int(env["D35_REPLICA"])
        if slot not in (0, 1):
            raise ValueError("D35_REPLICA must be 0 or 1")
        name = f"replica{slot}"
        config = dict(
            enable_kv_cache_events=True,
            publisher="zmq",
            endpoint=f"tcp://*:{29907 + slot}",
            topic=topic or f"kvcr-{name}",
        )
        command += ["--kv-events-config", json.dumps(config)]
    if not (
        config.get("publisher") == "zmq"
        and config.get("topic")
        and config.get("enable_kv_cache_events") is True
        and config.get("endpoint", "").startswith("tcp://")
    ):
        raise ValueError("D35 needs a named, enabled TCP ZMQ KV event publisher")
    if topic and config["topic"] != topic:
        raise ValueError("KV event topic differs from the DP0 state-agent owner")
    base = int(env.get("D35_PORT", "17771"))
    if int(config["endpoint"].rsplit(":", 1)[1]) in range(base, base + RANKS):
        raise ValueError("KV event publisher overlaps Guard control ports")
    return command, config


def endpoint(base, rank):
    """One Dynamo DP endpoint represents the base of a four-port worker."""
    parts = urlsplit(base)
    if parts.scheme != "tcp" or not parts.hostname or not parts.port:
        raise ValueError("expected tcp://IPv4:port")
    ip = IPv4Address(parts.hostname)
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local:
        raise ValueError("peer must advertise a routable IPv4 address")
    if base != f"tcp://{ip}:{parts.port}" or parts.port + RANKS - 1 > 65535:
        raise ValueError("invalid TP4 endpoint range")
    if type(rank) is not int or rank not in range(RANKS):
        raise ValueError("invalid TP rank")
    return f"tcp://{ip}:{parts.port + rank}"


def configure(config, env):
    role = env["D35_ROLE"]
    family, width, group = geometry(env)
    host, port = env["D35_HOST"], int(env.get("D35_PORT", "17771"))
    endpoint(f"tcp://{host}:{port}", 0)
    guard = deepcopy(config)
    extra = guard["kv_connector_extra_config"]
    if extra.get("direct_mla_single", False) is not _single(env):
        raise ValueError("Guard ownership differs from the launch configuration")
    if extra.get("direct_mla_owner", FIRST) != storage_layout(env):
        raise ValueError("Guard ownership differs from the storage digest")
    if not (
        extra["direct_rank_nics"]
        and extra["direct_skip_ready"]
        and not extra["cpu_bytes_to_use"]
        and not extra["opportunistic_query"]
    ):
        raise ValueError("expected zero-primary, proven direct rank-NIC settings")
    extra.update(
        control_advertise_host=host,
        d35_family=family,
        d35_group_id=group,
        router_hint_block_size=width,
        control_ports=list(range(port, port + RANKS)),
        blocks_per_chunk=1,
        self_describing_kv_events=True,
    )
    # The DirectGuardSpec reads control_ports above. Dynamo reads only this
    # DP-level discovery record. No TieringOffloadingSpec is instantiated.
    extra["secondary_tiers"] = [
        dict(
            type="kvcr",
            router_capabilities=["router_hint"],
            control_host=host,
            control_advertise_host=host,
            control_ports=[port],
        )
    ]
    # One physical owner per worker. Keep the service descriptor at DP
    # granularity even when four Guard rank endpoints serve the worker.
    state = _state_agent(env)
    projection = env.get("DIRECT_WORKER_EVENTS", "0")
    if projection not in ("0", "1"):
        raise ValueError("DIRECT_WORKER_EVENTS must be 0 or 1")
    if projection == "1":
        if state or group != 0 or width != 64 or not extra.get("guard_socket_path"):
            raise ValueError("Worker events require private TP4 Guard without an agent")
        extra["direct_worker_events"] = True
    if state:
        extra["dynamo_state_agent"] = state
        extra["secondary_tiers"][0]["kvcr_service_socket_path"] = extra[
            "guard_socket_path"
        ]
    if role != "agg":
        raise ValueError("Expected an aggregate replica")
    return guard


def rank_hint(hint, rank):
    """Address both metadata queries and later data loads to the same shard."""
    actions = hint["actions"]
    if len(actions) != 1 or actions[0]["action_type"] != "kv.fetch":
        raise ValueError("Direct peer port supports one kv.fetch action only")
    payload = actions[0]["payload"]
    if (
        "no_retain" in payload
        or payload.get("mode", "copy") != "copy"
        or set(payload) - {"mode", "source_control_endpoint", "block_hashes"}
    ):
        raise ValueError("unsupported kv.fetch payload")
    source = endpoint(payload["source_control_endpoint"], rank)
    return {
        **hint,
        "actions": [
            {**actions[0], "payload": {**payload, "source_control_endpoint": source}}
        ],
    }


def merge_single(merged, replies, order):
    """Reassemble striped query replies, retaining only the owner's remote proof.

    Each rank receives a disjoint subsequence. Idle ranks acknowledge a poll
    for IPC sequencing, but supply no votes or proofs for other ranks' keys.
    """
    if len(replies) != RANKS or any(rank not in range(RANKS) for rank in order):
        raise ValueError("Expected TP4 owner routing")
    for rank, reply in enumerate(replies):
        if len(reply.statuses) != order.count(rank):
            raise ValueError("Guard owner status count mismatch")
        if reply.observations and len(reply.observations) != len(reply.statuses):
            raise ValueError("proof count differs from owner status count")
    positions = [0] * RANKS
    for rank in order:
        reply = replies[rank]
        index = positions[rank]
        positions[rank] += 1
        status = reply.statuses[index]
        if tuple(status) not in _READY_STATUSES:
            raise ValueError("unexpected Guard owner READY status")
        proof = None
        if status[0] == "FETCHABLE":
            observed = reply.observations[index] if reply.observations else None
            if observed is None:
                status = ["MISS", None]  # Expired between query and observation.
            else:
                proof = {"remote": {str(rank): observed}}
        merged.statuses.append(status)
        merged.observations.append(proof)
    return merged


def merge(merged, replies):
    """Require every rank before proposing either a local or remote hit."""
    if len(replies) != RANKS:
        raise ValueError("incomplete TP4 quorum")
    observations = []
    for reply in replies:
        if reply.observations and len(reply.statuses) != len(reply.observations):
            raise ValueError("proof count differs from status count")
        observations.append(reply.observations or [None] * len(reply.statuses))
    for index, row in enumerate(zip(*(r.statuses for r in replies), strict=True)):
        pairs = set(map(tuple, row))
        if not pairs <= _READY_STATUSES:
            raise ValueError("unexpected Guard READY status")
        proof = None
        if ("MISS", None) in pairs:
            status = ["MISS", None]
        elif ("FETCHING", "REMOTE_G2") in pairs:
            status = ["FETCHING", "REMOTE_G2"]
        elif ("FETCHING", "LOCAL_G2") in pairs:
            status = ["FETCHING", "LOCAL_G2"]
        elif ("FETCHABLE", "REMOTE_G2") in pairs:
            # A rank with a local hit does not need remote authorization.
            # Some ranks can still have a cached observation for the same key.
            remote = {
                str(rank): observations[rank][index]
                for rank, pair in enumerate(row)
                if pair[1] == "REMOTE_G2"
            }
            if any(value is None for value in remote.values()):
                status = ["MISS", None]  # Expired between query and observation.
            else:
                status = ["FETCHABLE", "REMOTE_G2"]
                proof = {"remote": remote}
        else:
            status = ["HIT", "LOCAL_G2"]
        merged.statuses.append(status)
        merged.observations.append(proof)
    return merged


def deadline(check, state, proof, status, expires_at, current_keys):
    """Apply the original identity, epoch, clock and expiry checks per TP rank.

    The manager owns this state on one scheduler thread. All rank checks operate
    on the same request so a changed source can invalidate the whole TP result.
    """
    if not proof or not proof.get("remote") or state.hint_scope is None:
        return None
    scope = state.hint_scope
    base = scope.original["actions"][scope.action_index]["payload"][
        "source_control_endpoint"
    ]
    result = expires_at
    for rank_str, observation in proof["remote"].items():
        rank = int(rank_str)
        if observation["source_endpoint"] != endpoint(base, rank):
            raise ValueError("wrong rank's Guard supplied the READY observation")
        state.remote_identity, state.remote_observed_at = state.rank_identities.get(
            rank, (None, -1.0)
        )
        try:
            until = check(
                state,
                {**observation, "source_endpoint": base},
                status,
                expires_at,
                current_keys,
            )
            state.rank_identities[rank] = (
                state.remote_identity,
                state.remote_observed_at,
            )
        finally:
            state.remote_identity, state.remote_observed_at = None, -1.0
        if until is None:
            return None
        result = min(result, until)
    return result


# Both replicas must use the same immutable snapshot. Local paths may differ.
SNAPSHOTS = {
    "glm53": "6e389189d564d9d3e4ea7fa284fe91f136d8ae2a",
    "muse": "4239e4db19376904f2e82c167e78f70abb5455fe",
}


def fingerprint(terms):
    import hashlib

    return hashlib.sha256(
        json.dumps(terms, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _single(env):
    value = env.get("DIRECT_MLA_SINGLE", "0")
    if value not in ("0", "1"):
        raise ValueError("DIRECT_MLA_SINGLE must be 0 or 1")
    return value == "1"


def compatibility(command, env, *, pool_bytes=None):
    """Keep the legacy digest stable and isolate striped pools from replicated peers."""
    from pathlib import Path

    def arg(name, default=None):
        for i, item in enumerate(command):
            key, sep, value = item.partition("=")
            if key.replace("_", "-") == name:
                return value if sep else command[i + 1]
        return default

    family, width, group = geometry(env)
    model = Path(arg("--model", ""))
    if not model.is_absolute() or model.name != SNAPSHOTS[family]:
        raise ValueError(f"D35 expected --model to name the pinned {family} snapshot")
    if int(arg("--block-size", width)) != width:
        raise ValueError("D35 --block-size differs from router block size")
    storage = {}
    owner_layout = storage_layout(env)
    if _single(env):
        if type(pool_bytes) is not int or pool_bytes <= 0:
            raise ValueError("Expected the single-copy Guard pool size per rank")
        storage = dict(mla_owner=owner_layout, pool_bytes=pool_bytes)
    return fingerprint(
        dict(
            model=model.name,
            family=family,
            tp=RANKS,
            group=group,
            tokens=width,
            layout="BLHNC",
            vllm="0.35.0",
            kvcr="34c21b50c0378c316d11f7fc43c822791f76dea7",
            dtype=arg("--dtype", "auto"),
            kv_dtype=arg("--kv-cache-dtype", "auto"),
            attention=arg("--attention-backend", env.get("VLLM_ATTENTION_BACKEND")),
            attention_config=arg("--attention-config"),
            hash_algo=arg("--prefix-caching-hash-algo", "auto"),
            speculative=arg("--speculative-config"),
            **storage,
        )
    )


def label_regions(config, regions):
    """Match the ordered page geometry during READY probing and each transfer.

    KVCR's peer probe compares all pool labels and page lengths. The Guard
    compatibility digest on its own protects only local leases and recovery.
    """
    extra = getattr(config, "extra_config", {})
    if "d35_family" not in extra:
        return
    signature = fingerprint(
        dict(
            shared=extra["compatibility_digest"],
            dtype=config.model.dtype,
            layers=config.groups[0].layer_names,
            pages=[(r["size"], r["stride"]) for r in regions],
        )
    )
    for i, region in enumerate(regions):
        region["label"] = f"p{i}_{signature[:32]}"
