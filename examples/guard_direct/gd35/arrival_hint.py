# SPDX-License-Identifier: Apache-2.0
"""Limit speculative metadata to the exact fetch envelope of a live TP4 request."""

from .hint_scope import external_hash
from .query_ahead import admission_keys


def unresolved(manager, keys):
    """Skip work for recent local publications. Only demand may take a hit."""
    inv = manager._fast_local
    now = manager._clock()
    return tuple(
        key
        for key in keys
        if not (
            inv.active
            and key in manager._local_ready
            and manager._client.owners.get(key) == 15
            and now < inv.until.get(key, 0)
        )
    )


def advertised_keys(manager, state, ctx):
    """Require a one-to-one match of the router's short hashes to full keys."""
    if not state.ready_eligible or not manager._fast_local.active:
        return ()
    keys = admission_keys(manager, state, ctx)
    if not keys:
        return ()
    # admission_keys verified this generation's canonical offload positions.
    # On ambiguity, leave the ordinary demand walk and hint processing intact.
    parents = state.hint_scope.parents
    selected = {}
    for key in keys:
        if not isinstance(key, bytes) or len(key) <= 4 or key[-4:] != bytes(4):
            return ()
        digest = external_hash(key[:-4])
        if digest in parents:
            if digest in selected:
                return ()
            selected[digest] = key
    if selected.keys() != parents:
        return ()
    return unresolved(manager, selected.values())
