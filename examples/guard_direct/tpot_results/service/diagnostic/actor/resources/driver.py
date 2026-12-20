# SPDX-License-Identifier: Apache-2.0
"""Private startup observer appended to actor_split. Never clear context flags."""

import ctypes as _cp_ct
import hashlib as _cp_hash

_CP_STAGES = (
    "before",
    "before-client",
    "context",
    "client",
    "fanout",
    "readers",
    "after",
)
_CU_CTX_SYNC_MEMOPS = 0x80
_CU_POINTER_ATTRIBUTE_SYNC_MEMOPS = 6


class _ContextDriver:
    """Use only the already-current CUDA driver context. No runtime init or push."""

    def __init__(self):
        c = _cp_ct
        lib = c.CDLL("libcuda.so.1")
        self.lib = lib
        for name, args in [
            ("cuCtxGetCurrent", [c.POINTER(c.c_void_p)]),
            ("cuCtxGetDevice", [c.POINTER(c.c_int)]),
            ("cuCtxGetFlags", [c.POINTER(c.c_uint)]),
            ("cuCtxSetFlags", [c.c_uint]),
            ("cuPointerGetAttribute", [c.c_void_p, c.c_int, c.c_uint64]),
        ]:
            func = getattr(lib, name)
            func.argtypes = args
            func.restype = c.c_int

    def checked(self, name, value):
        result = getattr(self.lib, name)(value)
        if result:
            raise RuntimeError(f"{name} failed with CUresult={result}")

    def sample(self, kv):
        c = _cp_ct
        ctx, dev, flags = c.c_void_p(), c.c_int(-1), c.c_uint()
        self.checked("cuCtxGetCurrent", c.byref(ctx))
        assert ctx.value
        self.checked("cuCtxGetDevice", c.byref(dev))
        self.checked("cuCtxGetFlags", c.byref(flags))
        # Some VMM pointers do not support this optional per-allocation query.
        sync = c.c_uint()
        status = self.lib.cuPointerGetAttribute(
            c.byref(sync), _CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, kv
        )
        if status not in (0, 1, 801):  # success, invalid value, not supported
            raise RuntimeError(f"cuPointerGetAttribute failed with CUresult={status}")
        return {
            "device": dev.value,
            "identity": _cp_hash.sha256(f"{ctx.value}:{kv}".encode()).hexdigest(),
            "flags": flags.value,
            "attr_status": status,
            "kv_sync": None if status else sync.value,
        }

    def enable(self, old):
        assert not old & _CU_CTX_SYNC_MEMOPS
        self.checked("cuCtxSetFlags", old | _CU_CTX_SYNC_MEMOPS)
