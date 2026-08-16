"""Hard storage limits for streaming historical backfills.

The guard uses filesystem accounting rather than recursively walking the data
tree. That makes the check cheap enough to perform before every transient
download, including one check per satellite granule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path


DECIMAL_GB = 1_000_000_000


class StorageLimitError(RuntimeError):
    """Raised before a download would cross a configured storage limit."""


@dataclass(frozen=True, slots=True)
class StorageSnapshot:
    total_bytes: int
    used_bytes: int
    free_bytes: int
    configured_limit_bytes: int
    effective_limit_bytes: int
    reserve_bytes: int
    allowed_growth_bytes: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StorageBudget:
    """Enforce both an absolute usage cap and a minimum free-space reserve."""

    root: Path
    max_storage_gb: float = 900.0
    reserve_free_gb: float = 50.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        if self.max_storage_gb <= 0:
            raise ValueError("max_storage_gb must be positive")
        if self.reserve_free_gb < 0:
            raise ValueError("reserve_free_gb cannot be negative")

    @property
    def configured_limit_bytes(self) -> int:
        return int(self.max_storage_gb * DECIMAL_GB)

    @property
    def reserve_bytes(self) -> int:
        return int(self.reserve_free_gb * DECIMAL_GB)

    def snapshot(self) -> StorageSnapshot:
        self.root.mkdir(parents=True, exist_ok=True)
        stats = os.statvfs(self.root)
        total = int(stats.f_frsize * stats.f_blocks)
        free = int(stats.f_frsize * stats.f_bavail)
        used = int(stats.f_frsize * (stats.f_blocks - stats.f_bfree))
        effective = min(total, self.configured_limit_bytes)
        allowed_by_cap = max(0, effective - used)
        allowed_by_reserve = max(0, free - self.reserve_bytes)
        return StorageSnapshot(
            total_bytes=total,
            used_bytes=used,
            free_bytes=free,
            configured_limit_bytes=self.configured_limit_bytes,
            effective_limit_bytes=effective,
            reserve_bytes=self.reserve_bytes,
            allowed_growth_bytes=min(allowed_by_cap, allowed_by_reserve),
        )

    def require(
        self, transient_bytes: int, stage: str, *, overhead_fraction: float = 0.10,
    ) -> StorageSnapshot:
        """Fail before allocating transient bytes plus safety overhead."""

        if transient_bytes < 0:
            raise ValueError("transient_bytes cannot be negative")
        if overhead_fraction < 0:
            raise ValueError("overhead_fraction cannot be negative")
        required = int(transient_bytes * (1.0 + overhead_fraction))
        snapshot = self.snapshot()
        if required > snapshot.allowed_growth_bytes:
            raise StorageLimitError(
                f"{stage} needs about {required / DECIMAL_GB:.2f} GB, but only "
                f"{snapshot.allowed_growth_bytes / DECIMAL_GB:.2f} GB may be added "
                f"under the {self.max_storage_gb:g} GB cap and "
                f"{self.reserve_free_gb:g} GB reserve"
            )
        return snapshot


__all__ = ["DECIMAL_GB", "StorageBudget", "StorageLimitError", "StorageSnapshot"]
