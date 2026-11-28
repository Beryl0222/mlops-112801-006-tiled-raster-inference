"""边缘推理分块算子包。

公开入口：
* Session / Delivery：分块推理会话与交付物；
* load_network / load_fixture_session：网络与资料装载；
* DenseReference：全图齐备时的不切块数学校验；
* RasterStore / build_load_store：小样与规则片网大幅影像；
* 状态常量 VALID / VOID / UNKNOWN 与因由常量 REASON_*。
"""

from .engine import Delivery, Session
from .field import Ledger, WorkspaceExceeded
from .geometry import (
    REASON_BUDGET,
    REASON_CONFLICT,
    REASON_STATS,
    REASON_TILE,
    Extent,
    Grid,
    UNKNOWN,
    VALID,
    VOID,
)
from .loader import load_fixture_session, load_pressure_session
from .network import Network, Node, apply_edit, load_network
from .raster import RasterStore, TileSpec, build_load_store, build_fixture_store
from .reference import DenseReference
from .stats import StatsSnapshot

__all__ = [
    "Session",
    "Delivery",
    "Ledger",
    "WorkspaceExceeded",
    "Network",
    "Node",
    "RasterStore",
    "TileSpec",
    "StatsSnapshot",
    "DenseReference",
    "Extent",
    "Grid",
    "VALID",
    "VOID",
    "UNKNOWN",
    "REASON_TILE",
    "REASON_CONFLICT",
    "REASON_STATS",
    "REASON_BUDGET",
    "load_network",
    "load_fixture_session",
    "load_pressure_session",
    "build_load_store",
    "build_fixture_store",
    "apply_edit",
]
