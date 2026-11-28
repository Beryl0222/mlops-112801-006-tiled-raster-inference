"""从交换资料构建可调用会话的装载入口。"""

from .engine import Session
from .network import Network, apply_edit, load_network
from .raster import RasterStore, build_fixture_store, build_load_store


def load_fixture_session(spec: dict,
                         workspace_bytes: int | None = None,
                         alternate: bool = False) -> tuple[Session, RasterStore,
                                                           Network]:
    """装载小样资料；alternate=True 时套用 alternate.edit 的合法网络变体。"""
    net_spec = spec
    if alternate and "alternate" in spec:
        net_spec = apply_edit(spec, spec["alternate"]["edit"])
    store = build_fixture_store(spec)
    network = load_network(net_spec, store.grid)
    budget = workspace_bytes
    if budget is None and "load" in spec:
        budget = int(spec["load"]["workspace_bytes"])
    session = Session(network, store, budget)
    return session, store, network


def load_pressure_session(spec: dict, seed: int = 545):
    """按 load 段构建规则片网的大幅合成影像会话。

    网络需要另行提供一份与 load.channels 兼容的合法网络描述。
    """
    load = spec["load"]
    store, load_spec = build_load_store(
        shape=(int(load["shape"][0]), int(load["shape"][1])),
        tile=(int(load["tile"][0]), int(load["tile"][1])),
        channels=int(load["channels"]),
        seed=seed,
    )
    return store, load_spec, int(load["workspace_bytes"])
