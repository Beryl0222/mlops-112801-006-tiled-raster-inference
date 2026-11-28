"""影像格网与分片存储。

职责：
* 持有全图 Grid 与分块清单（extent、seed、void 格）；
* 按到达批次暴露当前可用瓦片，区分"真实无数据(void)"与"缺片(未知)"；
* 同一逻辑格被多片覆盖时只消费一次，内容或有效性冲突 -> 该格未知；
* 按交换约定用 PCG64 + SeedSequence(seed, 全图行, 全图列, 通道) 合成小样值；
* 规则片网的大幅 load 影像走向量化确定性生成，避免逐格起 RNG。

存储本身不计入工作区（输入文件不计预算）；只有通过 read_block / load_tile
经 Ledger 分配的活跃缓冲才入账。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import Ledger, Field
from .geometry import Extent, Grid, UNKNOWN, VALID, VOID

_MASK64 = (1 << 64) - 1


def fixture_cell_value(seed: int, row: int, col: int, channel: int) -> float:
    """交换约定规定的小样合成：PCG64，SeedSequence(seed, 全图行, 全图列, 通道)。

    随机整数范围 -100 到 100（含端点）再除以 32。
    """
    seq = np.random.SeedSequence([int(seed), int(row), int(col), int(channel)])
    rng = np.random.default_rng(seq)
    return int(rng.integers(-100, 100, endpoint=True)) / 32.0


def _splitmix64(values: np.ndarray) -> np.ndarray:
    """向量化 64 位混合哈希，供大幅规则片网逐格确定性取数。"""
    x = (values + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(_MASK64)
    z = x
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(_MASK64)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(_MASK64)
    return z ^ (z >> np.uint64(31))


def load_grid_values(seed: int, extent: Extent, channels: int) -> np.ndarray:
    """规则片网上的向量化合成，值域与小样一致（整数 -100..100 再 /32）。"""
    h, w = extent.shape
    rows = np.arange(extent.r0, extent.r1, dtype=np.uint64)[:, None]
    cols = np.arange(extent.c0, extent.c1, dtype=np.uint64)[None, :]
    base = (
        np.uint64(seed) * np.uint64(1_000_003)
        + rows * np.uint64(1_000_007)
        + cols * np.uint64(37)
    )
    out = np.empty((h, w, channels), dtype=np.float32)
    for ch in range(channels):
        words = _splitmix64(base + np.uint64(ch * 7919 + 17))
        ints = (words % np.uint64(201)).astype(np.int64) - 100
        out[:, :, ch] = (ints / 32.0).astype(np.float32)
    return out


@dataclass
class TileSpec:
    name: str
    extent: Extent
    seed: int
    voids: frozenset[tuple[int, int]]
    # 测试可直接注入显式数组，缺省 None 时按 seed 合成。
    explicit: np.ndarray | None = None


class RasterStore:
    """全图格网 + 分块清单 + 到达状态。"""

    def __init__(self, grid: Grid, tiles: dict[str, TileSpec],
                 arrivals: list[list[str]] | None = None,
                 vectorized: bool = False):
        self.grid = grid
        self._tiles = dict(tiles)
        for name, tile in self._tiles.items():
            if not grid.extent.contains(tile.extent):
                raise ValueError(f"瓦片 {name} 越出全图格网")
            for r, c in tile.voids:
                if not tile.extent.contains_cell(r, c):
                    raise ValueError(f"瓦片 {name} 的 void 格 ({r},{c}) 不在片内")
        self._arrived: set[str] = set()
        self._arrival_plan = [list(g) for g in (arrivals or [])]
        self._generation = 0
        self._vectorized = vectorized
        # 小格网直接缓存全图状态；大规则片网按需判定，不物化全图数组。
        self._small = grid.shape[0] * grid.shape[1] <= 4096
        self._status_cache: np.ndarray | None = None
        if self._small:
            self._status_cache = np.full(grid.shape, UNKNOWN, dtype=np.uint8)

    # ---- 到达管理 -------------------------------------------------------
    @property
    def generation(self) -> int:
        return self._generation

    def arrive(self, *names: str) -> None:
        for name in names:
            if name not in self._tiles:
                raise KeyError(f"未知瓦片 {name}")
            if name not in self._arrived:
                self._arrived.add(name)
                self._generation += 1
        if self._status_cache is not None:
            self._rebuild_status()

    def arrive_group(self, group_index: int) -> None:
        self.arrive(*self._arrival_plan[group_index])

    def arrive_all(self) -> None:
        self.arrive(*self._tiles.keys())

    def reset_arrivals(self) -> None:
        self._arrived.clear()
        self._generation = 0
        if self._status_cache is not None:
            self._status_cache.fill(UNKNOWN)

    def arrived_tiles(self) -> set[str]:
        return set(self._arrived)

    def pending_tiles(self) -> list[str]:
        return [n for n in self._tiles if n not in self._arrived]

    def tiles_touching(self, extent: Extent) -> list[str]:
        return [
            n for n, t in self._tiles.items()
            if not t.extent.intersect(extent).is_empty()
        ]

    def pending_tiles_touching(self, extent: Extent) -> list[str]:
        return [
            n for n, t in self._tiles.items()
            if n not in self._arrived
            and not t.extent.intersect(extent).is_empty()
        ]

    # ---- 格点状态 -------------------------------------------------------
    def _covering(self, r: int, c: int) -> list[TileSpec]:
        return [
            t for t in self._tiles.values()
            if t.name in self._arrived and t.extent.contains_cell(r, c)
        ]

    def cell_status(self, r: int, c: int) -> int:
        if self._status_cache is not None:
            return int(self._status_cache[r, c])
        covering = self._covering(r, c)
        if not covering:
            return UNKNOWN
        return self._consensus(covering, r, c)

    def cell_reason(self, r: int, c: int) -> str | None:
        """未知格的细分因由。"""
        if self.cell_status(r, c) != UNKNOWN:
            return None
        covering = self._covering(r, c)
        if not covering:
            return "waiting_tile"
        return "conflict"

    def _consensus(self, covering: list[TileSpec], r: int, c: int) -> int:
        first = covering[0]
        is_void = (r, c) in first.voids
        for tile in covering[1:]:
            if ((r, c) in tile.voids) != is_void:
                return UNKNOWN  # 有效性冲突
            if tile.seed != first.seed or tile.explicit is not None:
                if self._tile_value(tile, r, c) != self._tile_value(first, r, c):
                    return UNKNOWN
        return VOID if is_void else VALID

    def _tile_value(self, tile: TileSpec, r: int, c: int) -> float:
        if tile.explicit is not None:
            lr = r - tile.extent.r0
            lc = c - tile.extent.c0
            return float(tile.explicit[lr, lc, 0])
        return fixture_cell_value(tile.seed, r, c, 0)

    def _rebuild_status(self) -> None:
        status = self._status_cache
        assert status is not None
        status.fill(UNKNOWN)
        for r in range(self.grid.shape[0]):
            for c in range(self.grid.shape[1]):
                covering = self._covering(r, c)
                if covering:
                    status[r, c] = self._consensus(covering, r, c)

    # ---- 数据读取（经 Ledger 入账）--------------------------------------
    def read_block(self, extent: Extent, ledger: Ledger) -> Field:
        """读取全图任意窗口；缺片格为 UNKNOWN，void 格为 VOID。"""
        extent = self.grid.extent.intersect(extent)
        if extent.is_empty():
            raise ValueError("读取窗口与全图格网不相交")
        field = ledger.alloc_field(
            extent, self.grid.channels, self.grid.origin, self.grid.resolution,
            full_shape=self.grid.shape,
        )
        self._fill(field, extent, ledger)
        return field

    def _fill(self, field: Field, extent: Extent, ledger: Ledger) -> None:
        if self._vectorized:
            self._fill_vectorized(field, extent)
            return
        # 小样：逐格按约定合成。
        for r in range(extent.r0, extent.r1):
            for c in range(extent.c0, extent.c1):
                lr, lc = r - extent.r0, c - extent.c0
                status = self.cell_status(r, c)
                field.status[lr, lc] = status
                if status == UNKNOWN:
                    continue
                for ch in range(self.grid.channels):
                    tile = self._covering(r, c)[0]
                    if (r, c) in tile.voids:
                        continue
                    if tile.explicit is not None:
                        field.data[lr, lc, ch] = tile.explicit[
                            r - tile.extent.r0, c - tile.extent.c0, ch
                        ]
                    else:
                        field.data[lr, lc, ch] = fixture_cell_value(
                            tile.seed, r, c, ch
                        )

    def _fill_vectorized(self, field: Field, extent: Extent) -> None:
        # 规则片网、片间不重叠：逐片填充相交区域。
        field.status.fill(UNKNOWN)
        for name, tile in self._tiles.items():
            if name not in self._arrived:
                continue
            overlap = tile.extent.intersect(extent)
            if overlap.is_empty():
                continue
            values = (
                tile.explicit
                if tile.explicit is not None
                else load_grid_values(tile.seed, tile.extent, self.grid.channels)
            )
            for r in range(overlap.r0, overlap.r1):
                for c in range(overlap.c0, overlap.c1):
                    lr = r - extent.r0
                    lc = c - extent.c0
                    if (r, c) in tile.voids:
                        field.status[lr, lc] = VOID
                        continue
                    field.status[lr, lc] = VALID
                    field.data[lr, lc, :] = values[
                        r - tile.extent.r0, c - tile.extent.c0, :
                    ]

    # ---- 全图覆盖信息 ---------------------------------------------------
    def all_cells_known(self) -> bool:
        """全图是否不存在未知格（缺片或冲突）。"""
        if self._status_cache is not None:
            return bool(np.all(self._status_cache != UNKNOWN))
        for r in range(self.grid.shape[0]):
            for c in range(self.grid.shape[1]):
                if self.cell_status(r, c) == UNKNOWN:
                    return False
        return True

    def unknown_reason_summary(self) -> dict[str, int]:
        reasons: dict[str, int] = {}
        if self._status_cache is not None:
            mask = self._status_cache == UNKNOWN
            for r, c in zip(*np.where(mask)):
                reason = self.cell_reason(int(r), int(c))
                reasons[reason] = reasons.get(reason, 0) + 1
            return reasons
        for r in range(self.grid.shape[0]):
            for c in range(self.grid.shape[1]):
                reason = self.cell_reason(r, c)
                if reason is not None:
                    reasons[reason] = reasons.get(reason, 0) + 1
        return reasons


def build_fixture_store(spec: dict) -> RasterStore:
    """从交换资料（raster_model.json 风格）构建小样存储。"""
    g = spec["grid"]
    grid = Grid(
        shape=(int(g["shape"][0]), int(g["shape"][1])),
        channels=int(g["channels"]),
        origin=(float(g["origin"][0]), float(g["origin"][1])),
        resolution=(float(g["resolution"][0]), float(g["resolution"][1])),
    )
    tiles: dict[str, TileSpec] = {}
    for name, tspec in spec["tiles"].items():
        tiles[name] = TileSpec(
            name=name,
            extent=Extent.of(tspec["extent"]),
            seed=int(tspec["seed"]),
            voids=frozenset((int(r), int(c)) for r, c in tspec.get("void", [])),
        )
    return RasterStore(grid, tiles, spec.get("arrivals"), vectorized=False)


def build_load_store(shape: tuple[int, int], tile: tuple[int, int],
                     channels: int, seed: int,
                     origin: tuple[float, float] = (0.0, 0.0),
                     resolution: tuple[float, float] = (1.0, 1.0),
                     arrivals: list[list[str]] | None = None,
                     voids: dict[str, list[tuple[int, int]]] | None = None
                     ) -> tuple[RasterStore, dict]:
    """按规则片网构建大幅合成影像存储，返回 (store, load_spec)。"""
    th, tw = tile
    h, w = shape
    grid = Grid(shape=shape, channels=channels, origin=origin, resolution=resolution)
    tiles: dict[str, TileSpec] = {}
    plan: list[list[str]] = []
    voids = voids or {}
    index = 0
    for r0 in range(0, h, th):
        group: list[str] = []
        for c0 in range(0, w, tw):
            name = f"t{index:04d}"
            extent = Extent(r0, min(r0 + th, h), c0, min(c0 + tw, w))
            tiles[name] = TileSpec(
                name=name,
                extent=extent,
                seed=seed,
                voids=frozenset(voids.get(name, ())),
            )
            group.append(name)
            index += 1
        plan.append(group)
    if arrivals is None:
        arrivals = plan
    spec = {
        "shape": list(shape),
        "tile": list(tile),
        "channels": channels,
        "origin": list(origin),
        "resolution": list(resolution),
    }
    return RasterStore(grid, tiles, arrivals, vectorized=True), spec
