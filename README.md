# 遥感栅格算子交换

影像分块与检测网络交换以全局像素栅格作为坐标依据。

数据为合成记录，不依赖设备或在线服务。字段和单位见《交换约定》。
数据文件为 `fixtures/raster_model.json`。当前可运行的检查核对这些输入及 NumPy 环境。

使用 Python 3.11。在未预装依赖的机器上先运行 `python -m pip install -r requirements.txt`。
在项目根目录执行 `python -m unittest discover -s tests -v`。

## 分块算子执行能力（edge_infer 包）

`edge_infer/` 把导出的检测网络做成可被边缘推理进程重复调用的分块算子会话，
针对整幅栅格放不下中间层、瓦片陆续到达的场景：

- `loader.load_fixture_session` / `raster.build_load_store`：装载交换资料，
  或按规则片网生成大幅合成影像；小样按约定用 PCG64 + SeedSequence 逐格合成，
  大图走向量化确定性取数。
- `engine.Session.request(output, extent)`：只物化该输出窗口依赖的中间量，
  按工作区预算递归分块；两个不同窗口互不共享请求缓冲，不会为一个窗口物化整层。
- 状态三级 `VALID / VOID / UNKNOWN`：真实无数据(void)是确定信息，缺片与
  重叠冲突是未知；只有图像真实边缘允许网络填充，缺片不冒充填充。
- 卷积/池化/重采样/add/gate 的坐标全部基于全图原点、步幅相位与有效域推导；
  add 在装载时核对两支是否对准同一地面坐标，resample 用真实网格边界做边缘延展。
- `global_mean` 分块流式统计，只计有效格、重叠逻辑格只消费一次；
  gate 在统计未确定时整窗标记 `waiting_stats`，新瓦片改变统计后旧门控交付失效。
- `Delivery` 交付物带格点世界坐标、状态/因由网格、统计快照、栅格足迹、
  可继续使用的子窗口与工作区峰值；`Session.inspect` 提供不跑数值的轻量可交付性查询，
  `outputs_independent_of` / `can_continue` / `note_arrival` 支撑值班端调度。
- `reference.DenseReference` 是独立的不切块稠密实现，全图齐备时逐窗做
  1e-6 容差的数学校验，证明分块不引入接缝效应。

测试覆盖：几何公式、缺片/void/冲突语义、部分到达与门控版本、全图稠密参考一致性、
多通道与 dilation/stride、规则片网工作区硬上限、换分块方式与 alternate 合法网络。

