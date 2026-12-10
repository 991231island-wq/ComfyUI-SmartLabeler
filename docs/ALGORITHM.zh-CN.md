# SmartLabeler2 算法说明

[English](ALGORITHM.md) · [项目首页](../README.zh-CN.md)

## 目标与几何表达

SmartLabeler2 从给定的彩色经纬线图估计产品可见面的坐标，建立网格坐标 `(u, v)` 到图像像素 `(x, y)` 的映射，再按所选映射采样标签。算法不负责从干净原图生成经纬线标注，不训练神经网络，也不恢复完整三维物体。

项目分为两层：`core/` 实现图像处理、几何与渲染；ComfyUI 接入层转换输入张量，管理缓存与交互场景，将几何对齐到干净原图，并提供两路图像输出。

## 处理阶段

1. **证据提取。** `extract.py` 分离两族颜色，估计主方向并扫描有颜色支撑的独立区间。精细观测保留输入来源和物理区间身份。
2. **身份归属。** 有序匹配与局部走势历史延续曲线身份；成熟轨迹和暂存片段承担不同角色。多路径粘连区间在独立证据出现前保留歧义，推算连接不升级为直接像素观测。
3. **曲线与参数图。** `surface.py` 估计整线走势及交点，建立沿线单调对应。曲线上物理位置与保存参数须对应同一批样点，顶点编号不能直接代替物理弧长。
4. **共享拟合。** `joint_spline.py` 拟合一个张量积 B 样条面，经线、纬线及其共享交点均从该面求值。边界准备可在求解前细化节点空间；续算将已编译约束及相容的安全状态传入下一批调用。现有几何保护包含 Jacobian 与采样格子方向检查。
5. **Dense 与检查。** `grid.py`、`mesh.py` 及流水线对曲面采样，保存 UV、格子身份，并执行已有对应、完整性、方向及重叠检查。几何检查通过或数值接受仍需人工看效果。
6. **标签映射与渲染。** `preview.py` 提供坐标映射、摆放及 RGBA 渲染。节点采用圆瓶绕边映射、视觉绕边摆放和实际网格底边策略；标签层与 RGB 合成图来自同一次渲染。

以上描述当前 surface 路由的概念阶段。源码中保留了辅助与试验分支，不能据此认为节点启用了所有历史试验。

## 共享曲面的含义

曲面用张量积样条表示，概念式为：

```text
F(u, v) = Σ_i Σ_j C[i,j] B_i(u) B_j(v)
```

`C[i,j]` 是二维像素控制点，`B` 是样条基函数。点位项衡量曲面与目标观测的加权差异；所选平顺项、边界及证据条件共同决定拟合结果。实际权重和约束以选定代码路径为准，这个公式不另行规定优化参数。

UV 表示参数图中的位置，不是像素值，也不会自动等于实测毫米。共享拟合让两族曲线使用同一个几何模型；输入证据不理想时，仍可能产生不符合预期的局部走势。

## 节点当前启用的配置

以 `runtime.GEOMETRY_CONFIG` 为准：

| 设置 | 当前值 |
| --- | --- |
| 路由／曲面表达 | `surface` / `joint-spline-v2` |
| 共享曲面修订 | `coherent-surface-v2` |
| 整线走势／角点交接标识 | `whole-line-trend-v6` / `corner-aware-handoff-v1` |
| 近线归属 | `near-line-association-v4` |
| 冷启动边界准备 | `cold-start-v1` |
| 求解续算 | `active-set-resume-v1` |
| 标签映射／摆放 | `circumferential-grid-v1` / `visual-wrap` |
| 底边可见性 | `mesh-boundary-v1` |

几何缓存身份绑定解码后的经纬图像素、算法配置和源码指纹。更换标签、位置或原图分辨率时，匹配的几何可重复使用。第四步准备及求解共享现有 180 秒、最多八次调用预算；缓存命中与冷启动成功分别记录。

## 直接用 Python 建网

开发者可在仓库根目录、已安装 `requirements.txt` 的环境中直接导入 `core`，无需经过节点适配层：

```python
from core.pipeline import run_pipeline

summary = run_pipeline(
    image_path="grid.png",
    label_path="label.png",
    out_dir="output/geometry",
    algorithm_route="surface",
    geometry_mode="joint-spline-v2",
    experimental_revision="coherent-surface-v2",
    association_revision="near-line-association-v4",
    mapping_mode="circumferential-grid-v1",
    placement_mode="visual-wrap",
    build_only=True,
    allow_review_candidate_for_output=True,
)
print(summary.get("status"))
```

此示例只生成几何。`label_path` 是函数签名中的必填参数，`build_only` 的 surface 路径跳过标签渲染。使用产物前须检查返回状态及诊断；成功时输出目录包含 `dense_surface.npz` 及流水线记录。这是开发者 API 示例，未另行打包成独立命令行程序或第二套图形软件。

需要干净原图合成及交互摆放时，使用 ComfyUI 工作流，其中已接好图像对齐和一致的 RGB／RGBA 输出。底层渲染函数位于 `core/preview.py`。

## 不同尺寸输入如何对应

经纬图为 `Wg × Hg`，原图为 `Wo × Ho`，`alignment.py` 使用：

```text
s  = Ho / Hg
dx = (Wo - s * Wg) / 2
x' = s * x + dx
y' = s * y
```

建网保持经纬图原分辨率，场景再变换到原图；源 Dense 缓存仍保留经纬图坐标。正比例等比缩放不改变参数身份。这种对齐不能修复不同裁剪、瓶身偏移或轮廓变化，最终按原图画布裁切渲染。

## 输出与验收

节点输出原图尺寸的 RGB 合成图和 RGBA 标签层。同一次渲染处理透明度、抗锯齿、绕边可见性及现有 0.92 标签透明度；透明层叠回其原图无需再次移动。

输入对应、几何安全、数值收敛和最终外观是不同的检查。鼓包、局部波浪及观测歧义仍可能存在，详见[验证与已知限制](VALIDATION.md)。指定图片的历史成功不能替代对新输入或新版 ComfyUI 的验证。
