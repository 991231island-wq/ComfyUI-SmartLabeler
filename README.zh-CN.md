# ComfyUI SmartLabeler 交互贴标

[English](README.md) · **0.1.0 实验测试版**

输入干净产品原图、对应的青色经线／品红纬线图和标签，在 ComfyUI 节点内拖动、缩放标签，确认后输出完整贴标图及同尺寸透明标签层。

## 功能

- `SmartLabelerApply` 单节点内嵌预览，拖动标签移动，在标签内容区域滚轮缩放，标签外滚轮操作 ComfyUI 画布。
- 仅显示水平位置、垂直位置、标签尺寸三个控件。操作先更新草稿，点击“确认并更新输出”后更新下游结果。
- 中文、英文随 ComfyUI 语言设置切换。
- 在经纬图原分辨率下建网，按原图高度等比映射并水平居中。高分辨率原图不触发高分辨率重新拟合。
- 输出 RGB 合成图和同尺寸 RGBA 透明标签层，可分别连接保存图像节点。

## 已验证环境

Windows x64、Python 3.12、ComfyUI v0.42.0（提交 `355cd6b14c92c19ac3188fe528e47a3f21ef5178`）、前端 1.55.18。其他平台和版本尚未验证。本版本供实验测试，不保证所有经纬图均可成功建网。

## 安装

在 ComfyUI 的 `custom_nodes` 目录运行：

```sh
git clone https://github.com/991231island-wq/ComfyUI-SmartLabeler.git comfyui_smartlabeler
```

使用**实际运行 ComfyUI 的 Python**安装依赖：

```sh
<ComfyUI-Python> -m pip install -r custom_nodes/comfyui_smartlabeler/requirements.txt
```

Windows 便携版可从便携版根目录运行：

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\comfyui_smartlabeler\requirements.txt
```

也可下载 ZIP，解压后将节点文件夹改名为 `comfyui_smartlabeler` 并放入 `custom_nodes`。该文件夹内应直接包含 `__init__.py`、`node.py`、`core`、`web`，避免多套一层目录。重启 ComfyUI、刷新浏览器。不要与旧版节点重复安装。

## 输入与操作

打开 [examples/workflow.json](examples/workflow.json)，在三个加载图像节点中选择自己的原图、经纬图和标签。

| 输入 | 内容 |
| --- | --- |
| `original_image` | 干净产品原图 |
| `grid_image` | 对应的青色经线与品红纬线图 |
| `label_image` | 平面标签，支持 RGB 及透明 PNG |
| `label_mask`（可选） | 透明标签连接加载图像的 MASK，按 alpha = 1 − mask 使用 |

示例是连接模板，`original.png`、`grid.png`、`label.png` 都是待替换文件名。公开包不分发用户上传图片或训练集素材，运行前须选好三张图片。

本节点不生成经纬线标注。原图和经纬图须对应同一产品及兼容构图。等高居中不会判断瓶型是否相同、自动配准，或恢复生成步骤造成的裁剪；尺寸相同也不证明构图一致。

首次运行建网并加载场景。拖动、滚轮和滑块只改变草稿；“取消”恢复最后确认的状态，“重置”恢复默认位置和尺寸。确认后更新两路输出。更换标签和位置调整复用匹配的几何缓存，草稿操作不触发拟合。

滚轮缩小下限为 0.40，尺寸滑块仍为 0.1～1.5。旧工作流的内部 `margin` 参数保留；新节点默认零内缩，界面只显示三个控件。

## 两路输出

| 索引 | 内部名称 | 内容 |
| --- | --- | --- |
| 0 | `image` | RGB 完整贴标图，尺寸与原图一致 |
| 1 | `label_layer` | 已变形标签的 RGBA 透明层，画布尺寸和位置与原图一致 |

透明层包含现有 0.92 标签透明度及可见区域裁切，直接叠回同一原图即可对齐，无需缩放。节点只显示一张交互预览；下游保存图像节点各自显示结果。

## 算法与限制

`core/` 是算法核心；节点、运行入口、等高对齐、服务接口和前端负责 ComfyUI 接入，无需额外算法服务或模型下载。

当前修订包含 `near-line-association-v4`、`cold-start-v1`、`active-set-resume-v1`、`height-center-v1`。详见[验证记录与已知限制](docs/VALIDATION.md)。

首次建网可能较慢，第四步准备与求解共享现有 180 秒、最多八次调用预算。命中缓存可避免重新拟合，高分辨率渲染和保存仍会增加耗时与内存。目前仅支持单张图片。

## 故障与卸载

失败会报告实际阶段，不会替换成其他图片的网格。重启服务后若场景失效，重新执行工作流以建立场景；前端显示旧版时刷新浏览器。

卸载仅移除 `custom_nodes/comfyui_smartlabeler`。公共依赖、工作流、输入和输出均保留。缓存位于 ComfyUI 配置的临时目录，或配置的 `SMARTLABELER_CACHE_DIR`。

## 权利与依赖

本次源码公开尚未选定项目开源许可证，此处不另行授予复用许可。第三方依赖各自遵守原许可证，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
