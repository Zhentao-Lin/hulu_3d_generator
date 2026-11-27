# 交接说明（2026-11-27）

给下一次会话 / 更强模型。用户：**Zhentao-Lin**。仓库：本地 `e:\GitHub\hulu_3d_generator`。

**用户明确要求：先停下自动优化，不要再盲改几何。** 明天用更强模型接着做。发图的含义见文末「怎么读用户发来的图」。

## 产品是什么

PyQt5 参数化葫芦生成器：左侧参数 → 轴对称旋转网格 → OpenGL（默认）或 Matplotlib 预览 → 导出 STL / OBJ（mm）。

启动：`setup.bat`（首次）然后 `run.bat`。必须用 `.venv`，不要用 Anaconda base（Qt 插件 / NumPy 会炸）。

## 用户要的形状

三件实体语义：

1. **下肚球**（椭球）
2. **上肚球**（椭球）
3. **颈台**（圆台，与上肚相接）

细腰由两肚相交自然形成，不要单独再捏一条「腰半径」参数。外观应对齐仓库里的实拍参考 `assets/reference_gourd.png`：下肚大、腰收、上肚较小且肩是圆的、颈细且从肩上自然长出。**不要**三截飞碟、碟状肩、腰上断层、颈和肩断开。

用户发图不是让你猜参数，而是：

- **软件预览截图**（带左侧数值）→ 对照当前轮廓，记 RMSE / 阶跃位置再改。
- **实拍葫芦** → 更新参考侧影，再跑标定。

## 当前几何（`gourd_geometry.py`）

- 半径函数 `radius_at_y`：下椭球、上椭球、颈圆台。
- **细腰过渡带**（约 `0.032 * height`）：腰以下用下肚半径，腰以上用 `min(下, 上)`，中间 smoothstep，避免硬 `min` 把下肚削成台阶。
- 下球已过北点且 `rl` 远小于 `ru` 时，改用上肚半径，避免半径弹回。
- 颈与肩在颈根前约 `0.065 * height` 内平滑接到颈半径。
- `clamp()` 会把颈根半径限制为不超过肩部半径，避免颈比肩还粗。
- `auto_sphere_layout=True` 时 `layout_sphere_centers()` 会**覆盖**用户填的球心。标定结果把该开关设成了 `false`，球心以 JSON 为准。
- 预设入口：`GourdParams.reference_photo_preset()` 和 UI 按钮「参考实拍葫芦（默认）」都读 `assets/fitted_params.json`（见 `reference_fit.fitted_photo_preset`）。

### 已保存的一版参数（`assets/fitted_params.json`）

高度 200 mm。下肚半径 80、球心 0.38。上肚半径 56.5、球心 0.60、纵向拉伸约 1.22。颈长 44、颈根约 8.6、顶口 4.5。`auto_sphere_layout: false`。

当时标定打印大约：侧影 RMSE **0.47**，归一化轮廓最大阶跃 **0.05**（约 5 mm）。**还没像参考图**：上肚偏大、肩偏方、和 tan 侧影重合一般。用户截图里的「三段飞碟」是更早一版（硬相交 + 上球在下肚中段把半径砍断，0.67h 附近约 30 mm 阶跃）。那一版不要再退回去。

## 标定闭环（已停，脚本留着）

| 文件 | 作用 |
|------|------|
| `optimize_gourd.py` | 对 `assets/reference_gourd.png` 网格搜索 + 局部搜索。分数 = RMSE + `0.22 *` 归一化阶跃。写出 JSON 和对照图。 |
| `assets/calibration_latest.png` | 参考侧影（填充）vs 模型半剖（线）。中文标签会缺字体，图本身可用。 |
| `calibrate.bat` | 用 `.venv` 跑上面的脚本。 |
| `reference_fit.py` | 从照片提侧影；UI「从图片拟合参数」仍走这里的 `fit_gourd_params`（搜索空间比 `optimize_gourd.py` 旧、更粗）。 |

网格大约 5×5×4×4×3×3，一次大约 1.5–2 分钟。不要把搜索空间再放大到上万次，上次有一次跑了 6 分钟还没打出日志，被中止。

参考侧影提取（`silhouette_profile`）较糙：按颜色分数阈值，边缘锯齿大。RMSE 0.47 里有一部分是分割噪声，不要只盯 RMSE 把上肚半径拧到失真。**以 3D 预览是否像葫芦为准**，对照图作辅助。

## 界面（`main.py`）

- ① 下肚半径 / 球心 ② 上肚半径 / 球心 ③ 颈根、顶口、颈长
- 「自动球心」复选框 = `auto_sphere_layout`。勾上会在 `clamp` 里改写球心并回写 spinbox。
- 细腰只读：`waist_metrics`，搜索高度约 0.36h–0.62h 的最小半径。
- 改总高度会按比例缩放 mm 尺寸（半径、颈长）。
- 预览：PyOpenGL 默认；可切 Matplotlib。Windows 下 `main.py` 开头 `_configure_pyqt_windows()` 指向 pip 的 Qt 插件，避免 Conda 的 `platforms` 插件。

## 已知坑（不要重复踩）

1. 全程 `min(下球, 上球)`：上球南极在下肚赤道附近把半径砍成飞碟肩 / 三段。
2. 腰以下强制只用下球、腰以上立刻 `min`：在腰高度半径阶跃（用户截图里中间一圈和上下断开）。
3. 球心自动布局把上球心推到 ~0.59、下球心 ~0.33，再叠加错误的相交，预览是三截。
4. 为了 RMSE 把颈根半径抬到几十毫米：颈比肩粗，后来 `clamp` 已限制，但搜索里不要再奖励「颈越粗越像侧影」。
5. NumPy 2 + 旧 matplotlib、Qt platform plugin：用 `.venv` + 当前 `requirements.txt`（PyQt5、numpy、matplotlib、PyOpenGL、Pillow）。

## 建议的下一步（明天）

1. `run.bat`，点「参考实拍葫芦（默认）」，看 OpenGL 是否已是连贯双肚 + 颈，而不是三截。
2. 打开 `assets/calibration_latest.png` 和 `assets/reference_gourd.png` 并排。差主要在：上肚偏肥、肩不够圆滑下收、颈偏细或衔接仍有一小段突变。
3. 若要继续拟合：先改 `silhouette_profile` 让目标曲线平滑，再跑 `optimize_gourd.py`；或直接在 `fitted_params.json` 里把 `upper_radius` 往 40–46、`upper_center` 略降，看预览。**先出一张新预览再改公式。**
4. UI「从图片拟合」与 `optimize_gourd.py` 两套搜索不要各改各的；以 `optimize_gourd.py` + JSON 为准，或让按钮调用同一套。

## 怎么读用户发来的图

用户原话：每次发图是给你总结经验、优化参数，不要盲跳。

1. 记下截图左侧全部数值（总高、两半径、两球心、自动球心是否勾选、颈三个数、实测细腰）。
2. 用这些数构造 `GourdParams`（球心以界面为准时设 `auto_sphere_layout=False`），对 `reference_gourd.png` 的侧影算 RMSE，并对 `radius_at_y` 密采样找最大 `|Δr|` 和所在高度比例。
3. 只改能解释该断点的那一处（相交、过渡带、颈融合、或 JSON 里一个旋钮）。
4. 再跑 `optimize_gourd.py` 或短脚本出 `calibration_latest.png`，用预览确认，再给用户看。

## 文件地图

```
main.py              UI
gourd_geometry.py    轮廓、网格、STL/OBJ、预设 JSON
gl_widget.py         OpenGL
preview_mpl.py       Matplotlib 备用
reference_fit.py     照片侧影 + 粗拟合
optimize_gourd.py    标定（已暂停使用，脚本保留）
assets/reference_gourd.png
assets/fitted_params.json
assets/calibration_latest.png
setup.bat / run.bat / calibrate.bat
```

本次会话在写出本文时**停止**继续改形状。
