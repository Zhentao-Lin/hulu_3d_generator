# 葫芦 3D 模型生成器（PyQt5）

参数化葫芦旋转体网格、实时 3D 预览，支持导出 STL / OBJ（单位 mm）。

**接手请先读 [`HANDOFF.md`](HANDOFF.md)**（2026-11-27：几何现状、标定脚本、不要再踩的坑）。当前默认参数在 `assets/fitted_params.json`。

本仓库与 **CX_Product_Tutorials** 独立，仅包含此上位机项目。

## 环境

- Python 3.9+
- Windows / macOS / Linux

## 安装（推荐虚拟环境）

勿在 Anaconda **base** 里直接装依赖，容易与 Qt/NumPy 版本冲突。

**Windows：** 双击 `setup.bat`（创建 `.venv` 并安装 PyQt5、NumPy、Matplotlib）。

**命令行：**

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

Windows 可双击 `run.bat`（自动使用 `.venv` 中的 Python）。

默认在已安装 PyOpenGL 时使用 **OpenGL 高清预览**（与当前参数、线框、导出共用）。左侧可勾选切换 Matplotlib 备用预览。若需强制 Matplotlib：`set HULU_USE_OPENGL=0` 后运行。

## 操作

| 控件 | 说明 |
|------|------|
| 左侧面板 | 高度、上下肚半径、细腰、颈、网格分段 |
| OpenGL 预览 | 左键旋转、右键平移、滚轮缩放 |
| Matplotlib 预览 | 工具栏旋转/缩放（备用） |
| 导出 STL / OBJ | 切片或 CAD 导入 |

## 项目结构

```
main.py           # 主界面
gourd_geometry.py # 轮廓与网格
preview_mpl.py    # Matplotlib 预览
gl_widget.py      # OpenGL 预览（可选）
```