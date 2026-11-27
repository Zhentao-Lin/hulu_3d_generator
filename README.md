# 葫芦 3D 模型生成器（PyQt5）

可调参数的葫芦（旋转体）网格生成与小窗 OpenGL 预览，支持导出 STL / OBJ。

## 安装

```bash
cd hulu_3d_generator
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

或在 Windows 下双击同目录的 `run.bat`（若已创建）。

## 操作

| 控件 | 说明 |
|------|------|
| 左侧面板 | 高度、上下肚半径、细腰、颈、网格分段 |
| 鼠标左键拖动 | 旋转模型 |
| 鼠标右键拖动 | 平移 |
| 滚轮 | 缩放 |
| 导出 STL / OBJ | 用于 3D 打印或 CAD 导入 |

单位默认为毫米（mm），与常见 3D 打印切片软件一致。