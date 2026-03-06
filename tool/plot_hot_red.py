import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ===== 1. 数据示例：用你那 4×4 表 =====
data = np.array([
    [29.22,    20.75,    26.22,    23.81],
    [30.72,    19.25,    26.89,    23.13],
    [30.40,    20.00,    26.78,    22.82],
    [32.47,    18.25,    26.17,    23.11],

])
df = pd.DataFrame(
    data,
    index=["4", "3", "2", "1"],     # 行标签随你改
    columns=["T1ce", "T1n", "T2f", "T2w"]
)


colors = [
    "#ffffff",  # 10 左右：很浅的肉粉，不是纯白
    "#FF6969",  # 偏低值
    "#F00000",  # 中间值
    "#480000"   # 55：深红棕
]
cmap_soft_red = LinearSegmentedColormap.from_list("soft_red", colors)

# ===== 3. 画热力图：10~55 范围 =====
plt.figure(figsize=(4, 3), dpi=150)
ax = sns.heatmap(
    df,
    cmap=cmap_soft_red,
    vmin=10, vmax=55,          # 颜色条锁定在 10~55
    annot=True, fmt=".2f",
    annot_kws={"color": "black"},   # 数字黑色
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label": "Value",
        "ticks": [0, 10, 20, 30, 40, 50]   # ColorBar 刻度
    }
)

# ===== 4. 坐标轴 & ColorBar 字体全黑 =====
ax.set_xlabel("Modality", color="black")
ax.set_ylabel("Experiment", color="black")
ax.set_title("Heatmap (10–55, red palette)", pad=10, color="black")
ax.tick_params(axis='x', colors='black')
ax.tick_params(axis='y', colors='black')

cbar = ax.collections[0].colorbar
cbar.ax.yaxis.set_tick_params(color='black')
plt.setp(cbar.ax.get_yticklabels(), color='black')
cbar.ax.set_label("Value")

plt.tight_layout()
plt.show()