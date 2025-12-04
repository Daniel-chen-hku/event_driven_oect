import matplotlib.pyplot as plt
import numpy as np
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
# 示例数据（替换为你的实际数据）
# 第一列数据（横轴数据）
x = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.60, 0.65 ,0.7, 0.75, 0.8 ,0.85, 0.9 , 0.95, 1.0])  # 这里是横轴数据
# 第二列数据（左纵轴数据）
y_left = np.array([99.19, 78.12, 65.62, 59.38, 56.25, 59.38, 53.12, 43.75, 56.25, 50.00, 50.00, 53.12, 50.00, 50.00, 53.12, 56.25, 53.12, 53.12, 56.25, 25])  # 左纵轴数据
  
# 右纵轴数据计算 (1 / x) * 33,566,848
y_right = (1 // x) * 33_566_848

# 创建图形和双Y轴
fig, ax1 = plt.subplots()

# 绘制左边纵坐标：第二列数据
ax1.set_xlabel('lif_threshold')  # 横坐标标签
ax1.set_ylabel('Accuracy(%)', color='red')  # 左纵坐标标签
ax1.plot(x, y_left, color='red', label='Accuracy(%)')  # 绘制红线
ax1.tick_params(axis='y', labelcolor='red')  # 左纵坐标刻度颜色

x_target = 0.99
y_target = y_left[np.where(x == x_target)][0]  # 获取 x=0.99 对应的左纵轴值
ax1.scatter(x_target, y_target, color='black', zorder=5, label='Accuracy = 59.38%')  # 用黑色标注点
ax1.text(x_target, y_target + 3, f'({x_target}, {y_target:.2f})', color='black', fontsize=10, ha='center')  # 标注文字

# 创建右边纵坐标：右纵轴数据
ax2 = ax1.twinx()  # 共享同一横坐标
ax2.set_ylabel('FLOPs', color='blue')  # 右纵坐标标签
ax2.plot(x, y_right, color='blue', label='FLOPs')  # 绘制蓝线
ax2.tick_params(axis='y', labelcolor='blue')  # 右纵坐标刻度颜色

# 添加图例和标题
fig.tight_layout()  # 自动调整布局
# plt.title('双纵轴数据绘图')  # 添加标题
plt.savefig('acc_FLOPs_lif_threshold.png')
plt.show()

