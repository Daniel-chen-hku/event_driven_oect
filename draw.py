import matplotlib.pyplot as plt
import numpy as np
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
# 数据准备
frames = np.arange(0, 101)  # 帧数从0到100
accuracy = np.ones_like(frames) * 100  
accuracy[:3] = [0, 25, 76.5]
flops = frames * 33_566_848  # FLOPs = 帧数 * 33,566,848

# 创建图形和双Y轴
fig, ax1 = plt.subplots()

# 绘制左边纵坐标：正确率
ax1.set_xlabel('frame_number')  # 横坐标标签
ax1.set_ylabel('Accuracy(%)', color='red')  # 左纵坐标标签
ax1.plot(frames, accuracy, color='red', label='Accuracy')  # 绘制红线
ax1.tick_params(axis='y', labelcolor='red')  # 左纵坐标刻度颜色
ax1.set_ylim(0, 105)

# 在正确率等于100时标注点 (frame_number=4)
frame_number = 4
ax1.scatter(frame_number, accuracy[frame_number], color='black', label='Accuracy = 100 ')
ax1.text(frame_number, accuracy[frame_number] - 10, f'frame_number={frame_number}', 
         color='black', fontsize=10, ha='center')

# 创建右边纵坐标：FLOPs
ax2 = ax1.twinx()  # 共享同一横坐标
ax2.set_ylabel('FLOPs', color='blue')  # 右纵坐标标签
ax2.plot(frames, flops, color='blue', label='FLOPs')  # 绘制蓝线
ax2.plot(frames, flops, color='blue', label='FLOPs')
ax2.plot(frames, flops, color='blue', label='FLOPs')
ax2.tick_params(axis='y', labelcolor='blue')  # 右纵坐标刻度颜色

# 添加图例
fig.tight_layout()  # 自动调整布局
# plt.title('帧数、正确率与FLOPs关系图')  # 添加标题
plt.savefig('acc_FLOPs_framenumber.png')
plt.show()