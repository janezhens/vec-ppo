# -*- coding: UTF-8 -*-
# ---路西法和酱酱君---

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import rcParams
rcParams['font.family'] = 'SimHei'
# plt.rcParams['figure.figsize'] = (8.0, 4.0) # 设置figure_size尺寸
plt.rcParams['image.interpolation'] = 'nearest' # 设置 interpolation style
plt.rcParams['image.cmap'] = 'gray' # 设置颜色 style

plt.rcParams['savefig.dpi'] = 300 # 图片像素
plt.rcParams['figure.dpi'] = 300 # 分辨率

"""--------------------------------------------各算法收敛情况--------------------------------------------"""
color_sequence = ['black', 'black', 'black']
data1_names = ["OUR-PPO", "PPO-V1", "PPO-V2"]
line_type = ["-.", "--", ":"]

df1 = pd.read_excel(r'result1.xlsx', sheet_name='Sheet1')
df1.index = data1_names

data1 = [df1.loc['OUR-PPO', :], df1.loc['PPO-V1', :], df1.loc['PPO-V2', :]]

len_data = 51

for i in range(len(data1_names)):
    plt.xticks(fontsize=12)  # 设置x轴刻度字体大小
    plt.yticks(fontsize=12)  # 设置y轴刻度字体大小

    # plt.plot(np.arange(len_data), data1[i], line_type[i], label=data1_names[i], color=color_sequence[i], lw=1.3)
    plt.plot(np.arange(len_data), data1[i], line_type[i], label=data1_names[i], color=color_sequence[i], lw=1.3)
    plt.xlim(1, 50)
    plt.ylim(100000, 160000)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)  # 去掉上边框
    ax.spines['right'].set_visible(False)  # 去掉右边框

    plt.xlabel("Epochs", fontsize=12, fontweight='bold')
    plt.ylabel("Total latency", fontsize=12, fontweight='bold')

    aix = plt.gca()
    aix.tick_params(axis='both', direction='in', color='black', length=10, width=1)
    plt.legend(loc='center right', frameon=False, fontsize=12)

plt.savefig("各算法收敛总时延对比.png")
# plt.show()
plt.figure()
"""--------------------------------------------不同车辆数下的收敛情况--------------------------------------------"""
color_sequence = ['black', 'black', 'black', 'black', 'black']
data2_names = ["vehicle=100", "vehicle=200", "vehicle=300", "vehicle=400", "vehicle=500"]
line_type = [".", "-.", "--", ":",  "-"]

df2 = pd.read_excel(r'result2.xlsx', sheet_name='100-500')
df2.index = data2_names

data2 = [df2.loc['vehicle=100', :], df2.loc['vehicle=200', :], df2.loc['vehicle=300', :], df2.loc['vehicle=400', :],
         df2.loc['vehicle=500', :]]

len_data = 51

for i in range(len(data2_names)):
    plt.xticks(fontsize=12)  # 设置x轴刻度字体大小
    plt.yticks(fontsize=12)  # 设置y轴刻度字体大小

    plt.plot(np.arange(len_data), data2[i], line_type[i], label=data2_names[i], color=color_sequence[i], lw=1.3)
    plt.xlim(1, 50)
    plt.ylim(0, 250000)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)  # 去掉上边框
    ax.spines['right'].set_visible(False)  # 去掉右边框

    plt.xlabel("Epochs", fontsize=12, fontweight='bold')
    plt.ylabel("Total latency", fontsize=12, fontweight='bold')

    aix = plt.gca()
    aix.tick_params(axis='both', direction='in', color='black', length=10, width=1)
    plt.legend(loc='upper right', frameon=False, fontsize=12)

plt.savefig("不同车辆数下算法收敛情况.png")
plt.show()
plt.figure()
"""--------------------------------------------不同车辆数下的最大值与优化值对比--------------------------------------------"""
color_sequence = ['black', 'black']
data3_names = ["Initial value", "Optimization value"]
# line_type = ["-o", "-s", "-^", "->"]
line_type = ["-o", "-s"]
df3 = pd.read_excel(r'result2.xlsx', sheet_name='low-high')
df3.index = data3_names

data3 = [df3.loc['Initial value', :], df3.loc['Optimization value', :]]

len_data = 11

for i in range(len(data3_names)):
    plt.xticks(fontsize=12)  # 设置x轴刻度字体大小
    plt.yticks(fontsize=12)  # 设置y轴刻度字体大小

    plt.plot(np.arange(len_data), data3[i], line_type[i], label=data3_names[i], color=color_sequence[i], lw=1.3)
    plt.xlim(1, 10)
    plt.ylim(0, 250000)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)  # 去掉上边框
    ax.spines['right'].set_visible(False)  # 去掉右边框

    plt.xlabel("Epochs", fontsize=12, fontweight='bold')
    plt.ylabel("Total latency", fontsize=12, fontweight='bold')

    aix = plt.gca()
    aix.tick_params(axis='both', direction='in', color='black', length=10, width=1)
    plt.legend(loc='upper right', frameon=False, fontsize=12)

plt.savefig("初始值与收敛值对比.png")
# plt.show()
plt.figure()

"""--------------------------------------------任务完成时间对比--------------------------------------------"""
# 数据
categories = ['<1.5 s', '<2.5 s', '>2.5 s']
values1 = [22442, 5748, 11810]
values2 = [16863, 9159, 13978]
values3 = [17772, 6582, 15646]

# 设置每组柱状图的宽度
bar_width = 0.2

# 设置每组柱状图的 x 轴位置
r1 = np.arange(len(categories))
r2 = [x + bar_width for x in r1]
r3 = [x + bar_width for x in r2]

# 创建柱状图
plt.bar(r1, values1, color='black', width=bar_width, edgecolor='grey', label='OUR-PPO')
plt.bar(r2, values2, color='grey', width=bar_width, edgecolor='grey', label='RANDOM')
plt.bar(r3, values3, color='white', edgecolor='grey', width=bar_width, label='MAB')

# 添加标题和标签
plt.ylabel('Number of tasks', fontweight='bold')

# 添加 x 轴标签
plt.xticks([r + bar_width for r in range(len(categories))], categories)

# 添加图例
plt.legend()

# 显示图表
plt.savefig("任务完成时间对比.png")
plt.show()
plt.figure()


