# -*- coding: UTF-8 -*-
# ---路西法和酱酱君---

# 网络排队模型：
# WLAN/MAN Bandwidth 10/1000Mps
# WAN/WAN 50/20 Mbps
# WAN/WAN 150/160ms
import numpy as np

"""
    设定了任务卸载和上传的模块
    1.车辆通过WLAN接口将任务发送到边缘服务器，使用IEEE802.11协议进行V2R通信
    2.任务通过WAN卸载到云服务器
        通过RSU（光纤通信链路）
        通过蜂窝网络
    3.RSU之间通过城域网（MAN）链接，通过任务迁移来共享计算能力
        当车辆在卸载任务执行之前离开了服务RSU的范围，则结果将通过其它RSU以多跳方式传输给相关车辆
        只有当车辆在上传或下载数据时离开服务RSU的范围时，切换操作才会失败

    参考相关文献后，对传输速率做以下设定：
        车辆和rsu之间：10 Mbps
        车辆和云之间：20 Mbps
        rsu和云之间：所有rsu都连接到高速网络，并通过光纤网络等传统基础设施提供Internet访问。
"""

'''
    使用信噪比公式，当选择某条路径的车辆过多时，该条路径网速变慢
    若选择卸载到RSU服务器
        上传时延+处理时延+结果返回时延+任务迁移时延
    若选择通过RSU服务器卸载到云服务器
        上传至RSU时延+上传至云端时延+处理时延+返回至RSU时延+返回至车辆时延
    若选择直接卸载到云服务器
        上传时延+处理时延+结果返回时延
'''

# 用于计算三种卸载情况下的时延

# 任务大小和返回结果大小的比值
D_d = 0.1
# 功率
# 车辆的信号发射功率
P1 = 10
# RSU服务器的发射功率
P2 = 50
# 信道增益,综合取值后得一
O = 1


# 计算香农公式中的信噪比
def sinr(n):
    U = abs(np.random.normal(1, 1))
    if n == 1:
        sinr_ = 1
    else:
        sinr_ = (P1 * O) / ((n - 1) * P1 * O + U)
    return sinr_


def sinr2(n):
    U = abs(np.random.normal(1, 1))
    if n == 1:
        sinr_ = 1
    else:
        sinr_ = (P2 * O) / ((n - 1) * P2 * O + U)
    return sinr_


def cal_time_RSU(l, d, f, n, is_migration):
    r = 10000 * np.log2(1 + sinr(n))
    # 上传时延+处理时延+结果返回时延+任务迁移时延
    t = d / r + (l + d) / f + d * D_d / r + is_migration * d * D_d / (r * 100)
    return t


def cal_time_rsu_to_cloud(l, d, f, n1, n2):
    r1 = 10000 * np.log2(1 + sinr(n1))
    r2 = 50000 * np.log2(1 + sinr2(n2))
    # 上传至RSU时延+上传至云端时延+处理时延+返回至RSU时延+返回至车辆时延
    t = d / r1 + d / r2 + (l + d) / f + d * D_d / r2 + d * D_d / r1
    return t


def cal_time_cloud(l, d, f, n):
    r = 20000 * np.log2(1 + sinr(n))
    # 上传时延+处理时延+结果返回时延
    t = d / r + (l + d) / f + d * D_d / r
    return t
