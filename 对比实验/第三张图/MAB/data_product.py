# -*- coding: UTF-8 -*-
# ---路西法和酱酱君---
import numpy as np

# 三种任务类型
#   导航类任务：
#       /判定周期：3s
#       /产生概率：30%
#       期望延迟：最大0.5s
#       延迟敏感度：0.5
#       上传/下载额外数据：20/20kB
#       /任务大小：300kb
#       RSU/云虚拟机的占用率：6/1.6
#   危险判定类任务：
#       /判定周期：5s
#       /产生概率：35%
#       期望延迟：最大1s
#       延迟敏感度：0.8
#       上传/下载额外数据：40/20kB
#       /任务大小：1000kb
#       RSU/云虚拟机的占用率：20/4
#   娱乐类任务：
#       /判定周期：15s
#       /产生概率：35%
#       期望延迟：最大1.5s
#       延迟敏感度：0.25
#       上传/下载额外数据：20/80kB
#       /任务大小：2000kb
#       RSU/云虚拟机的占用率：40/8


# 导航任务
def Navigation_work(t):
    # work = 0
    # is_product = 0
    # if t % 3 == 0:
    #     x = [0, 300]
    #     p = [0.7, 0.3]
    #
    #     work = np.random.choice(x, p=p)
    #     if work > 0:
    #         is_product = 1
    work = 300
    is_product = 1

    return work, is_product


def Danger_work(t):
    work = 0
    is_product = 0
    if t % 5 == 0:
        x = [0, 1000]
        p = [0.65, 0.35]

        work = np.random.choice(x, p=p)
        if work > 0:
            is_product = 1

    return work, is_product


def Infotainment_work(t):
    work = 0
    is_product = 0
    if t % 15 == 0:
        x = [0, 2000]
        p = [0.65, 0.35]

        work = np.random.choice(x, p=p)
        if work > 0:
            is_product = 1

    return work, is_product


def all_work(t):
    work_1, o1 = Navigation_work(t)
    work_2, o2 = Danger_work(t)
    work_3, o3 = Infotainment_work(t)

    work = work_1 + work_2 + work_3
    occupy_RSU = o1*6 + o2*20 + o3*40
    occupy_cloud = o1*1.6 + o2*4 + o3*8
    return work, occupy_RSU, occupy_cloud


def one_work():

    x = [300, 1000, 2000, 1300, 2300, 3000, 3300]
    p = [0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]

    work = np.random.choice(x, p=p)
    return work


'''
works = np.zeros(100)
occ_RSU = np.zeros(100)
occ_cloud = np.zeros(100)
for i in range(100):
    works[i], occ_RSU[i], occ_cloud[i] = all_work(i)

print(works)
print(occ_RSU)
print(occ_cloud)
'''
