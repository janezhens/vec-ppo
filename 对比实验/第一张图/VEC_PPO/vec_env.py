# -*- coding: UTF-8 -*-
# ---路西法和酱酱君---
from data_product import all_work, one_work
from road import road_set
import math
"""
    完成环境的设定
    车辆类：位置、速度、运行规则
    边缘服务器：计算能力、运行规则
    云服务器：计算能力、运行规则

    特征思路：
    短期载荷（STL），WLAN delay，任务大小
"""

# RSU/cloud虚拟机数量 2/20 共20个RSU
# RSU/cloud容量：20/150 GIPS
# RSU的范围：半径200m

road = road_set()


class vehicle:
    def __init__(self, pos):
        # 三种动作空间
        self.action_space = ['0', '1', '2']
        self.n_actions = len(self.action_space)
        # 状态空间暂定
        self.n_features = 3

        # 位置和速度
        self.pos = pos
        self.speed = road.get_speed(pos)

        self.work_size = 0
        self.occ_RSU = 0
        self.occ_cloud = 0

    def forward(self):
        self.pos += self.speed
        if self.pos >= 16000:
            self.pos = self.pos % 16000
        self.speed = road.get_speed(self.pos)

    def product_data(self, t):
        # self.work_size, self.occ_RSU, self.occ_cloud = all_work(t)
        self.work_size = one_work()
        # return self.work_size, self.occ_RSU, self.occ_cloud
        return self.work_size

    def get_server(self):
        server_choose = math.floor(self.pos / 400)
        return server_choose

    def reset(self, pos):
        self.pos = pos
        self.speed = road.get_speed(self.pos)


class MecServer:
    def __init__(self, ID):
        self.ID = ID
        self.line = 0
        self.power = 10000

        # self.vm = 2
        # self.capacity = 20

    def pop_line(self, work_size):
        self.line += work_size
        return self.line

    def handle_works(self):
        self.line -= self.power
        if self.line < 0:
            self.line = 0

    def reset(self):
        self.line = 0


class cloudServer:
    def __init__(self):
        self.line = 0
        self.power = 400000

        # self.vm = 20
        # self.capacity = 150

    def pop_line(self, work_size):
        self.line += work_size
        return self.line

    def handle_works(self):
        self.line -= self.power
        if self.line < 0:
            self.line = 0

    def reset(self):
        self.line = 0
