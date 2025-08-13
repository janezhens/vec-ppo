# -*- coding: UTF-8 -*-
# ---路西法和酱酱君---

"""
    参考论文设定
    一共16km，每400m一个rsu服务器
    每段路的速度不同，分别为18km/h 36km/h 72km/h
    即5m/s 10m/s 20m/s

    在模拟过程中，为了保持车辆数量不变，将道路建模为环形路线。
"""
import numpy as np
import math


class road_set:
    def __init__(self):
        self.speed = np.zeros(40)
        for i in range(40):
            if 0 <= i < 15 or 20 <= i < 30 or 35 <= i < 40:
                self.speed[i] = 20
            elif 15 <= i < 17 or 18 <= i < 20 or 30 <= i < 32 or 33 <= i < 35:
                self.speed[i] = 10
            elif i == 17 or i == 32:
                self.speed[i] = 5

        self.length = 16000

    def get_speed(self, position):
        speed_index = math.floor(position / 400)
        return self.speed[speed_index]


'''
a = road_set()
# print(a.speed)
for i in range(16000):
    print(i, a.get_speed(i))
'''

