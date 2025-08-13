from vec_env import MecServer, cloudServer, vehicle
from time_delay import *

import numpy as np
import pandas as pd

"""
    对比试验二
    MAB（多臂老虎机算法）
"""
# 测试次数
n_test = 5

# 每个轮次的时间片数量
n_timeslot = 100
n_servers = 40
# 设定车辆数量
n_vehicle = 400

"""##############################定义多臂赌博机##############################"""


class EpsilonGreedyMAB:
    def __init__(self, n_arms, epsilon):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)  # 每个臂被选择的次数
        self.values = np.zeros(n_arms)  # 每个臂的估计值

    def select_arm(self):
        if np.random.rand() < self.epsilon:
            # 随机选择一个臂
            return np.random.randint(0, self.n_arms)
        else:
            # 选择估计值最高的臂
            return np.argmax(self.values)

    def update(self, chosen_arm, reward):
        # 更新选择次数
        self.counts[chosen_arm] += 1
        # 更新估计值
        n = self.counts[chosen_arm]
        value = self.values[chosen_arm]
        # 使用增量更新公式更新估计值
        self.values[chosen_arm] = ((n - 1) / n) * value + (1 / n) * reward


"""##############################进行训练##############################"""
# 统计测试结果
t_test_test = np.zeros((n_test, n_timeslot, n_vehicle))
for test in range(n_test):
    print("test now: " + str(test + 1))

    # 实例化边缘服务器
    servers = []
    for i in range(n_servers):
        servers.append(MecServer(i))

    # 实例化云服务器
    cloud = cloudServer()

    # 实例化车辆
    vehicles = []
    for ID in range(n_vehicle):
        pos = ID * (16000 / n_vehicle)
        vehicles.append(vehicle(pos))

    env = vehicle(0)

    # 训练参数
    n_arms = env.n_actions
    epsilon = 0.1
    n_rounds = 1000

    # 为每个车辆创建一个智能体
    multi_agent = []
    for ID in range(n_vehicle):
        multi_agent.append(EpsilonGreedyMAB(n_arms, epsilon))

    for _ in range(n_rounds):
        # 记录每个时间片中，并行传输至某服务器的任务数量，以计算传输时延
        n_to_server = np.zeros(n_servers)
        n_to_server_to_cloud = 0
        n_to_cloud = 0

        # 记录车辆所属的服务器
        server_choose = 0

        # 记录一个时间片内所有车辆所产生任务大小
        all_works = np.zeros(n_vehicle)

        action = np.zeros(n_vehicle)
        r = np.zeros(n_vehicle)
        for ID in range(n_vehicle):
            server_choose = vehicles[ID].get_server()
            # TODO 产生任务
            work_size = vehicles[ID].product_data()
            all_works[ID] = work_size

            action[ID] = multi_agent[ID].select_arm()

            # 若选择动作0或1，则为卸载到RSU或通过RSU卸载到云端，若选择动作2，则为直接卸载到云端，对二者分别计数
            if action[ID] == 0 or action[ID] == 1:
                n_to_server[server_choose] += 1
                if action[ID] == 1:
                    n_to_server_to_cloud += 1
            elif action[ID] == 2:
                n_to_cloud += 1

        t_work = np.zeros(env.n_actions)
        for ID in range(n_vehicle):
            server_choose = vehicles[ID].get_server()
            # 判断是否存在任务迁移
            is_migration = 0

            work_size = all_works[ID]

            if n_to_server[server_choose] == 0:
                n_to_server[server_choose] = 1
            t_work[0] = cal_time_RSU(servers[server_choose].line, work_size, servers[server_choose].power,
                                     n_to_server[server_choose], is_migration)

            if n_to_server_to_cloud == 0:
                n_to_server_to_cloud = 1

            t_work[1] = cal_time_rsu_to_cloud(cloud.line, work_size, cloud.power, n_to_server[server_choose],
                                              n_to_server_to_cloud)

            if n_to_cloud == 0:
                n_to_cloud = 1
            t_work[2] = cal_time_cloud(cloud.line, work_size, cloud.power, n_to_cloud)

            min_time_action = np.argmin(t_work)
            min_time = np.min(t_work)

            # 对于实际选中的动作，进行入队处理
            if action[ID] == 0:
                servers[server_choose].pop_line(work_size)

            elif action[ID] == 1 or action[ID] == 2:
                cloud.pop_line(work_size)

            if min_time_action == action[ID]:
                r[ID] = 1
            else:
                r[ID] = -1

            a = int(action[ID])
            r_ = int(r[ID])
            multi_agent[ID].update(a, r_)

        cloud.handle_works()
        for i in range(n_servers):
            servers[i].handle_works()
        for ID in range(n_vehicle):
            vehicles[ID].forward()

    """##############################测试代码##############################"""
    action = np.zeros((n_timeslot, n_vehicle))

    for timeslot in range(n_timeslot):
        # 记录每个时间片中，并行传输至某服务器的任务数量，以计算传输时延
        n_to_server = np.zeros(n_servers)
        n_to_server_to_cloud = 0
        n_to_cloud = 0

        # 记录车辆所属的服务器
        server_choose = 0

        # 记录一个时间片内所有车辆所产生任务大小
        all_works = np.zeros(n_vehicle)

        for ID in range(n_vehicle):
            server_choose = vehicles[ID].get_server()
            # 产生任务
            work_size = vehicles[ID].product_data()
            all_works[ID] = work_size

            action[timeslot, ID] = multi_agent[ID].select_arm()

            # 若选择动作0或1，则为卸载到RSU或通过RSU卸载到云端，若选择动作2，则为直接卸载到云端，对二者分别计数
            if action[timeslot, ID] == 0 or action[timeslot, ID] == 1:
                n_to_server[server_choose] += 1
                if action[timeslot, ID] == 1:
                    n_to_server_to_cloud += 1
            elif action[timeslot, ID] == 2:
                n_to_cloud += 1

        t_work = 0
        for ID in range(n_vehicle):
            server_choose = vehicles[ID].get_server()
            # 判断是否存在任务迁移
            is_migration = 0

            work_size = all_works[ID]
            if action[timeslot, ID] == 0:
                if n_to_server[server_choose] == 0:
                    n_to_server[server_choose] = 1
                t_work = cal_time_RSU(servers[server_choose].line, work_size, servers[server_choose].power,
                                     n_to_server[server_choose], is_migration)
                servers[server_choose].pop_line(work_size)
            elif action[timeslot, ID] == 1:
                if n_to_server_to_cloud == 0:
                    n_to_server_to_cloud = 1
                t_work = cal_time_rsu_to_cloud(cloud.line, work_size, cloud.power,
                                              n_to_server[server_choose],
                                              n_to_server_to_cloud)
                cloud.pop_line(work_size)
            elif action[timeslot, ID] == 2:
                if n_to_cloud == 0:
                    n_to_cloud = 1
                t_work = cal_time_cloud(cloud.line, work_size, cloud.power, n_to_cloud)
                cloud.pop_line(work_size)

            t_test_test[test, timeslot, ID] = t_work

        cloud.handle_works()
        for i in range(n_servers):
            servers[i].handle_works()
        for ID in range(n_vehicle):
            vehicles[ID].forward()

print(t_test_test)

# 将三维矩阵转换为DataFrame
df = pd.DataFrame(data=[item for sublist in t_test_test for item in sublist])

# 存储DataFrame到Excel文件
df.to_excel('output.xlsx', index=False)
