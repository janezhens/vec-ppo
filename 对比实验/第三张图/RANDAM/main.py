from vec_env import MecServer, cloudServer, vehicle
from time_delay import *

import numpy as np
import pandas as pd

"""
    对比试验一
    随机选择卸载路径
"""
# 测试次数
n_test = 5

# 每个轮次的时间片数量
n_timeslot = 100
n_servers = 40
# 设定车辆数量
n_vehicle = 400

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

    action = np.zeros((n_timeslot, n_vehicle))

    for timeslot in range(n_timeslot):
        # 记录一个时间片内每个车辆所属的RSU边缘服务器
        all_offload_server = np.zeros(n_vehicle)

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
            # work_size, _, _ = vehicles[ID].product_data(timeslot)
            work_size = vehicles[ID].product_data(timeslot)
            all_works[ID] = work_size

            action[timeslot, ID] = np.random.choice(range(env.n_actions))

            # 若选择动作0或1，则为卸载到RSU或通过RSU卸载到云端，若选择动作2，则为直接卸载到云端，对二者分别计数
            if action[timeslot, ID] == 0 or action[timeslot, ID] == 1:
                n_to_server[server_choose] += 1
                if action[timeslot, ID] == 1:
                    n_to_server_to_cloud += 1
            elif action[timeslot, ID] == 2:
                n_to_cloud += 1
        # print(action)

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

            the_action = int(action[timeslot, ID])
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
