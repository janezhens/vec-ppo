from vec_env import MecServer, cloudServer, vehicle
from RL_PPO import PPO
from time_delay import *

import numpy as np
import tensorflow.compat.v1 as tf
import pandas as pd

"""
    假设车辆能够在本地处理一些操作，但如果车辆无法执行某些任务，则会将这些任务卸载到远程服务器。
    所设定的中央控制器负责处理这部分需要卸载的任务

    动作的选择有三类：
        边缘
        通过RSU到云
        云
"""

# 版本兼容代码
tf.disable_v2_behavior()
tf.reset_default_graph()


# 测试次数
n_test = 5
# 训练轮次
epochs = 50
# 每个轮次的时间片数量
n_timeslot = 100
n_servers = 40

# 设定车辆数量
n_vehicle = 400

# 统计结果
t_epochs = np.zeros([n_test, epochs])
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

    # 工具环境
    env = vehicle(0)

    # 为每个车辆创建一个智能体
    multi_agent = []
    for ID in range(n_vehicle):
        multi_agent.append(PPO(num_features=env.n_features, num_actions=env.n_actions, gamma=.98, lam=1, epsilon=.2,
                               value_network_lr=0.01, policy_network_lr=0.01, value_network_hidden_size=100,
                               policy_network_hidden_size_1=40, policy_network_hidden_size_2=35,
                               policy_network_hidden_size_3=30))

    # 存储一次epochs内所有数据，用于PPO算法阶段式的学习
    s = np.zeros([n_timeslot, env.n_features * n_vehicle])
    r = np.zeros([n_timeslot, n_vehicle])
    action = np.zeros([n_timeslot, n_vehicle])

    for epoch in range(epochs):
        tf.reset_default_graph()
        print("epoch now: " + str(epoch + 1))

        t_timeslots = np.zeros(n_timeslot)

        # 每个训练轮次开始时，初始化云端、RSU服务器和车辆
        cloud.reset()
        for server_ID in range(n_servers):
            servers[server_ID].reset()

        for ID in range(n_vehicle):
            pos = ID * (16000 / n_vehicle)
            vehicles[ID].reset(pos)

        # 记录二则化的动作，用于神经网络的更新
        a_binarized = np.zeros([n_timeslot, n_vehicle * env.n_actions])

        '''
            运行所有时间片后，储存数据
        '''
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
            """
            第一次循环：
                获取观测值
                使用观测值获取动作选择和动作的概率
                获得动作的二元化表示
                统计同一轮中选择卸载到临近服务器和云端的任务数量
                统计那些选择卸载到最短服务器的设备所选择的设备号
            """
            for ID in range(n_vehicle):
                server_choose = vehicles[ID].get_server()
                # 产生任务
                # work_size, _, _ = vehicles[ID].product_data(timeslot)
                work_size = vehicles[ID].product_data(timeslot)
                all_works[ID] = work_size
                # TODO 状态设定为任务大小，所属服务器的队列长度，云服务器的队列长度
                s[timeslot, ID * env.n_features:ID * env.n_features + env.n_features] = \
                    [work_size, servers[server_choose].line, cloud.line]
                action[timeslot, ID] = np.random.choice(range(multi_agent[ID].num_actions), p=multi_agent[ID].Pi.
                                                        get_dist(np.array(s[timeslot, ID * env.n_features:ID * env.
                                                                          n_features + env.n_features])[np.newaxis, :])[0])
                # 记录归一化的动作
                action_choose = action[timeslot, ID]
                action_choose = int(action_choose)
                a_binarized[timeslot, ID * env.n_actions + action_choose] = 1

                # 若选择动作0或1，则为卸载到RSU或通过RSU卸载到云端，若选择动作2，则为直接卸载到云端，对二者分别计数
                if action[timeslot, ID] == 0 or action[timeslot, ID] == 1:
                    n_to_server[server_choose] += 1
                    if action[timeslot, ID] == 1:
                        n_to_server_to_cloud += 1
                elif action[timeslot, ID] == 2:
                    n_to_cloud += 1

            """
            第二次循环：
                根据动作选择，计算每个任务的执行时间
                并判断所选动作是否是最小时延动作
            """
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
                if action[timeslot, ID] == 0:
                    servers[server_choose].pop_line(work_size)

                elif action[timeslot, ID] == 1 or action[timeslot, ID] == 2:
                    cloud.pop_line(work_size)

                the_action = int(action[timeslot, ID])

                if min_time_action == action[timeslot, ID]:
                    r[timeslot, ID] = 1
                else:
                    r[timeslot, ID] = -1

                t_timeslots[timeslot] += t_work[the_action]

            servers_line = []

            cloud.handle_works()
            for i in range(n_servers):
                servers[i].handle_works()
                servers_line.append(servers[i].line)
            for ID in range(n_vehicle):
                vehicles[ID].forward()
            # print('RSU服务器的队列长度为：', servers_line)
            # print('云服务器的队列长度为：', cloud.line)

        # print(r)
        # print(action)
        # print(t_timeslots)
        t_epochs[test, epoch] = sum(t_timeslots)

        """
            一个epoch中所有时间片结束之后
            需要的数据都已经按时间片统计好
            按智能体为主体，进行数据的封装和学习
        """
        # s = np.zeros([n_timeslot, env.n_features * n_device])
        # r = np.zeros([n_timeslot, n_device])
        # a_binarized = np.zeros([n_timeslot, n_device * env.n_actions])
        for ID in range(n_vehicle):
            buffer_r = []
            buffer_a = []
            buffer_s = []

            for timeslot in range(n_timeslot):
                buffer_a.append(a_binarized[timeslot, ID*env.n_actions:ID*env.n_actions+env.n_actions])
                buffer_r.append(r[timeslot, ID])
                buffer_s.append(s[timeslot, ID*env.n_features:ID*env.n_features+env.n_features])

                if timeslot == n_timeslot-1:
                    buffer_a = np.vstack(buffer_a)
                    buffer_r = np.array(buffer_r, dtype=np.float_)
                    buffer_s = np.vstack(buffer_s)
                    # 类似Q_learning算法里的reward反馈机制
                    targets = multi_agent[ID].discount_rewards(buffer_r)
                    # print("targets=", targets)
                    for i in range(len(buffer_s)):
                        multi_agent[ID].V.update([buffer_s[i]], [targets[i]])
                    # 也是一种反向价值传播机制
                    ep_advantages = multi_agent[ID].calculate_advantages(buffer_r, multi_agent[ID].V.get(buffer_s))
                    # print("ep_advantages=", ep_advantages)
                    vs = multi_agent[ID].V.get(buffer_s)
                    multi_agent[ID].Pi.update(buffer_s, buffer_a, ep_advantages)
        """-----------------------------------最后一轮训练时，检测算法效果-----------------------------------"""
        if epoch == (epochs-1):
            # 初始化云端、RSU服务器和车辆
            cloud.reset()
            for server_ID in range(n_servers):
                servers[server_ID].reset()

            for ID in range(n_vehicle):
                pos = ID * (16000 / n_vehicle)
                vehicles[ID].reset(pos)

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

                    s[timeslot, ID * env.n_features:ID * env.n_features + env.n_features] = \
                        [work_size, servers[server_choose].line, cloud.line]
                    action[timeslot, ID] = np.random.choice(range(multi_agent[ID].num_actions),
                                                            p=multi_agent[ID].Pi.
                                                            get_dist(
                                                                np.array(s[timeslot, ID * env.n_features:ID * env.
                                                                         n_features + env.n_features])[np.newaxis,
                                                                :])[0])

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

                    the_action = int(action[timeslot, ID])
                    t_test_test[test, timeslot, ID] = t_work

                cloud.handle_works()
                for i in range(n_servers):
                    servers[i].handle_works()
                for ID in range(n_vehicle):
                    vehicles[ID].forward()

    print(t_epochs)
print(t_test_test)

# 将三维矩阵转换为DataFrame
df = pd.DataFrame(data=[item for sublist in t_test_test for item in sublist])

# 存储DataFrame到Excel文件
df.to_excel('output.xlsx', index=False)

writer = pd.ExcelWriter('results.xlsx')
times_all_epochs = pd.DataFrame(t_epochs)
times_all_epochs.to_excel(writer, 'time_all_epochs', float_format='%.5f')
writer.save()
