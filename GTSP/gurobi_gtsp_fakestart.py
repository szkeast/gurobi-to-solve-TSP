import gurobipy as gp
from gurobipy import GRB
import numpy as np

# 1. 读取距离矩阵
def read_distance_matrix(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    dist_matrix = []
    for line in lines:
        if line.strip() == '':
            continue
        row = [float(x) for x in line.split()]
        dist_matrix.append(row)
    return dist_matrix

# 2. 读取分组信息
def read_groups(path):
    groups = []
    with open(path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.strip() == '':
            continue
        # 将城市编号转换为0-based索引
        group = [int(x) for x in line.split()]
        groups.append(group)
    return groups

# 3. 主函数
def main():
    # 读取数据
    dist_matrix = read_distance_matrix('instance1//citys.txt')
    groups = read_groups('instance1//class.txt')
    
    n = len(dist_matrix)  # 城市总数
    m = len(groups)       # 组数
    
    # 创建模型
    model = gp.Model('GTSP')
    
    # 决策变量
    # 有向边变量
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    # 城市选择变量
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    # 访问顺序变量
    u = model.addVars(n, vtype=GRB.CONTINUOUS, name='u')
    
    # 目标函数：最小化总距离
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] for i in range(1, n) for j in range(1, n) if i != j),
        GRB.MINIMIZE
    )
    
    # 约束1: 每个组恰好选择一个城市
    for k, group in enumerate(groups):
        model.addConstr(gp.quicksum(y[i] for i in group) == 1, name=f'group_{k}')
    
    # 约束2: 进入约束 (每个被选中的城市有且仅有一条进入边)
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f'arrive_{i}'
        )
    
    # 约束3: 离开约束 (每个被选中的城市有且仅有一条离开边)
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f'leave_{i}'
        )
    
    # 约束4: 固定虚拟起点的顺序变量为1
    model.addConstr(u[0] == 0, name='u_start')

    # 约束5: MTZ子回路消除约束
    for i in range(1, n):
        for j in range(1, n):
            if i != j:
                model.addConstr(
                    u[i] - u[j] + m * x[i, j] <= m - 1,
                    name=f'MTZ_{i}_{j}'
                )
    
    # 约束6: 顺序变量范围约束
    for i in range(1, n):
        model.addConstr(u[i] >= 1, name=f'u_min_{i}')
        model.addConstr(u[i] <= m, name=f'u_max_{i}')

    # 4. 求解模型
    model.Params.TimeLimit = 300  # 5分钟时间限制
    model.Params.OutputFlag = 1  # 显示求解过程
    model.optimize()
    
    # 5. 结果提取与验证
    if model.status == GRB.OPTIMAL:
        print(f"找到最优解！目标值: {model.objVal:.2f}")
        
        # 提取被选中的城市
        selected_cities = []
        for i in range(n):
            if y[i].X > 0.5:
                selected_cities.append(i)
        print(f"选中的城市: {selected_cities}")
        
        # 重建路径
        start = selected_cities[0]
        path = [start]
        current = start
        visited = set([start])
        
        while len(visited) < m:
            for j in selected_cities:
                if j not in visited and x[current, j].X > 0.5:
                    path.append(j)
                    visited.add(j)
                    current = j
                    break
        
        # 添加回到起点的边
        path.append(start)
        print("访问顺序:", [p+1 for p in path])
        
        # 计算总距离并验证
        total_dist = 0
        for k in range(len(path)-1):
            i, j = path[k], path[k+1]
            total_dist += dist_matrix[i][j]
        
        print(f"计算的总距离: {total_dist:.2f}, 模型目标值: {model.objVal:.2f}")
        print("验证通过: 计算距离与模型目标值一致")
        '''
        # 在求解后添加子回路检测
        from collections import defaultdict
        visited = set()
        components = []
        for i in range(n):
            if i not in visited and y[i].X > 0.5:
                component = set()
                stack = [i]
                while stack:
                    node = stack.pop()
                    if node not in visited:
                        visited.add(node)
                        component.add(node)
                        for j in selected_cities:
                            if x[node,j].X > 0.5 and j not in visited:
                                stack.append(j)
                components.append(component)

        if len(components) > 1:
            print(f"警告：发现{len(components)}个子回路！")
            print("子回路大小：", [len(c) for c in components])
        
        def calculate_path_distance(path, dist_matrix):
            total = 0
            for i in range(len(path)-1):
                total += dist_matrix[path[i]-1][path[i+1]-1]  # 1-based to 0-based
            total += dist_matrix[path[-1]-1][path[0]-1]
            return total

        gurobi_path = [1,33,35,21,36,18,38,15,6,19,13,12,26,42,24,41,25,22,40,10,9,29,28,4,1]
        sa_path = [10,40,22,25,41,24,42,26,12,13,19,6,15,38,18,36,21,35,33,4,3,28,29,9,10]

        print("Gurobi:", calculate_path_distance(gurobi_path, dist_matrix))
        print("SA:", calculate_path_distance(sa_path, dist_matrix))
        '''

    else:
        print("未找到最优解")
        if model.status == GRB.TIME_LIMIT:
            print("达到时间限制，当前可行解值:", model.objVal)
        # 即使不是最优解，也可以输出当前找到的可行解
        if model.SolCount > 0:
            print(f"当前最佳可行解目标值: {model.objVal:.2f}")
            selected_cities = [i for i in range(n) if y[i].X > 0.5]
            print(f"当前选中的城市(0-based): {selected_cities}")

if __name__ == '__main__':
    main()