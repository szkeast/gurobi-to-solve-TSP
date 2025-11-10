import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time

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
        group = [int(x)-1 for x in line.split()]
        groups.append(group)
    return groups

# 3. 求解单个起点的GTSP问题（使用MTZ约束）
def solve_gtsp_for_start(start, dist_matrix, groups):
    n = len(dist_matrix)
    m_val = len(groups)
    
    # 创建模型
    model = gp.Model(f'GTSP_Start_{start}')
    
    # 决策变量
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    u = model.addVars(n, vtype=GRB.CONTINUOUS, name='u')  # MTZ顺序变量
    
    # 目标函数
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] 
                    for i in range(n) for j in range(n) if i != j),
        GRB.MINIMIZE
    )
    
    # 约束1: 固定起点
    model.addConstr(y[start] == 1, name='fix_start')
    
    # 约束2: 起点所在组只能选起点
    start_group_idx = None
    for k, group in enumerate(groups):
        if start in group:
            start_group_idx = k
            for i in group:
                if i != start:
                    model.addConstr(y[i] == 0, name=f'group_{k}_exclude_{i}')
            break
    
    # 约束3: 其他组选一个城市
    for k, group in enumerate(groups):
        if k != start_group_idx:
            model.addConstr(gp.quicksum(y[i] for i in group) == 1, name=f'group_{k}')
    
    # 约束4: 进入约束
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f'arrive_{i}'
        )
    
    # 约束5: 离开约束
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f'leave_{i}'
        )
    
    # 约束6: 起点只能有一条出边
    model.addConstr(
        gp.quicksum(x[start, j] for j in range(n) if j != start) == 1,
        name='start_leave'
    )
    
    # ========== MTZ约束 ==========
    # 约束7: 固定起点的顺序为0
    model.addConstr(u[start] == 0, name='u_start')
    
    # 约束8: 其他节点的顺序范围 (1到m_val-1)
    for i in range(n):
        if i != start:
            model.addConstr(u[i] >= 1, name=f'u_min_{i}')
            model.addConstr(u[i] <= m_val - 1, name=f'u_max_{i}')
    
    # 约束9: MTZ子回路消除约束
    for i in range(n):
        for j in range(n):
            if i != j and i != start and j != start:  # 排除起点
                model.addConstr(
                    u[i] - u[j] + m_val * x[i, j] <= m_val - 1,
                    name=f'MTZ_{i}_{j}'
                )
    
    # 特殊约束: 从起点出发的边
    for j in range(n):
        if j != start:
            model.addConstr(
                u[j] >= 1 - m_val * (1 - x[start, j]),
                name=f'start_to_{j}'
            )
    
    # 特殊约束: 回到起点的边
    for i in range(n):
        if i != start:
            model.addConstr(
                u[i] <= m_val - 1 + m_val * (1 - x[i, start]),
                name=f'return_to_start_{i}'
            )
    
    # 求解模型
    model.Params.OutputFlag = 0 # 减少输出
    model.Params.TimeLimit = 300  # 5分钟时间限制
    model.optimize()
    
    if model.status == GRB.OPTIMAL:
        # 提取选中的城市
        selected_cities = [i for i in range(n) if y[i].X > 0.5]
        
        # 重建路径
        path = [start]
        current = start
        visited = set([start])
        
        while len(visited) < len(selected_cities):
            for j in selected_cities:
                if j not in visited and x[current, j].X > 0.5:
                    path.append(j)
                    visited.add(j)
                    current = j
                    break
        
        # 回到起点形成闭环
        path.append(start)
        
        # 计算总距离
        total_dist = 0
        for i in range(len(path)-1):
            total_dist += dist_matrix[path[i]][path[i+1]]
        
        return model.ObjVal, total_dist, path, model.Runtime
    else:
        return float('inf'), float('inf'), [], model.Runtime

# 4. 主函数
def main():
    # 读取数据
    dist_matrix = read_distance_matrix('citys.txt')
    groups = read_groups('class.txt')
    
    n = len(dist_matrix)
    group1 = groups[0]  # 第一组
    
    print(f"第一组包含 {len(group1)} 个城市")
    print("开始枚举起点求解...")
    
    # 存储结果
    best_obj = float('inf')
    best_path = []
    best_start = None
    results = []
    
    # 枚举第一组中的每个起点
    for start in group1:
        print(f"\n求解起点: {start+1})")
        start_time = time.time()
        obj, dist, path, runtime = solve_gtsp_for_start(start, dist_matrix, groups)
        
        if obj < best_obj:
            best_obj = obj
            best_path = path
            best_start = start
        
        results.append({
            'start': start,
            'objective': obj,
            'distance': dist,
            'path': path,
            'runtime': runtime
        })
        
        print(f"  目标值: {obj:.2f}, 计算距离: {dist:.2f}, 用时: {runtime:.2f}s")
        print(f"  路径: {[p+1 for p in path]}")
    
    # 输出最佳结果
    if best_obj < float('inf'):
        # 保存所有结果
        print("\n===== 所有起点结果 =====")
        for res in results:
            print(f"起点 {res['start']+1}: 目标值={res['objective']:.2f}, 距离={res['distance']:.2f}, 用时={res['runtime']:.2f}s")

        print("\n===== 最佳解 =====")
        print(f"起点: {best_start+1} (0-based: {best_start})")
        print(f"目标值: {best_obj:.2f}")
        print(f"路径: {[p+1 for p in best_path]}")
        
        # 计算并输出总距离
        total_dist = sum(dist_matrix[best_path[i]][best_path[i+1]] for i in range(len(best_path)-1))
        print(f"总距离: {total_dist:.2f}")
        
    else:
        print("未找到可行解")

if __name__ == '__main__':
    main()