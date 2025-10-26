import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import sys
import itertools

def read_distance_matrix(path):
    """读取距离矩阵文件"""
    with open(path, 'r') as f:
        lines = f.readlines()
    dist_matrix = []
    for line in lines:
        if line.strip() == '':
            continue
        row = [float(x) for x in line.split()]
        dist_matrix.append(row)
    return dist_matrix

def read_groups(path):
    """读取分组信息文件"""
    groups = []
    with open(path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.strip() == '':
            continue
        group = [int(x)-1 for x in line.split()]
        groups.append(group)
    return groups

def read_file(path):
    """读取标准GTSP文件格式"""
    with open(path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip() != '']
    
    dimension = 0
    groups_count = 0
    edge_weight_section_index = -1
    node_group_section_index = -1
    
    # 解析文件头信息
    for i, line in enumerate(lines):
        if line.startswith("DIMENSION:"):
            dimension = int(line.split(':')[1])
        elif line.startswith("GROUPS:"):
            groups_count = int(line.split(':')[1])-1
        elif line == "EDGE_WEIGHT_SECTION":
            edge_weight_section_index = i + 1
        elif line == "NODE_GROUP_SECTION":
            node_group_section_index = i + 1
    
    if dimension == 0 or groups_count == 0:
        raise ValueError("Invalid ESC07 file format")
    
    # 读取距离矩阵
    dist_matrix = []
    for i in range(edge_weight_section_index+1, edge_weight_section_index + dimension):
        row = [float(x) for x in lines[i].split()]
        dist_matrix.append(row[1:1+dimension])
    
    # 读取分组信息
    groups = []
    current_line = node_group_section_index+1
    for _ in range(groups_count):
        parts = lines[current_line].split()
        group_nodes = []
        for part in parts[1:]:  # 跳过组号
            if part == '-1':
                break
            group_nodes.append(int(part) - 2)  # 转换为0-based索引
        groups.append(group_nodes)
        current_line += 1
    
    return dist_matrix, groups

def extract_precedence_constraints(dist_matrix, groups):
    """提取组顺序约束并计算传递闭包"""
    n = len(dist_matrix)
    m_val = len(groups)
    
    # 创建组索引映射
    group_index = [-1] * n
    for k, group in enumerate(groups):
        for i in group:
            group_index[i] = k
    
    # 收集直接顺序约束
    precedence_pairs = set()
    for i in range(n):
        for j in range(n):
            if dist_matrix[j][i] == -1 and group_index[i] != group_index[j]:
                precedence_pairs.add((group_index[j], group_index[i]))
    
    # 计算传递闭包
    adj_matrix = [[False] * m_val for _ in range(m_val)]
    for (k1, k2) in precedence_pairs:
        adj_matrix[k1][k2] = True
    
    # Warshall算法计算传递闭包
    for k in range(m_val):
        for i in range(m_val):
            for j in range(m_val):
                if adj_matrix[i][k] and adj_matrix[k][j]:
                    adj_matrix[i][j] = True
    
    # 收集所有传递约束
    transitive_edges = set()
    for i in range(m_val):
        for j in range(m_val):
            if i != j and adj_matrix[i][j]:
                transitive_edges.add((i, j))
    
    # 计算组入度（有多少组必须在当前组之前）
    in_degree = [0] * m_val
    for i in range(m_val):
        for j in range(m_val):
            if adj_matrix[i][j]:
                in_degree[j] += 1
                
    # 找到起点组（入度为0的组）
    start_groups = []
    for k in range(m_val):
        if in_degree[k] == 0:
            start_groups.append(k)
    
    # 替换-1为大数
    for i in range(n):
        for j in range(n):
            if dist_matrix[i][j] == -1:
                dist_matrix[i][j] = 1e9
    
    return transitive_edges, group_index, start_groups

def solve_gtsp(dist_matrix, groups, precedence_edges, group_index, start_groups):
    """使用DFJ方法求解GTSP问题，直接消除回路"""
    n = len(dist_matrix)
    m_val = len(groups)
    
    model = gp.Model('GTSP_DFJ')
    
    # 决策变量
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    
    # 目标函数
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] 
                    for i in range(n) for j in range(n) if i != j),
        GRB.MINIMIZE
    )
    
    # 添加组选择约束 - 每组选一个城市
    for k, group in enumerate(groups):
        model.addConstr(gp.quicksum(y[i] for i in group) == 1, name=f'group_{k}')
    
    # 进入和离开约束
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f'arrive_{i}'
        )
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f'leave_{i}'
        )
    
    # 起点约束 - 从起点组中选择一个起点
    #start_vars = [y[i] for group_idx in start_groups for i in groups[group_idx]]
    #model.addConstr(gp.quicksum(start_vars) == 1, name='start_group')
    
    # 添加组顺序约束
    M = m_val*2  # 大M值
    for (k1, k2) in precedence_edges:
        for i in groups[k1]:
            for j in groups[k2]:
                # 组k1必须在组k2之前访问
                model.addConstr(
                    (y[i] == 1) >> (gp.quicksum(x[i, k] for k in range(n)) >= 
                                     gp.quicksum(x[k, j] for k in range(n))),
                    name=f'precedence_{i}_{j}_{k1}_{k2}'
                )
    
    # 存储变量供DFJ回调使用
    model._x = x
    model._n = n
    
    # DFJ回调函数 - 用于消除子回路
    def subtour_elimination(model, where):
        if where == GRB.Callback.MIPSOL:
            # 获取当前解
            x_val = model.cbGetSolution(model._x)
            
            # 找出选中的边
            selected_edges = []
            for i in range(model._n):
                for j in range(model._n):
                    if i != j and x_val[i, j] > 0.5:
                        selected_edges.append((i, j))
            
            # 构建邻接表
            adj = {}
            for i in range(model._n):
                adj[i] = []
            for i, j in selected_edges:
                adj[i].append(j)
            
            # 寻找所有连通分量
            visited = set()
            components = []
            for node in range(model._n):
                if node not in visited:
                    component = set()
                    stack = [node]
                    while stack:
                        cur = stack.pop()
                        if cur not in visited:
                            visited.add(cur)
                            component.add(cur)
                            for neighbor in adj.get(cur, []):
                                if neighbor not in visited:
                                    stack.append(neighbor)
                    if len(component) > 1:
                        components.append(component)
            
            # 添加子回路消除约束
            for comp in components:
                if len(comp) < model._n:  # 排除完整回路
                    # 计算组件内的边数
                    in_edges = gp.quicksum(
                        model._x[i, j] 
                        for i in comp 
                        for j in comp 
                        if i != j
                    )
                    model.cbLazy(in_edges <= len(comp) - 1)
    
    # 设置求解参数
    model.Params.OutputFlag = 1
    model.Params.TimeLimit = 3000
    model.Params.LazyConstraints = 1
    model.optimize(subtour_elimination)
    
    # 处理求解结果
    if model.status == GRB.OPTIMAL:
        # 提取选中的城市
        selected_cities = [i for i in range(n) if y[i].X > 0.5]
        
        # 找出起点
        start = None
        for group_idx in start_groups:
            for i in groups[group_idx]:
                if y[i].X > 0.5:
                    start = i
                    break
            if start is not None:
                break
        
        if start is None:
            print("错误：未找到起点")
            return float('inf'), float('inf'), [], model.Runtime
        
        # 重构路径
        path = reconstruct_path(start, x, n)
        if path is None:
            return float('inf'), float('inf'), [], model.Runtime
        
        # 计算实际距离
        total_dist = 0
        for i in range(len(path)-1):
            total_dist += dist_matrix[path[i]][path[i+1]]
        
        return model.ObjVal, total_dist, path, model.Runtime
    else:
        print(f"求解失败，状态: {model.status}")
        return float('inf'), float('inf'), [], model.Runtime

def reconstruct_path(start, x, n):
    """从决策变量重构路径"""
    # 创建出边映射
    next_node = {}
    for i in range(n):
        for j in range(n):
            if i != j and x[i, j].X > 0.5:
                if i in next_node:
                    # 选择值最大的出边
                    if x[i, j].X > x[i, next_node[i]].X:
                        next_node[i] = j
                else:
                    next_node[i] = j
    
    # 检查起点是否有出边
    if start not in next_node:
        print(f"错误：起点{start}没有出边")
        return None
    
    # 构建路径
    path = [start]
    current = start
    visited = set([start])
    
    # 沿着出边构建路径
    for _ in range(n * 2):  # 防止无限循环
        if current not in next_node:
            break
            
        next_city = next_node[current]
        
        # 检查是否回到起点
        if next_city == start:
            path.append(start)
            return path
            
        # 检查是否已访问
        if next_city in visited:
            # 尝试寻找其他出边
            found = False
            for j in range(n):
                if j != current and x[current, j].X > 0.5 and j not in visited:
                    next_node[current] = j
                    next_city = j
                    found = True
                    break
            if not found:
                break
        
        path.append(next_city)
        visited.add(next_city)
        current = next_city
    
    # 尝试闭合回路
    if path[-1] != start and x[path[-1], start].X > 0.5:
        path.append(start)
        return path
    
    print("警告：无法构建完整路径")
    return None

def main():
    # 读取数据
    dist_matrix, groups = read_file('ESC07.txt')
    
    # 提取顺序约束并预处理距离矩阵
    precedence_edges, group_index, start_groups = extract_precedence_constraints(dist_matrix, groups)
    
    n = len(dist_matrix)
    
    print(f"提取到 {len(precedence_edges)} 个组顺序约束")
    print(f"起点组: {start_groups}")
    
    if not start_groups:
        print("错误：没有可作为起点的组（所有组都有前驱约束）")
        sys.exit(1)
    
    # 求解模型
    print("\n开始求解GTSP问题...")
    start_time = time.time()
    obj, dist, path, runtime = solve_gtsp(dist_matrix, groups, precedence_edges, group_index, start_groups)
    
    # 输出结果
    if obj < float('inf'):
        print("\n===== 最优解 =====")
        print(f"目标值: {obj:.2f}")
        print(f"路径: {[p+1 for p in path]}")
        total_dist = sum(dist_matrix[path[i]][path[i+1]] for i in range(len(path)-1))
        print(f"总距离: {total_dist:.2f}")
        print(f"求解时间: {runtime:.2f}s")
    else:
        print("未找到可行解")
    
    print(f"总运行时间: {time.time()-start_time:.2f}s")

if __name__ == '__main__':
    main()