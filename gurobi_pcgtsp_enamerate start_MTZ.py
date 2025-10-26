import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
import sys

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

def read_groups(path):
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

def solve_gtsp_for_start(start, dist_matrix, groups, precedence_edges, group_index):
    n = len(dist_matrix)
    m_val = len(groups)
    
    model = gp.Model(f'GTSP_Start_{start}')
    
    # 决策变量
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    u = model.addVars(n, vtype=GRB.CONTINUOUS, name='u')
    
    # 目标函数
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] 
                    for i in range(n) for j in range(n) if i != j),
        GRB.MINIMIZE
    )
    
    # 固定起点
    model.addConstr(y[start] == 1)
    model.addConstr(u[start] == 0)
    model.addConstr(gp.quicksum(x[start, j] for j in range(n) if j != start) == 1)

    # 起点组只能选起点
    start_group_idx = group_index[start]
    for i in groups[start_group_idx]:
        if i != start:
            model.addConstr(y[i] == 0, name=f'group_{start_group_idx}_exclude_{i}')
    
    # 其他组选一个城市
    for k, group in enumerate(groups):
        if k != start_group_idx:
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
    
    # 起点出边约束
    model.addConstr(
        gp.quicksum(x[start, j] for j in range(n) if j != start) == 1,
        name='start_leave'
    )
    
    # 改进的MTZ约束
    model.addConstr(u[start] == 0, name='u_start')
    for i in range(n):
        if i != start:
            model.addConstr(u[i] >= 1, name=f'u_min_{i}')
            model.addConstr(u[i] <= m_val - 1, name=f'u_max_{i}')  # 使用n而不是m_val

    # 全局MTZ约束（包括起点）
    for i in range(n):
        for j in range(n):
            if i != j and j != start:  # 排除回到起点的边
                model.addConstr(
                    u[i] - u[j] + 1 <= (n - 1) * (1 - x[i, j]),
                    name=f'MTZ_{i}_{j}'
                )
    
    # 起点出边特殊处理
    for j in range(n):
        if j != start:
            model.addConstr(
                u[j] >= 1 - m_val * (1 - x[start, j]),
                name=f'start_to_{j}'
            )
    
    # 添加组顺序约束
    M = m_val * 2  # 大M值
    # 添加组顺序变量
    z = model.addVars(m_val, m_val, vtype=GRB.BINARY, name="z")

    # 组间顺序约束
    for (k1, k2) in precedence_edges:
        model.addConstr(z[k1, k2] == 1)
        
    # 组内约束
    for k in range(m_val):
        model.addConstr(gp.quicksum(y[i] for i in groups[k]) == 1)

    # 组间顺序关系
    for k1 in range(m_val):
        for k2 in range(m_val):
            if k1 != k2:
                model.addConstr(
                    gp.quicksum(u[i] for i in groups[k1]) <= 
                    gp.quicksum(u[j] for j in groups[k2]) - 1 + 
                    M * (1 - z[k1, k2])
                )
    
    # 求解模型
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = 30
    model.optimize()
    
    # ===== 添加状态调试信息 =====
    status_dict = {
        GRB.LOADED: "LOADED",
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.CUTOFF: "CUTOFF",
        GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
        GRB.NODE_LIMIT: "NODE_LIMIT",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.INPROGRESS: "INPROGRESS",
        GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT"
    }
    
    status_name = status_dict.get(model.status, f"UNKNOWN ({model.status})")
    print(f"    求解状态: {status_name}, 存储解数量: {model.SolCount}")
    
    # 处理不可行情况
    if model.status == GRB.INFEASIBLE:
        model.computeIIS()
        model.write(f"infeasible_{start}.ilp")
        print(f"    模型不可行! 已保存IIS到 infeasible_{start}.ilp")
        
        # 分析关键约束违反情况
        print("    === 约束违反分析 ===")
        for c in model.getConstrs():
            if c.IISConstr:
                print(f"    违反约束: {c.ConstrName}")
        return float('inf'), float('inf'), [], model.Runtime
    
    elif model.status == GRB.OPTIMAL:
        # 确保所有变量值都是整数
        for v in model.getVars():
            if v.VType == GRB.BINARY and abs(v.X - round(v.X)) > 0.5:
                v.X = round(v.X)
        
        selected_cities = [i for i in range(n) if y[i].X > 0.5]
        
        # ===== 修改路径重构逻辑 =====
        # 创建出边映射（每个节点只有一个出边）
        next_node = {}
        for i in range(n):
            for j in range(n):
                if i != j and x[i, j].X > 0.5:
                    if i in next_node:
                        print(f"警告：节点{i}有多个出边: {next_node[i]}和{j}")
                    next_node[i] = j
        
        # 检查起点是否有出边
        if start not in next_node:
            print(f"错误：起点{start}没有出边")
            return float('inf'), float('inf'), [], model.Runtime
        
        # 构建路径
        path = [start]
        current = start
        visited = set([start])
        
        # 沿着出边构建路径（使用固定的出边映射）
        while len(visited) < len(selected_cities):
            if current not in next_node:
                print(f"错误：节点{current}没有出边")
                return float('inf'), float('inf'), [], model.Runtime
            
            next_candidate = next_node[current]
            
            if next_candidate in visited:
                # 检查是否形成了子环
                print(f"警告：节点{next_candidate}已访问，可能形成子环")
                break
                
            path.append(next_candidate)
            visited.add(next_candidate)
            current = next_candidate
        
        # 修改这里：修复类型错误
        if current in next_node and next_node[current] == start:
            path.append(start)
        else:
            # 尝试找到回到起点的路径
            found_return = False
            for j in range(n):
                if j != current and x[current, j].X > 0.5 and j == start:
                    path.append(start)
                    found_return = True
                    break
            
            if not found_return:
                print(f"警告：无法从节点{current}返回起点")
                return float('inf'), float('inf'), [], model.Runtime
        
        # 计算实际距离
        total_dist = 0
        for i in range(len(path)-1):
            total_dist += dist_matrix[path[i]][path[i+1]]
        
        # 验证路径是否包含所有选中的城市
        missing_cities = set(selected_cities) - set(path)
        if missing_cities:
            print(f"警告：路径缺少节点: {missing_cities}")
        
        return model.ObjVal, total_dist, path, model.Runtime

    # 处理有可行解但未达到最优的情况
    elif model.SolCount > 0:
        print(f"    找到可行解! 目标值: {model.ObjVal:.2f}")
        
        # 检查选中的城市
        selected_cities = [i for i in range(n) if y[i].X > 0.5]
        print(f"    选中城市: {[s+1 for s in selected_cities]}")
        print(f"    每组选中数量: {[sum(y[i].X > 0.5 for i in g) for g in groups]}")
        
        # 检查顺序约束
        u_values = [u[i].X for i in range(n)]
        print(f"    u值范围: min={min(u_values):.2f}, max={max(u_values):.2f}")
        
        # 检查组顺序约束
        for (k1, k2) in precedence_edges:
            for i in groups[k1]:
                for j in groups[k2]:
                    if y[i].X > 0.5 and y[j].X > 0.5:
                        if u[i].X > u[j].X - 1 + 1e-5:  # 允许小误差
                            print(f"    违反顺序约束! 组{k1}节点{i+1}(u={u[i].X}) -> 组{k2}节点{j+1}(u={u[j].X})")
        
        # 确保所有变量值都是整数
        for v in model.getVars():
            if v.VType == GRB.BINARY and abs(v.X - round(v.X)) > 0.5:
                v.X = round(v.X)
        
        selected_cities = [i for i in range(n) if y[i].X > 0.5]
        
        # 创建出边映射（每个节点只有一个出边）
        next_node = {}
        for i in range(n):
            for j in range(n):
                if i != j and x[i, j].X > 0.5:
                    if i in next_node:
                        print(f"警告：节点{i}有多个出边: {next_node[i]}和{j}")
                    next_node[i] = j
        
        # 检查起点是否有出边
        if start not in next_node:
            print(f"错误：起点{start}没有出边")
            return float('inf'), float('inf'), [], model.Runtime
        
        # 构建路径
        path = [start]
        current = start
        visited = set([start])
        
        # 沿着出边构建路径（使用固定的出边映射）
        while len(visited) < len(selected_cities):
            if current not in next_node:
                print(f"错误：节点{current}没有出边")
                return float('inf'), float('inf'), [], model.Runtime
            
            next_candidate = next_node[current]
            
            if next_candidate in visited:
                # 检查是否形成了子环
                print(f"警告：节点{next_candidate}已访问，可能形成子环")
                break
                
            path.append(next_candidate)
            visited.add(next_candidate)
            current = next_candidate
        
        # 修改这里：修复类型错误
        if current in next_node and next_node[current] == start:
            path.append(start)
        else:
            # 尝试找到回到起点的路径
            found_return = False
            for j in range(n):
                if j != current and x[current, j].X > 0.5 and j == start:
                    path.append(start)
                    found_return = True
                    break
            
            if not found_return:
                print(f"警告：无法从节点{current}返回起点")
                return float('inf'), float('inf'), [], model.Runtime
        
        # 计算实际距离
        total_dist = 0
        for i in range(len(path)-1):
            total_dist += dist_matrix[path[i]][path[i+1]]
        
        # 验证路径是否包含所有选中的城市
        missing_cities = set(selected_cities) - set(path)
        if missing_cities:
            print(f"警告：路径缺少节点: {missing_cities}")
        
        return model.ObjVal, total_dist, path, model.Runtime
        
    else:
        # 分析为什么没有可行解
        print("    未找到可行解，可能原因:")
        
        # 检查起点约束
        if y[start].X < 0.5:
            print(f"    起点{start+1}未被选中! 违反起点固定约束")
        
        # 检查组选择约束
        for k, group in enumerate(groups):
            group_sum = sum(y[i].X for i in group)
            if abs(group_sum - 1) > 1e-5:
                print(f"    组{k}选择错误: 期望=1, 实际={group_sum:.2f}")
        
        # 检查流量平衡
        for i in range(n):
            in_flow = sum(x[j, i].X for j in range(n) if j != i)
            out_flow = sum(x[i, j].X for j in range(n) if j != i)
            if abs(in_flow - y[i].X) > 1e-5:
                print(f"    节点{i+1}流入不平衡: y={y[i].X}, 流入={in_flow}")
            if abs(out_flow - y[i].X) > 1e-5:
                print(f"    节点{i+1}流出不平衡: y={y[i].X}, 流出={out_flow}")
        
        return float('inf'), float('inf'), [], model.Runtime

def main():
    # 读取数据
    dist_matrix, groups = read_file('ESC12.txt')
    
    # 提取顺序约束并预处理距离矩阵
    precedence_edges, group_index, start_groups = extract_precedence_constraints(dist_matrix, groups)
    
    n = len(dist_matrix)
    
    print(f"提取到 {len(precedence_edges)} 个组顺序约束")
    print(f"起点组: {start_groups}")
    
    if not start_groups:
        print("错误：没有可作为起点的组（所有组都有前驱约束）")
        sys.exit(1)
    
    # 存储结果
    best_obj = float('inf')
    best_path = []
    best_start = None
    results = []
    
    # 枚举所有起点组中的起点
    for group_idx in start_groups:
        print(f"\n处理起点组 {group_idx}，包含 {len(groups[group_idx])} 个城市")
        for start in groups[group_idx]:
            print(f"  求解起点: {start+1}")
            obj, dist, path, runtime = solve_gtsp_for_start(
                start, dist_matrix, groups, precedence_edges, group_index
            )
            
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
            
            print(f"    目标值: {obj:.2f}, 计算距离: {dist:.2f}, 用时: {runtime:.2f}s")
    
    # 输出最佳结果
    if best_obj < float('inf'):
        print("\n===== 所有起点结果 =====")
        for res in results:
            print(f"起点 {res['start']+1}: 目标值={res['objective']:.2f}, 距离={res['distance']:.2f}, 用时={res['runtime']:.2f}s")

        print("\n===== 最佳解 =====")
        print(f"起点: {best_start+1}")
        print(f"目标值: {best_obj:.2f}")
        print(f"路径: {[p+1 for p in best_path]}")
        total_dist = sum(dist_matrix[best_path[i]][best_path[i+1]] for i in range(len(best_path)-1))
        print(f"总距离: {total_dist:.2f}")
    else:
        print("未找到可行解")

if __name__ == '__main__':
    main()