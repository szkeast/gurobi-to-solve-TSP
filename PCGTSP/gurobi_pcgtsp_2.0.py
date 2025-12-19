import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time  # 添加时间模块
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
        group = [int(x) - 1 for x in line.split() if x != '-1']  # Convert to 0-based
        if group:  # Skip empty groups
            groups.append(group)
    return groups

def read_file(path):
    with open(path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip() != '']
    
    dimension = 0
    groups_count = 0
    edge_weight_section_index = -1
    node_group_section_index = -1
    start_group_id = None
    
    # Parse header information
    for i, line in enumerate(lines):
        if line.startswith("DIMENSION:"):
            dimension = int(line.split(':')[1])
        elif line.startswith("GROUPS:"):
            groups_count = int(line.split(':')[1])
        elif line == "EDGE_WEIGHT_SECTION":
            edge_weight_section_index = i
        elif line == "NODE_GROUP_SECTION":
            node_group_section_index = i
        elif line == "START_GROUP_SECTION":
            if i + 1 < len(lines):
                start_group_id = int(lines[i+1].split()[0])
    
    if dimension == 0 or groups_count == 0:
        raise ValueError("Invalid file format")
    
    # Read distance matrix
    dist_matrix = []
    start_line = edge_weight_section_index + 1
    for i in range(start_line, start_line + dimension):
        row = [float(x) for x in lines[i].split()]
        dist_matrix.append(row)
    
    # Read groups
    groups = []
    current_line = node_group_section_index + 1
    for _ in range(groups_count):
        parts = lines[current_line].split()
        group_nodes = []
        for part in parts[1:]:  # Skip group ID
            if part == '-1':
                break
            group_nodes.append(int(part) - 1)  # Convert to 0-based
        groups.append(group_nodes)
        current_line += 1
    
    return dist_matrix, groups, start_group_id

def extract_precedence_constraints(dist_matrix, groups):
    n = len(dist_matrix)
    m_val = len(groups)
    
    # Create group index mapping
    group_index = [-1] * n
    for k, group in enumerate(groups):
        for i in group:
            if i < n:  # Ensure index is within bounds
                group_index[i] = k
    
    # Collect direct precedence constraints
    precedence_pairs = set()
    for i in range(n):
        for j in range(n):
            if dist_matrix[i][j] == -1 and group_index[i] != group_index[j] and group_index[i] != -1 and group_index[j] != -1:
                precedence_pairs.add((group_index[i], group_index[j]))
    
    # Compute transitive closure
    adj_matrix = [[False] * m_val for _ in range(m_val)]
    for (k1, k2) in precedence_pairs:
        adj_matrix[k1][k2] = True
    
    # Warshall algorithm for transitive closure
    for k in range(m_val):
        for i in range(m_val):
            for j in range(m_val):
                if adj_matrix[i][k] and adj_matrix[k][j]:
                    adj_matrix[i][j] = True
    
    # Collect all transitive constraints
    transitive_edges = set()
    for i in range(m_val):
        for j in range(m_val):
            if i != j and adj_matrix[i][j]:
                transitive_edges.add((i, j))
    
    # Replace -1 with a large number
    for i in range(n):
        for j in range(n):
            if dist_matrix[i][j] == -1:
                dist_matrix[i][j] = 1e9
    
    # 添加详细输出
    print(f"找到 {len(precedence_pairs)} 个直接优先关系")
    print(f"传递闭包得到 {len(transitive_edges)} 个优先关系")
    
    # 检查是否存在循环
    for i in range(m_val):
        if adj_matrix[i][i]:
            print(f"警告: 组 {i} 存在自循环（可能表示冲突约束）")

    return transitive_edges, group_index

def main():
    # Read data (instance name can be provided as first command-line arg)
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = 'rbg378a'  # default instance prefix
    form_path = f"PCGTSP-instances/{path}.pcgtsp"
    dist_matrix, groups, start_group_id = read_file(form_path)

    # Optional: second command-line arg can specify number of threads for Gurobi
    threads_arg = None
    if len(sys.argv) > 2:
        try:
            threads_arg = int(sys.argv[2])
        except Exception:
            threads_arg = None
    
    result_path = f"PCGTSP-results/{path}_result.txt"
    
    # 记录开始时间
    start_time = time.time()
    
    # Extract precedence constraints and preprocess distance matrix
    precedence_edges, group_index = extract_precedence_constraints(dist_matrix, groups)
    
    n = len(dist_matrix)  # Total number of cities
    m = len(groups)       # Number of groups
    
    # Create model
    model = gp.Model('PCGTSP')

    # 如果命令行传入线程数，在这里设置（每个进程的Threads）
    if threads_arg is not None:
        try:
            model.Params.Threads = int(threads_arg)
        except Exception:
            pass
    
    # Decision variables
    # Directed edge variables
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    # City selection variables
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    # Visit order variables
    u = model.addVars(n, vtype=GRB.CONTINUOUS, name='u')
    
    # Objective function: minimize total distance
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] for i in range(n) for j in range(n) if i != j),
        GRB.MINIMIZE
    )
    
    # Constraint 1: Each group selects exactly one city
    for k, group in enumerate(groups):
        model.addConstr(gp.quicksum(y[i] for i in group) == 1, name=f'group_{k}')
    
    # Constraint 2: Entering constraint (each selected city has exactly one incoming edge)
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f'arrive_{i}'
        )
    
    # Constraint 3: Leaving constraint (each selected city has exactly one outgoing edge)
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f'leave_{i}'
        )
    
    # Constraint 4: MTZ subtour elimination constraints
    for i in range(n):
        for j in range(1, n):  # j starts from 1 to avoid i=0,j=0
            if i != j:
                model.addConstr(
                    u[i] - u[j] + m * x[i, j] <= m - 1,
                    name=f'MTZ_{i}_{j}'
                )
    
    # Constraint 5: Ensure starting group is the first node
    if start_group_id is not None:
        start_group_idx = start_group_id - 1  # Convert to 0-based index
        if start_group_idx < len(groups):
            start_group = groups[start_group_idx]
            # Constraint: u[i] = 0 for the selected node in the start group
            for i in start_group:
                model.addConstr(u[i] <= (m - 1) * (1 - y[i]), name=f'start_u_{i}')
                model.addConstr(u[i] >= 0, name=f'start_lb_{i}')
    
    # Constraint 6: u variable bounds
    for i in range(n):
        model.addConstr(u[i] >= 0, name=f'u_min_{i}')
        model.addConstr(u[i] <= m - 1, name=f'u_max_{i}')  # m-1 since there are m nodes

    # Constraint 7: group precedence
    M = m * 2  # Big M value
    # Group sequence constraints
    for (k1, k2) in precedence_edges:
        for i in groups[k1]:  
            for j in groups[k2]: 
                model.addConstr(
                    u[j] <= u[i] - 1 + M * (2 - y[i] - y[j]),
                    name=f'group_order_{k1}_{k2}_{i}_{j}'
                )
            
    # Solve the model
    model.Params.TimeLimit = 14400
    model.Params.OutputFlag = 1  # Show solving process

    # 辅助：同时打印并将回调消息追加到结果文件
    def log_and_save(msg):
        try:
            print(msg)
        except Exception:
            pass
        try:
            with open(result_path, 'a', encoding='utf-8') as rf:
                rf.write(msg + '\n')
        except Exception:
            pass

    # 回调：打印优化过程（节流为每 5 秒打印一次），以及新可行解时立刻打印
    def progress_callback(model_cb, where):
        try:
            if where == gp.GRB.Callback.MIP:
                # 某些 Gurobi 版本可能没有部分回调常量，使用 hasattr 安全读取并在必要时计算 gap
                nodecnt = model_cb.cbGet(gp.GRB.Callback.MIP_NODCNT) if hasattr(gp.GRB.Callback, 'MIP_NODCNT') else 0
                objbst = model_cb.cbGet(gp.GRB.Callback.MIP_OBJBST) if hasattr(gp.GRB.Callback, 'MIP_OBJBST') else float('nan')
                objbnd = model_cb.cbGet(gp.GRB.Callback.MIP_OBJBND) if hasattr(gp.GRB.Callback, 'MIP_OBJBND') else float('nan')

                # gap 可能不存在，若不存在则尝试根据 objbst 和 objbnd 计算
                if hasattr(gp.GRB.Callback, 'MIP_GAP'):
                    try:
                        gap = model_cb.cbGet(gp.GRB.Callback.MIP_GAP)
                    except Exception:
                        gap = float('nan')
                else:
                    try:
                        if (not np.isnan(objbst)) and (not np.isnan(objbnd)) and (not np.isinf(objbst)) and (not np.isinf(objbnd)) and abs(objbst) > 1e-12:
                            gap = abs(objbst - objbnd) / abs(objbst)
                        else:
                            gap = float('nan')
                    except Exception:
                        gap = float('nan')

                # 兼容不同名称的解计数常量（MIP_SOL_CNT / MIP_SOLCNT）
                if hasattr(gp.GRB.Callback, 'MIP_SOL_CNT'):
                    solcnt = model_cb.cbGet(gp.GRB.Callback.MIP_SOL_CNT)
                elif hasattr(gp.GRB.Callback, 'MIP_SOLCNT'):
                    solcnt = model_cb.cbGet(gp.GRB.Callback.MIP_SOLCNT)
                else:
                    solcnt = 0

                runtime_cb = model_cb.cbGet(gp.GRB.Callback.RUNTIME) if hasattr(gp.GRB.Callback, 'RUNTIME') else 0.0

                last = getattr(model_cb, '_last_cb_print', 0.0)
                # 每隔 5 秒打印一次整体状态，避免过于冗余
                if runtime_cb - last >= 5.0:
                    model_cb._last_cb_print = runtime_cb
                    # 用 safe 格式化避免 NaN 导致异常
                    best_str = f"{objbst:.2f}" if (not np.isnan(objbst) and not np.isinf(objbst)) else "NaN"
                    bound_str = f"{objbnd:.2f}" if (not np.isnan(objbnd) and not np.isinf(objbnd)) else "NaN"
                    gap_str = f"{gap:.6f}" if (not np.isnan(gap) and not np.isinf(gap)) else "NaN"
                    # 保存最近一次进度到模型属性，便于求解结束后使用
                    try:
                        model_cb._last_progress = {
                            'time': runtime_cb,
                            'nodes': int(nodecnt),
                            'best': objbst,
                            'bound': objbnd,
                            'gap': gap,
                            'solutions': int(solcnt)
                        }
                    except Exception:
                        pass
                    log_and_save(f"[{runtime_cb:.1f}s] Nodes: {int(nodecnt)}, Best: {best_str}, Bound: {bound_str}, Gap: {gap_str}, Solutions: {int(solcnt)}")

            elif where == gp.GRB.Callback.MIPSOL:
                # 当找到新可行解时，立即输出该可行解的目标值和时间
                try:
                    obj = model_cb.cbGet(gp.GRB.Callback.MIPSOL_OBJ)
                except Exception:
                    obj = float('nan')
                runtime_cb = model_cb.cbGet(gp.GRB.Callback.RUNTIME) if hasattr(gp.GRB.Callback, 'RUNTIME') else 0.0
                nodecnt = model_cb.cbGet(gp.GRB.Callback.MIP_NODCNT) if hasattr(gp.GRB.Callback, 'MIP_NODCNT') else 0
                if hasattr(gp.GRB.Callback, 'MIP_SOL_CNT'):
                    solcnt = model_cb.cbGet(gp.GRB.Callback.MIP_SOL_CNT)
                elif hasattr(gp.GRB.Callback, 'MIP_SOLCNT'):
                    solcnt = model_cb.cbGet(gp.GRB.Callback.MIP_SOLCNT)
                else:
                    solcnt = 0
                obj_str = f"{obj:.2f}" if (not np.isnan(obj) and not np.isinf(obj)) else "NaN"
                try:
                    # 当发现新可行解时，也把最新信息保存下来
                    model_cb._last_progress = {
                        'time': runtime_cb,
                        'nodes': int(nodecnt),
                        'best': obj,
                        'bound': None,
                        'gap': None,
                        'solutions': int(solcnt)
                    }
                except Exception:
                    pass
                log_and_save(f"New incumbent: {obj_str} at {runtime_cb:.1f}s (Nodes: {int(nodecnt)}, Solutions: {int(solcnt)})")
        except gp.GurobiError:
            # 回调中容错：不要让回调异常中断求解
            pass

    # 确保模型统计为最新，然后打印基本信息
    try:
        model.update()
        log_and_save(f"Starting optimization: groups={m}, cities={n}, vars={model.NumVars}, constrs={model.NumConstrs}")
    except Exception:
        pass

    # 初始化回调相关属性并启动优化（使用回调以获取更细粒度过程输出）
    model._last_cb_print = 0.0
    model.optimize(progress_callback)
    
    # 记录结束时间
    end_time = time.time()
    runtime = end_time - start_time
    
    # 准备存储结果
    result_content = ""
    
    # Extract and validate results
    if model.status == GRB.OPTIMAL:
        result_content += f"Optimal solution found! Objective value: {model.objVal:.2f}\n"
        
        # Extract selected cities
        selected_cities = []
        for i in range(n):
            if y[i].X > 0.5:
                selected_cities.append(i)
        result_content += f"Selected cities: {selected_cities}\n"
        
        # Reconstruct path
        # Find starting city (from start group)
        start_city = None
        if start_group_id is not None:
            start_group_idx = start_group_id - 1
            if start_group_idx < len(groups):
                for i in groups[start_group_idx]:
                    if y[i].X > 0.5:
                        start_city = i
                        break
        
        if start_city is None:
            # Fallback: pick the first selected city
            start_city = selected_cities[0]
        
        path = [start_city]
        current = start_city
        visited = set([start_city])
        
        while len(visited) < len(selected_cities):
            for j in selected_cities:
                if j not in visited and x[current, j].X > 0.5:
                    path.append(j)
                    visited.add(j)
                    current = j
                    break
        
        # Add return to start
        path.append(start_city)
        path_1_based = [p + 1 for p in path]  # Convert to 1-based
        result_content += f"Path: {path_1_based}\n"
        
        # Calculate total distance for verification
        total_dist = 0
        for k in range(len(path) - 1):
            i, j = path[k], path[k+1]
            total_dist += dist_matrix[i][j]
        
        result_content += f"Calculated distance: {total_dist:.2f}, Model objective: {model.objVal:.2f}\n"
        if abs(total_dist - model.objVal) < 1e-5:
            result_content += "Verification: PASSED\n"
        else:
            result_content += "Verification: FAILED\n"
    
    else:
        result_content += "Optimal solution not found\n"
        if model.status == GRB.TIME_LIMIT:
            result_content += f"Time limit reached, best solution: {model.objVal:.2f}\n"
        if model.SolCount > 0:
            result_content += f"Best feasible solution: {model.objVal:.2f}\n"
            
            # Extract selected cities
            selected_cities = [i for i in range(n) if y[i].X > 0.5]
            result_content += f"Selected cities: {selected_cities}\n"
            
            # 添加路径重建逻辑
            try:
                # Find starting city (from start group)
                start_city = None
                if start_group_id is not None:
                    start_group_idx = start_group_id - 1
                    if start_group_idx < len(groups):
                        for i in groups[start_group_idx]:
                            if y[i].X > 0.5:
                                start_city = i
                                break
                
                if start_city is None:
                    # Fallback: pick the first selected city
                    start_city = selected_cities[0]
                
                # Reconstruct path from solution
                path = [start_city]
                current = start_city
                visited = set([start_city])
                
                while len(visited) < len(selected_cities):
                    found_next = False
                    for j in selected_cities:
                        if j not in visited and x[current, j].X > 0.5:
                            path.append(j)
                            visited.add(j)
                            current = j
                            found_next = True
                            break
                    
                    # 如果找不到下一个节点，使用备选方法
                    if not found_next:
                        # 找到所有未访问节点中x[current, j]值最大的
                        max_val = -1
                        next_city = -1
                        for j in selected_cities:
                            if j not in visited and x[current, j].X > max_val:
                                max_val = x[current, j].X
                                next_city = j
                        if next_city != -1:
                            path.append(next_city)
                            visited.add(next_city)
                            current = next_city
                        else:
                            break
                
                # Add return to start if possible
                if len(path) == len(selected_cities) and x[current, start_city].X > 0.1:
                    path.append(start_city)
                
                path_1_based = [p + 1 for p in path]  # Convert to 1-based
                result_content += f"Path from best solution: {path_1_based}\n"
                
                # Calculate total distance for verification
                total_dist = 0
                for k in range(len(path) - 1):
                    i, j = path[k], path[k+1]
                    total_dist += dist_matrix[i][j]
                
                result_content += f"Calculated distance: {total_dist:.2f}, Model objective: {model.objVal:.2f}\n"
                
            except Exception as e:
                result_content += f"Warning: Could not reconstruct complete path: {str(e)}\n"
                # 即使路径重建失败，仍然输出选中的城市
        else:
            result_content += f"No feasible solution!\n"
    
    # 添加运行时间信息
    result_content += f"Runtime: {runtime:.2f} seconds\n"

    # 如果回调保存了最后一次进度信息，则把它包含到最终输出中
    last_prog = getattr(model, '_last_progress', None)
    if last_prog is not None:
        try:
            best = last_prog.get('best', None)
            bound = last_prog.get('bound', None)
            gap = last_prog.get('gap', None)
            nodes = last_prog.get('nodes', None)
            sols = last_prog.get('solutions', None)
            trec = last_prog.get('time', None)

            result_content += "\nLast callback progress:\n"
            if best is not None and not (isinstance(best, float) and np.isnan(best)):
                result_content += f"  Best (incumbent): {best:.6f}\n"
            else:
                result_content += f"  Best (incumbent): NaN\n"
            if bound is not None and not (isinstance(bound, float) and np.isnan(bound)):
                result_content += f"  Bound: {bound:.6f}\n"
            else:
                result_content += f"  Bound: NaN\n"
            if gap is not None and not (isinstance(gap, float) and np.isnan(gap)):
                result_content += f"  Gap: {gap:.6f}\n"
            else:
                result_content += f"  Gap: NaN\n"
            result_content += f"  Nodes: {nodes}\n"
            result_content += f"  Solutions found: {sols}\n"
            result_content += f"  Progress recorded at: {trec} seconds\n"
        except Exception:
            pass

    # 打印结果到控制台
    print(result_content)

    # 将结果追加写入文件（保留回调期间已追加的日志）
    with open(result_path, 'a', encoding='utf-8') as f:
        f.write('\n' + result_content)
    print(f"Results saved to: {result_path}")

if __name__ == '__main__':
    main()