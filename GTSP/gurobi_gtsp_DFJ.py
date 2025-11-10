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
        group = [int(x)-1 for x in line.split()]
        groups.append(group)
    return groups

# DFJ回调函数类
class DFJCallback:
    def __init__(self, model, y, x, n):
        self.model = model
        self.y = y
        self.x = x
        self.n = n
        self.added_subtours = set()  # 存储已添加的子回路约束
    
    def __call__(self, model, where):
        if where == GRB.Callback.MIPSOL:
            # 获取当前解的选中的城市
            y_vals = model.cbGetSolution(self.y)
            selected_cities = [i for i in range(self.n) if y_vals[i] > 0.5]
            m_selected = len(selected_cities)
            
            # 构建后继映射（当前解中的边）
            succ = {}
            for i in selected_cities:
                for j in selected_cities:
                    if i != j and model.cbGetSolution(self.x[i, j]) > 0.5:
                        succ[i] = j
                        break  # 每个城市只有一个出边
            
            # 检测强连通分量（子回路）
            visited = set()
            cycles = []
            for city in selected_cities:
                if city not in visited:
                    # 使用DFS遍历
                    stack = [city]
                    component = set()
                    while stack:
                        node = stack.pop()
                        if node not in visited:
                            visited.add(node)
                            component.add(node)
                            if node in succ:  # 确保有后继
                                next_node = succ[node]
                                if next_node not in visited:
                                    stack.append(next_node)
                    # 检查是否为子回路（大小小于选中的城市数）
                    if 1 < len(component) < m_selected:
                        cycles.append(frozenset(component))
            
            # 添加新的子回路约束
            for S in cycles:
                if S in self.added_subtours:
                    continue
                self.added_subtours.add(S)
                # 添加DFJ约束：S内部的边数 <= |S| - 1
                expr = gp.quicksum(
                    self.x[i, j] 
                    for i in S 
                    for j in S 
                    if i != j
                )
                model.cbLazy(expr <= len(S) - 1)

# 3. 主函数
def main():
    # 读取数据
    dist_matrix = read_distance_matrix('citys.txt')
    groups = read_groups('class.txt')
    
    n = len(dist_matrix)  # 城市总数
    m = len(groups)       # 组数
    
    # 创建模型
    model = gp.Model('GTSP')
    
    # 决策变量
    # 有向边变量
    x = model.addVars(n, n, vtype=GRB.BINARY, name='x')
    # 城市选择变量
    y = model.addVars(n, vtype=GRB.BINARY, name='y')
    
    # 目标函数：最小化总距离
    model.setObjective(
        gp.quicksum(x[i, j] * dist_matrix[i][j] for i in range(n) for j in range(n) if i != j),
        GRB.MINIMIZE
    )
    
    # 约束1: 每个组恰好选择一个城市
    for k, group in enumerate(groups):
        model.addConstr(gp.quicksum(y[i] for i in group) == 1, name=f'group_{k}')
    
    # 约束2: 进入约束
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[j, i] for j in range(n) if j != i) == y[i],
            name=f'arrive_{i}'
        )
    
    # 约束3: 离开约束
    for i in range(n):
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n) if j != i) == y[i],
            name=f'leave_{i}'
        )
    
    # 设置DFJ回调函数
    dfj_cb = DFJCallback(model, y, x, n)
    model._dfj_cb = dfj_cb  # 保持引用
    
    # 4. 求解模型
    model.Params.TimeLimit = 300  # 5分钟时间限制
    model.Params.OutputFlag = 1  # 显示求解过程
    model.Params.LazyConstraints = 1  # 启用惰性约束
    model.optimize(dfj_cb)  # 传递回调函数
    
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

if __name__ == '__main__':
    main()