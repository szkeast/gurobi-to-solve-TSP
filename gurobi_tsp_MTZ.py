import gurobipy as gp
from collections import namedtuple
import math
from itertools import permutations
from gurobipy import GRB
import matplotlib.pyplot as plt

# 1. 数据准备
Point = namedtuple('Point', ['index', 'x', 'y'])

def read(path):
    with open(path, 'r') as file:
        data = file.read()
    lines = data.split('\n')
    node_count = int(lines[0])
    points_list = []
    for i in range(1, node_count + 1):
        line = lines[i]
        part = line.split()
        # 将索引调整为从0开始
        points_list.append(Point(int(part[0])-1, float(part[1]), float(part[2])))
    return node_count, points_list

def distance(point1, point2):
    diff_x = point1.x - point2.x
    diff_y = point1.y - point2.y
    return math.sqrt(diff_x**2 + diff_y**2)

# 读取数据
number, points = read('Berlin52.txt')

# 创建距离矩阵
dist_matrix = [[0]*number for _ in range(number)]
for i in range(number):
    for j in range(number):
        if i != j:
            dist_matrix[i][j] = distance(points[i], points[j])

# 2. MTZ建模
model = gp.Model('TSP_MTZ')

# 决策变量 - 有向边
x = model.addVars(number, number, vtype=GRB.BINARY, name='x')
# 辅助变量 - 节点访问顺序
u = model.addVars(number, vtype=GRB.CONTINUOUS, name='u')

# 目标函数：最小化总距离
model.setObjective(gp.quicksum(x[i, j] * dist_matrix[i][j] 
                          for i in range(number) for j in range(number) if i != j), 
                  GRB.MINIMIZE)

# 约束1: 每个城市只能离开一次
model.addConstrs((gp.quicksum(x[i, j] for j in range(number) if i != j) == 1 
                 for i in range(number)), name='leave_once')

# 约束2: 每个城市只能到达一次
model.addConstrs((gp.quicksum(x[i, j] for i in range(number) if i != j) == 1 
                 for j in range(number)), name='arrive_once')

# 约束3: 起点为0号城市
model.addConstr(u[0] == 0, name='start_point')

# 约束4: 访问顺序约束
for i in range(1, number):
    model.addConstr(u[i] >= 1, name=f'u_min_{i}')
    model.addConstr(u[i] <= number - 1, name=f'u_max_{i}')

# 约束5: MTZ子环消除约束
for i in range(1, number):
    for j in range(1, number):
        if i != j:
            model.addConstr(u[i] - u[j] + number * x[i, j] <= number - 1, 
                           name=f'MTZ_{i}_{j}')

# 3. 求解模型
model.Params.TimeLimit = 300  # 5分钟时间限制
model.Params.OutputFlag = 1  # 显示求解过程
model.optimize()

# 4. 结果提取与验证
if model.status == GRB.OPTIMAL:
    print(f"找到最优解！目标值: {model.objVal:.2f}")
    
    # 提取选择的边
    selected_edges = []
    for i in range(number):
        for j in range(number):
            if i != j and x[i, j].X > 0.5:
                selected_edges.append((i, j))
    
    # 重建路径
    current = 0
    path = [0]
    visited = set([0])
    
    while len(path) < number:
        for j in range(number):
            if j not in visited and x[current, j].X > 0.5:
                path.append(j)
                visited.add(j)
                current = j
                break
    
    # 确保路径是完整的环路
    if x[path[-1], 0].X > 0.5:
        path.append(0)
        print("路径是完整的环路")
    else:
        print("警告：路径不是完整环路")
    
    print("访问顺序:", path)
    
    # 计算总距离并验证
    total_dist = 0
    for k in range(len(path)-1):
        i, j = path[k], path[k+1]
        total_dist += dist_matrix[i][j]
    
    print(f"计算的总距离: {total_dist:.2f}, 模型目标值: {model.objVal:.2f}")
    
    # 5. 可视化
    plt.figure(figsize=(12, 8))
    
    # 绘制所有城市
    plt.scatter([p.x for p in points], [p.y for p in points], c='blue', s=50)
    
    # 标注城市编号
    for i, p in enumerate(points):
        plt.text(p.x, p.y, str(i+1), fontsize=8, ha='center', va='bottom')
    
    # 绘制路径
    for i, j in selected_edges:
        plt.plot([points[i].x, points[j].x], 
                 [points[i].y, points[j].y], 
                 'r-', alpha=0.6, linewidth=1)
    
    # 绘制起点和终点
    plt.scatter(points[0].x, points[0].y, c='green', s=100, marker='*', label='start/final')
    
    # 添加路径箭头
    for i in range(len(path)-1):
        start = points[path[i]]
        end = points[path[i+1]]
        plt.arrow(start.x, start.y, end.x - start.x, end.y - start.y, 
                  head_width=0.5, head_length=0.7, fc='red', ec='red', 
                  length_includes_head=True, alpha=0.7)
    
    plt.title(f'Berlin52 TSP_MTZ\ntotal distance: {model.objVal:.2f}', fontsize=14)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('tsp_mtz_solution.png', dpi=300)
    plt.show()
    
else:
    print("未找到最优解")
    if model.status == GRB.TIME_LIMIT:
        print("达到时间限制，当前可行解值:", model.objVal)