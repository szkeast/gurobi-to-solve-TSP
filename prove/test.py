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

# 3. 主函数
def main():
    # 读取数据
    dist_matrix = read_distance_matrix('citys.txt')
    groups = read_groups('class.txt')
    
    n = len(dist_matrix)  # 城市总数
    m = len(groups)       # 组数
    while True:
        user_input = input("输入两个城市ID（空格分隔）或输入q退出: ")
        if user_input.lower() == 'q':
            break  # 退出循环
        
        try:
            a, b = map(int, user_input.split())
            print(dist_matrix[a-1][b-1])
        except (ValueError, IndexError):
            print("输入无效！请重新输入两个整数（如'1 2'）")

if __name__ == '__main__':
    main()
    