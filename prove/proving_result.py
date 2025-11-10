import re


def read_matrix(txt_path):
    with open(txt_path, encoding='utf-8') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.strip() == 'EDGE_WEIGHT_SECTION':
            start = i + 1
            break
    matrix = []
    for line in lines[start:]:
        if line.strip().startswith('NODE_GROUP_SECTION'):
            break
        nums = re.findall(r'-?\d+\.\d+|-?\d+', line)
        if nums:
            matrix.append([float(x) for x in nums])
    return matrix

def read_path(result_path):
    with open(result_path, encoding='utf-8') as f:
        text = f.read()
    #match = re.search(r'Path from best solution: \[(.*?)\]', text)
    match = re.search(r'Path: \[(.*?)\]', text)
    if match:
        path = [int(x.strip()) for x in match.group(1).split(',')]
        return path
    else:
        raise ValueError('路径未找到')

def main():
    matrix = read_matrix('ESC07.txt')
    #path = read_path('ESC07_result.txt')
    path = [12, 2, 33, 1, 38, 6, 19, 25, 12]
    total = 0
    print('路径步骤及长度:')
    for i in range(len(path)-1):
        from_node = path[i] - 1
        to_node = path[i+1] - 1
        step_len = matrix[from_node][to_node]
        print(f'{path[i]} -> {path[i+1]}: {step_len:.4f}')
        total += step_len
    print(f'路径长度总和: {total:.4f}')

if __name__ == '__main__':
    main()