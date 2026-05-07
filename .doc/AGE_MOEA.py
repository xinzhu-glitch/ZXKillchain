import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.variable import Binary
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.util.ref_dirs import get_reference_directions
import warnings
warnings.filterwarnings("ignore")

# ---------- 参数生成 ----------
def generate_parameters(m1, m2, m3, n, seed=42):
    """随机生成装备与目标参数（表1风格）"""
    rng = np.random.default_rng(seed)
    
    # 侦察单元精度 (m1, n)
    po = rng.uniform(0.8, 0.9, size=(m1, n))
    # 指控单元精度 (m2, n)
    pd = rng.uniform(0.8, 0.95, size=(m2, n))
    # 打击单元精度 (m3, n)
    pa = rng.uniform(0.8, 0.95, size=(m3, n))
    
    va = rng.integers(100, 200, size=m3)      # 弹药成本
    vo = rng.integers(400, 600, size=m1)       # 侦察装备成本
    vd = rng.integers(400, 600, size=m2)       # 指控装备成本
    
    ko = np.full(m1, 2)                        # 侦察多目标能力
    kd = np.full(m2, 8)                        # 指控多目标能力
    
    R = rng.integers(0, 2, size=(m1, m2))      # 侦察-指控通信矩阵
    C = rng.integers(0, 2, size=(m2, m3))      # 指控-打击指控矩阵
    
    vj = rng.integers(600, 800, size=n)        # 目标价值
    wo = rng.uniform(0.8, 0.9, size=m1)        # 侦察威胁度
    wd = rng.uniform(0.8, 0.9, size=m2)        # 指控威胁度
    p_req = rng.uniform(0.4, 0.6, size=n)      # 毁伤门限
    
    return po, pd, pa, va, vo, vd, ko, kd, R, C, vj, wo, wd, p_req


# ---------- 优化问题定义 ----------
class KillChainProblem(ElementwiseProblem):
    """
    杀伤链设计多目标优化问题
    变量: 二进制向量，按 Xo (m1*n) , Xd (m2*n), Xa (m3*n) 拼接
    """
    def __init__(self, m1, m2, m3, n, po, pd, pa, va, vo, vd, ko, kd,
                 R, C, vj, wo, wd, p_req):
        # 总变量数
        n_var = (m1 + m2 + m3) * n
        n_comm_constraints = n * (np.count_nonzero(R == 0) + np.count_nonzero(C == 0))
        super().__init__(vars={i: Binary() for i in range(n_var)},
                         n_obj=3,           # 三个目标 (最小化形式)
                         n_eq_constr=2*n,   # 侦察唯一性 + 指控唯一性
                 n_ieq_constr=m1 + m2 + m3 + n + n_comm_constraints
                        )
        self.m1, self.m2, self.m3, self.n = m1, m2, m3, n
        self.po, self.pd, self.pa = po, pd, pa
        self.va, self.vo, self.vd = va, vo, vd
        self.ko, self.kd = ko, kd
        self.R, self.C = R, C
        self.vj, self.wo, self.wd = vj, wo, wd
        self.p_req = p_req

        # 预计算索引切片
        self.idx_o = slice(0, m1*n)
        self.idx_d = slice(m1*n, m1*n + m2*n)
        self.idx_a = slice(m1*n + m2*n, None)

    def _evaluate(self, x, out, *args, **kwargs):
        # 解码矩阵
        Xo = x[self.idx_o].reshape(self.m1, self.n)
        Xd = x[self.idx_d].reshape(self.m2, self.n)
        Xa = x[self.idx_a].reshape(self.m3, self.n)
        
        # ---------- 目标函数 ----------
        # 1. 打击效能（最大化 -> 取负）
        prod_o = np.prod((1 - self.po)**Xo, axis=0)          # 每个目标 ∏(1-po)^xo
        one_minus_prod_o = 1 - prod_o
        prod_d = np.prod(self.pd**Xd, axis=0)                # ∏ pd^xd
        prod_a = np.prod((1 - self.pa)**Xa, axis=0)
        one_minus_prod_a = 1 - prod_a
        p_j = one_minus_prod_o * prod_d * one_minus_prod_a   # 联合毁伤概率
        yE = np.sum(self.vj * p_j)                            # 总打击效能
        # 2. 弹药损耗
        yC = np.sum(self.va[:, np.newaxis] * Xa)
        # 3. 损毁威胁 (侦察 + 指控)
        u_o = (np.sum(Xo, axis=1) >= 1).astype(float)        # 是否使用侦察单元
        yL = np.sum(self.wo * self.vo * u_o) + \
             np.sum(self.wd * self.vd * (np.sum(Xd, axis=1) >= 1).astype(float))
        
        out["F"] = np.array([-yE, yC, yL])
        
        # ---------- 约束 ----------
        G = []       # 不等式约束, 要求 ≤ 0
        H = []       # 等式约束, 要求 = 0
        
        # 1) 侦察能力约束 (m1 个)
        for i in range(self.m1):
            G.append(np.sum(Xo[i, :]) - self.ko[i])
        # 2) 指控能力约束 (m2 个)
        for i in range(self.m2):
            G.append(np.sum(Xd[i, :]) - self.kd[i])
        # 3) 打击能力约束 (每个打击单元最多攻击一个目标) (m3 个)
        for i in range(self.m3):
            G.append(np.sum(Xa[i, :]) - 1.0)
        
        # 4) 侦察唯一性等式 (n 个)
        for j in range(self.n):
            H.append(np.sum(Xo[:, j]) - 1.0)
        # 5) 指控唯一性等式 (n 个)
        for j in range(self.n):
            H.append(np.sum(Xd[:, j]) - 1.0)
        
        # 6) 通信/指控关系约束：当 R=0 或 C=0 时，线性化 x1 + x2 <= 1
        for i in range(self.m1):
            for ip in range(self.m2):
                if self.R[i, ip] == 0:
                    for j in range(self.n):
                        G.append(Xo[i, j] + Xd[ip, j] - 1.0)
        for ip in range(self.m2):
            for ipp in range(self.m3):
                if self.C[ip, ipp] == 0:
                    for j in range(self.n):
                        G.append(Xd[ip, j] + Xa[ipp, j] - 1.0)
        
        # 7) 毁伤门限约束: p_req[j] - p_j <= 0
        for j in range(self.n):
            G.append(self.p_req[j] - p_j[j])
        
        out["G"] = np.array(G)
        out["H"] = np.array(H)


# ---------- 主程序 ----------
if __name__ == "__main__":
    # 参数设置（与论文数值实验一致）
    m1, m2, m3, n = 25, 4, 30, 20
    params = generate_parameters(m1, m2, m3, n, seed=42)
    (po, pd, pa, va, vo, vd, ko, kd, R, C, vj, wo, wd, p_req) = params
    
    # 构建问题
    problem = KillChainProblem(m1, m2, m3, n, po, pd, pa, va, vo, vd, ko, kd,
                              R, C, vj, wo, wd, p_req)
    
    # 配置 NSGA-II 算法（二进制算子）
    algorithm = NSGA2(
        pop_size=300,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True
    )
    
    # 执行优化
    res = minimize(problem,
                   algorithm,
                   ('n_gen', 1200),
                   seed=1,
                   verbose=True)
    
    print(f"找到 {len(res.F)} 个非支配解")
    
    # ---------- 可视化帕累托前沿 ----------
    F = res.F  # 目标值矩阵 [-yE, yC, yL]
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(F[:, 0], F[:, 1], F[:, 2], c='steelblue', marker='o', alpha=0.6)
    ax.set_xlabel('Strike Efficiency (negative)', fontsize=10)
    ax.set_ylabel('Weapon Cost', fontsize=10)
    ax.set_zlabel('Threat of Damage', fontsize=10)
    ax.set_title('Pareto Front (AGE-MOEA / NSGA-II)', fontsize=12)
    plt.show()
    
    # 计算 Hypervolume (参考点取各维最大值+1)
    ref_point = np.max(F, axis=0) + 1.0
    hv = HV(ref_point=ref_point)
    hv_value = hv(F)
    print(f"Hypervolume (reference point {ref_point}): {hv_value:.2f}")
    
    # ---------- 选取均衡方案 ----------
    # 简单加权和（权重 [1/3,1/3,1/3]），需要先归一化
    F_min = np.min(F, axis=0)
    F_max = np.max(F, axis=0)
    F_norm = (F - F_min) / (F_max - F_min + 1e-8)
    weights = np.array([1/3, 1/3, 1/3])
    scores = F_norm @ weights
    best_idx = np.argmin(scores)
    best_x = res.X[best_idx]
    best_F = F[best_idx]
    print("\n=== 均衡方案 (权重 [1/3,1/3,1/3]) ===")
    print(f"目标值: 打击效能={-best_F[0]:.2f}, 弹药消耗={best_F[1]:.2f}, 损毁威胁={best_F[2]:.2f}")
    
    # 解码最优方案
    Xo_opt = best_x[:m1*n].reshape(m1, n)
    Xd_opt = best_x[m1*n:m1*n+m2*n].reshape(m2, n)
    Xa_opt = best_x[-m3*n:].reshape(m3, n)
    
    # 生成杀伤链表格
    print("\n杀伤链列表:")
    print("目标\t侦察单元\t指控单元\t打击单元")
    for j in range(n):
        target = f"t{j+1}"
        # 找出参与该目标的单元索引
        o_idx = np.where(Xo_opt[:, j] == 1)[0]
        d_idx = np.where(Xd_opt[:, j] == 1)[0]
        a_idx = np.where(Xa_opt[:, j] == 1)[0]
        # 每个目标可能有多个打击单元
        for a in a_idx:
            print(f"{target}\t侦察{o_idx[0]+1}\t指控{d_idx[0]+1}\t打击{a+1}")
    
    # ---------- 绘制杀伤网 ----------
    import networkx as nx
    
    G = nx.DiGraph()  # 有向图
    # 添加目标节点
    target_nodes = [f"T{j+1}" for j in range(n)]
    G.add_nodes_from(target_nodes, type='target', color='red')
    # 添加侦察节点
    scout_nodes = [f"O{i+1}" for i in range(m1)]
    G.add_nodes_from(scout_nodes, type='scout', color='blue')
    # 添加指控节点
    cmd_nodes = [f"D{i+1}" for i in range(m2)]
    G.add_nodes_from(cmd_nodes, type='command', color='green')
    # 添加打击节点
    strike_nodes = [f"A{i+1}" for i in range(m3)]
    G.add_nodes_from(strike_nodes, type='strike', color='orange')
    
    edges = []
    for j in range(n):
        o_idx = np.where(Xo_opt[:, j] == 1)[0]
        d_idx = np.where(Xd_opt[:, j] == 1)[0]
        a_idxs = np.where(Xa_opt[:, j] == 1)[0]
        if len(o_idx)>0 and len(d_idx)>0:
            edges.append((scout_nodes[o_idx[0]], cmd_nodes[d_idx[0]]))
            edges.append((f"T{j+1}", scout_nodes[o_idx[0]]))    # 目标->侦察(观察)
            edges.append((cmd_nodes[d_idx[0]], strike_nodes[a_idxs[0]]))  # 指控->打击(示例只连第一个)
            for a in a_idxs:
                edges.append((strike_nodes[a], f"T{j+1}"))       # 打击->目标

    edges = list(set(edges))
    G.add_edges_from(edges)
    
    pos = {}
    # 简单布局：四列
    for j, t in enumerate(target_nodes):
        pos[t] = (0, j)
    for i, node in enumerate(scout_nodes):
        pos[node] = (1, i)
    for i, node in enumerate(cmd_nodes):
        pos[node] = (2, i)
    for i, node in enumerate(strike_nodes):
        pos[node] = (3, i)
    
    plt.figure(figsize=(12, 8))
    colors = [G.nodes[n]['color'] for n in G.nodes()]
    nx.draw_networkx(G, pos, with_labels=False, node_color=colors,
                     node_size=100, edge_color='gray', arrowsize=8)
    # 添加图例
    import matplotlib.patches as mpatches
    red_patch = mpatches.Patch(color='red', label='Target')
    blue_patch = mpatches.Patch(color='blue', label='Scout')
    green_patch = mpatches.Patch(color='green', label='Command')
    orange_patch = mpatches.Patch(color='orange', label='Strike')
    plt.legend(handles=[red_patch, blue_patch, green_patch, orange_patch])
    plt.title("Kill Web (Balanced Solution)", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()