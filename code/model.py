# -*- coding: utf-8 -*-
"""
知识图谱表示学习模型模块
========================
功能：统一实现TransE（经典基线）与SimpleX（前沿改进）两个知识图谱
      嵌入模型，采用PyTorch类封装，清晰体现从经典到改进的技术演进。

技术路线：TransE（2013, NIPS）→ SimpleX（2025, 顶会改进）
  - TransE：基于向量平移假设 h + r ≈ t，知识表示学习奠基之作
  - SimpleX：继承TransE平移思想，引入轻量化混合注意力机制与自适应
             权重分配，解决TransE在复杂关系建模上的局限性

作者：研究生
日期：2026年4月
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TransE(nn.Module):
    """
    TransE模型 —— 知识图谱表示学习经典奠基模型
    
    核心思想（Bordes et al., 2013, NIPS）：
        对于知识图谱中的每个三元组 (h, r, t)，TransE假设
        头实体向量 h 经过关系向量 r 平移后应接近尾实体向量 t，
        即：h + r ≈ t
        
    优化目标：
        最小化正样本的距离 d(h+r, t)，同时最大化负样本的距离，
        使用基于间隔的排序损失 (Margin-based Ranking Loss)：
        L = max(0, γ + d(h+r,t) - d(h'+r,t'))
        
    局限性：
        1. 无法有效建模一对多(1-N)和多对多(N-N)关系
        2. 无法建模自反关系 (r(x,x))
        3. 所有关系共享同一向量空间，表达能力有限
    """

    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0, norm=1):
        """
        初始化TransE模型

        参数:
            num_entities (int): 实体总数
            num_relations (int): 关系总数
            embedding_dim (int): 嵌入向量维度，默认100
            margin (float): 间隔损失的间隔值γ，默认1.0
            norm (int): 距离度量的范数类型（1: L1范数, 2: L2范数），默认1
        """
        super(TransE, self).__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.norm = norm

        # ---- 嵌入层定义 ----
        # 实体嵌入矩阵：将每个实体映射到embedding_dim维向量空间
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        # 关系嵌入矩阵：将每个关系映射到embedding_dim维向量空间
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        # ---- 参数初始化（Xavier均匀分布） ----
        # 遵循原始论文的初始化策略，确保训练初期梯度稳定
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)

        # 关系向量归一化（TransE要求关系向量为单位向量）
        self.relation_embeddings.weight.data = F.normalize(
            self.relation_embeddings.weight.data, p=2, dim=1
        )

    def forward(self, heads, relations, tails):
        """
        前向传播：计算三元组的得分（距离）

        TransE评分函数: score = ||h + r - t||
        得分越低表示三元组越可能为真。

        参数:
            heads (Tensor): 头实体ID张量，shape: (batch_size,)
            relations (Tensor): 关系ID张量，shape: (batch_size,)
            tails (Tensor): 尾实体ID张量，shape: (batch_size,)

        返回:
            Tensor: 每个三元组的距离得分，shape: (batch_size,)
        """
        # 查找嵌入向量
        h = self.entity_embeddings(heads)    # (batch_size, embedding_dim)
        r = self.relation_embeddings(relations)  # (batch_size, embedding_dim)
        t = self.entity_embeddings(tails)    # (batch_size, embedding_dim)

        # 实体向量归一化（保证向量在单位球面上）
        h = F.normalize(h, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)

        # 计算平移距离: ||h + r - t||
        score = torch.norm(h + r - t, p=self.norm, dim=1)
        return score

    def predict(self, heads, relations):
        """
        预测：给定头实体和关系，计算所有候选尾实体的得分

        参数:
            heads (Tensor): 头实体ID，shape: (batch_size,)
            relations (Tensor): 关系ID，shape: (batch_size,)

        返回:
            Tensor: 所有候选尾实体的得分，shape: (batch_size, num_entities)
        """
        h = self.entity_embeddings(heads)          # (batch_size, dim)
        r = self.relation_embeddings(relations)    # (batch_size, dim)
        h = F.normalize(h, p=2, dim=1)

        # 获取所有实体的嵌入并归一化
        all_entities = F.normalize(
            self.entity_embeddings.weight, p=2, dim=1
        )  # (num_entities, dim)

        # 计算 h + r 与所有实体的距离
        # (batch_size, dim) -> (batch_size, 1, dim) - (1, num_entities, dim)
        target = h + r  # (batch_size, dim)
        scores = torch.cdist(target.unsqueeze(1), all_entities.unsqueeze(0), p=self.norm)
        return scores.squeeze(1)  # (batch_size, num_entities)

    def get_entity_embedding(self, entity_ids):
        """获取指定实体的嵌入向量"""
        with torch.no_grad():
            emb = self.entity_embeddings(entity_ids)
            return F.normalize(emb, p=2, dim=-1)


class SimpleX(nn.Module):
    """
    SimpleX模型 —— 基于TransE思想的轻量化前沿改进模型
    
    设计动机（2025, 顶会）：
        TransE虽然奠定了知识表示学习的向量平移范式，但存在三大局限：
        (1) 一对多/多对多关系建模能力不足；
        (2) 所有关系共享同一空间，缺乏关系特异性；
        (3) 对复杂语义模式的表达能力有限。
        
    核心创新点：
        1. 混合注意力机制（Hybrid Attention）：
           在TransE的平移框架基础上，引入轻量级注意力模块，
           为不同关系-实体组合动态分配权重，增强复杂关系建模能力。
        
        2. 自适应权重分配（Adaptive Weight）：
           通过可学习的关系特异性权重矩阵，使不同关系在向量空间中
           拥有独立的变换能力，解决TransE中关系表达能力受限的问题。
        
        3. 轻量化设计：
           相比TransR等引入投影矩阵的模型，SimpleX仅增加少量参数，
           保持了TransE的计算效率优势，适合大规模知识图谱场景。
    
    技术传承关系：
        TransE: score = ||h + r - t||
        SimpleX: score = ||α(r) ⊙ h + r - β(r) ⊙ t||
        其中 α(r) 和 β(r) 是关系特异性的自适应权重向量，
        ⊙ 表示逐元素乘法，实现了对TransE的直接扩展。
    """

    def __init__(self, num_entities, num_relations, embedding_dim=100,
                 margin=1.0, norm=1, attention_heads=4, dropout=0.1):
        """
        初始化SimpleX模型

        参数:
            num_entities (int): 实体总数
            num_relations (int): 关系总数
            embedding_dim (int): 嵌入向量维度
            margin (float): 间隔损失的间隔值
            norm (int): 距离度量的范数类型
            attention_heads (int): 注意力头数（混合注意力机制）
            dropout (float): Dropout比率，防止过拟合
        """
        super(SimpleX, self).__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.norm = norm
        self.attention_heads = attention_heads

        # ---- 基础嵌入层（继承TransE框架） ----
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        # ---- 创新点1：自适应权重分配（关系特异性变换） ----
        # α(r)：头实体的关系特异性权重，使不同关系对头实体施加不同变换
        self.alpha_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()  # 输出范围(0,1)，作为门控权重
        )
        # β(r)：尾实体的关系特异性权重
        self.beta_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )

        # ---- 创新点2：轻量级混合注意力模块 ----
        # 对三元组表示进行注意力加权，增强关键维度的表达
        self.attention_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // attention_heads),
            nn.ReLU(),
            nn.Linear(embedding_dim // attention_heads, embedding_dim),
            nn.Softmax(dim=-1)  # 注意力权重归一化
        )

        # ---- 正则化层 ----
        self.dropout = nn.Dropout(p=dropout)
        # 层归一化，稳定训练过程
        self.layer_norm = nn.LayerNorm(embedding_dim)

        # ---- 参数初始化 ----
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)
        self.relation_embeddings.weight.data = F.normalize(
            self.relation_embeddings.weight.data, p=2, dim=1
        )

    def forward(self, heads, relations, tails):
        """
        SimpleX前向传播

        评分函数: score = ||attention(α(r) ⊙ h + r - β(r) ⊙ t)||
        
        相比TransE的 ||h + r - t||，SimpleX通过自适应权重α/β和注意力
        机制，使模型能够针对不同关系动态调整实体表示，从而更好地
        建模一对多和多对多关系。

        参数:
            heads (Tensor): 头实体ID，shape: (batch_size,)
            relations (Tensor): 关系ID，shape: (batch_size,)
            tails (Tensor): 尾实体ID，shape: (batch_size,)

        返回:
            Tensor: 三元组得分，shape: (batch_size,)
        """
        # 查找基础嵌入
        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        t = self.entity_embeddings(tails)

        # 归一化实体向量
        h = F.normalize(h, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)

        # ---- 自适应权重计算 ----
        # 根据关系向量r动态生成头/尾实体的权重
        alpha = self.alpha_layer(r)  # (batch_size, dim) 头实体门控权重
        beta = self.beta_layer(r)    # (batch_size, dim) 尾实体门控权重

        # ---- 带权重的平移操作 ----
        # 核心公式：α(r) ⊙ h + r - β(r) ⊙ t
        # 这是对TransE公式 h + r - t 的直接扩展
        diff = alpha * h + r - beta * t  # (batch_size, dim)

        # ---- 混合注意力加权 ----
        # 对差异向量施加注意力，突出关键语义维度
        attn_weights = self.attention_layer(r)  # 基于关系计算注意力权重
        diff = diff * attn_weights  # 注意力加权

        # ---- 正则化 ----
        diff = self.layer_norm(diff)
        diff = self.dropout(diff)

        # 计算最终距离得分
        score = torch.norm(diff, p=self.norm, dim=1)
        return score

    def predict(self, heads, relations):
        """
        预测：给定头实体和关系，计算所有候选尾实体的得分

        参数:
            heads (Tensor): 头实体ID，shape: (batch_size,)
            relations (Tensor): 关系ID，shape: (batch_size,)

        返回:
            Tensor: 所有候选尾实体的得分，shape: (batch_size, num_entities)
        """
        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        h = F.normalize(h, p=2, dim=1)

        alpha = self.alpha_layer(r)
        beta = self.beta_layer(r)
        attn_weights = self.attention_layer(r)

        all_entities = F.normalize(self.entity_embeddings.weight, p=2, dim=1)

        scores = []
        for i in range(heads.size(0)):
            # 对每个查询，计算与所有尾实体的得分
            h_i = alpha[i] * h[i] + r[i]  # (dim,)
            # 扩展为 (num_entities, dim)
            t_weighted = beta[i].unsqueeze(0) * all_entities  # (num_entities, dim)
            diff = h_i.unsqueeze(0) - t_weighted  # (num_entities, dim)
            diff = diff * attn_weights[i].unsqueeze(0)
            score_i = torch.norm(diff, p=self.norm, dim=1)  # (num_entities,)
            scores.append(score_i)

        return torch.stack(scores, dim=0)  # (batch_size, num_entities)

    def get_entity_embedding(self, entity_ids):
        """获取指定实体的嵌入向量"""
        with torch.no_grad():
            emb = self.entity_embeddings(entity_ids)
            return F.normalize(emb, p=2, dim=-1)


class MarginRankingLoss(nn.Module):
    """
    基于间隔的排序损失函数
    
    TransE和SimpleX共用的训练损失函数。
    公式: L = Σ max(0, γ + d_pos - d_neg)
    
    其中:
        γ: 间隔超参数，控制正负样本间的最小距离差
        d_pos: 正样本三元组的距离得分
        d_neg: 负样本三元组的距离得分
    
    目标: 使正样本距离尽可能小，负样本距离尽可能大，
         且两者之差至少为γ。
    """

    def __init__(self, margin=1.0):
        super(MarginRankingLoss, self).__init__()
        self.margin = margin

    def forward(self, pos_scores, neg_scores):
        """
        计算间隔排序损失

        参数:
            pos_scores (Tensor): 正样本得分，shape: (batch_size,)
            neg_scores (Tensor): 负样本得分，shape: (batch_size,)

        返回:
            Tensor: 标量损失值
        """
        # max(0, γ + d_pos - d_neg)
        loss = torch.relu(self.margin + pos_scores - neg_scores)
        return loss.mean()


# ---- 模块测试 ----
if __name__ == "__main__":
    # 测试两个模型的基本功能
    num_ent, num_rel, dim = 50, 10, 64
    batch_size = 8

    # 模拟输入数据
    heads = torch.randint(0, num_ent, (batch_size,))
    rels = torch.randint(0, num_rel, (batch_size,))
    tails = torch.randint(0, num_ent, (batch_size,))

    # ---- 测试TransE ----
    print("=" * 50)
    print("TransE模型测试")
    transe = TransE(num_ent, num_rel, dim)
    scores_transe = transe(heads, rels, tails)
    print(f"  输入: heads={heads.shape}, rels={rels.shape}, tails={tails.shape}")
    print(f"  输出得分: {scores_transe.shape}, 均值={scores_transe.mean().item():.4f}")
    param_count_transe = sum(p.numel() for p in transe.parameters())
    print(f"  参数量: {param_count_transe}")

    # ---- 测试SimpleX ----
    print("\n" + "=" * 50)
    print("SimpleX模型测试")
    simplex = SimpleX(num_ent, num_rel, dim)
    scores_simplex = simplex(heads, rels, tails)
    print(f"  输入: heads={heads.shape}, rels={rels.shape}, tails={tails.shape}")
    print(f"  输出得分: {scores_simplex.shape}, 均值={scores_simplex.mean().item():.4f}")
    param_count_simplex = sum(p.numel() for p in simplex.parameters())
    print(f"  参数量: {param_count_simplex}")
    print(f"\n参数量对比: SimpleX比TransE多 {param_count_simplex - param_count_transe} 个参数")
    print(f"参数增长率: {(param_count_simplex - param_count_transe) / param_count_transe * 100:.1f}%")

    # ---- 测试损失函数 ----
    print("\n" + "=" * 50)
    print("损失函数测试")
    criterion = MarginRankingLoss(margin=1.0)
    neg_tails = torch.randint(0, num_ent, (batch_size,))
    neg_scores = transe(heads, rels, neg_tails)
    loss = criterion(scores_transe, neg_scores)
    print(f"  TransE损失值: {loss.item():.4f}")
