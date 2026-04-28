# -*- coding: utf-8 -*-
"""
数据加载与预处理模块
====================
功能：读取学术文献领域知识图谱三元组数据，构建实体词典、关系词典，
      生成训练所需的索引化三元组数据集。

作者：研究生
日期：2026年4月
"""

import os
import csv
import random
import numpy as np
from collections import defaultdict


class KnowledgeGraphDataset:
    """
    学术文献知识图谱数据集类
    
    负责从CSV文件中加载三元组数据(head, relation, tail)，
    并构建实体到索引、关系到索引的映射字典，
    为后续TransE和SimpleX模型训练提供标准化输入。
    """

    def __init__(self, data_path):
        """
        初始化数据集

        参数:
            data_path (str): 三元组CSV文件路径
        """
        self.data_path = data_path

        # 实体与关系的映射字典
        self.entity2id = {}      # 实体名称 -> 索引
        self.id2entity = {}      # 索引 -> 实体名称
        self.relation2id = {}    # 关系名称 -> 索引
        self.id2relation = {}    # 索引 -> 关系名称

        # 三元组数据存储
        self.triples = []        # 原始三元组列表 [(head, relation, tail), ...]
        self.triple_ids = []     # 索引化三元组列表 [(head_id, rel_id, tail_id), ...]

        # 统计信息
        self.num_entities = 0    # 实体总数
        self.num_relations = 0   # 关系总数
        self.num_triples = 0     # 三元组总数

        # 用于负采样的辅助结构
        self.head_rel_to_tails = defaultdict(set)  # (head, rel) -> {tail1, tail2, ...}

        # 执行数据加载
        self._load_data()

    def _load_data(self):
        """
        从CSV文件中加载三元组数据
        
        CSV格式要求：head_entity, relation, tail_entity
        首行为表头，后续每行为一个三元组。
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")

        entity_set = set()
        relation_set = set()

        # ---- 第一遍扫描：收集所有实体和关系 ----
        with open(self.data_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)  # 跳过表头
            for row in reader:
                if len(row) < 3:
                    continue  # 跳过格式不正确的行
                head, relation, tail = row[0].strip(), row[1].strip(), row[2].strip()
                entity_set.add(head)
                entity_set.add(tail)
                relation_set.add(relation)
                self.triples.append((head, relation, tail))

        # ---- 构建实体词典（按字典序排列保证可复现） ----
        for idx, entity in enumerate(sorted(entity_set)):
            self.entity2id[entity] = idx
            self.id2entity[idx] = entity

        # ---- 构建关系词典 ----
        for idx, relation in enumerate(sorted(relation_set)):
            self.relation2id[relation] = idx
            self.id2relation[idx] = relation

        # ---- 第二遍处理：将三元组转换为索引形式 ----
        for head, relation, tail in self.triples:
            h_id = self.entity2id[head]
            r_id = self.relation2id[relation]
            t_id = self.entity2id[tail]
            self.triple_ids.append((h_id, r_id, t_id))
            # 构建辅助索引用于负采样
            self.head_rel_to_tails[(h_id, r_id)].add(t_id)

        # ---- 更新统计信息 ----
        self.num_entities = len(self.entity2id)
        self.num_relations = len(self.relation2id)
        self.num_triples = len(self.triple_ids)

        print(f"[数据加载完成]")
        print(f"  实体数量: {self.num_entities}")
        print(f"  关系数量: {self.num_relations}")
        print(f"  三元组数量: {self.num_triples}")

    def get_train_triples(self):
        """
        获取训练用的索引化三元组数组

        返回:
            np.ndarray: 形状为 (num_triples, 3) 的数组，
                        每行为 [head_id, relation_id, tail_id]
        """
        return np.array(self.triple_ids, dtype=np.int64)

    def generate_negative_samples(self, triple, num_neg=1):
        """
        为给定三元组生成负样本（破坏尾实体）
        
        负采样策略：随机替换尾实体，确保生成的负三元组不在正样本集合中。
        这是TransE原始论文中使用的标准负采样方法。

        参数:
            triple (tuple): 正样本三元组 (head_id, relation_id, tail_id)
            num_neg (int): 每个正样本生成的负样本数量

        返回:
            list: 负样本三元组列表 [(head_id, relation_id, neg_tail_id), ...]
        """
        h, r, t = triple
        neg_samples = []
        existing_tails = self.head_rel_to_tails[(h, r)]

        attempts = 0
        while len(neg_samples) < num_neg and attempts < num_neg * 10:
            # 随机选择一个实体作为负样本尾实体
            neg_t = random.randint(0, self.num_entities - 1)
            # 确保负样本不是已知的正样本
            if neg_t not in existing_tails:
                neg_samples.append((h, r, neg_t))
            attempts += 1

        # 若未能生成足够负样本，用随机实体填充
        while len(neg_samples) < num_neg:
            neg_t = random.randint(0, self.num_entities - 1)
            neg_samples.append((h, r, neg_t))

        return neg_samples

    def split_data(self, train_ratio=0.8, seed=42):
        """
        将数据集按比例划分为训练集和测试集

        参数:
            train_ratio (float): 训练集比例，默认0.8
            seed (int): 随机种子，保证划分结果可复现

        返回:
            tuple: (train_triples, test_triples)，
                   均为np.ndarray，形状 (n, 3)
        """
        random.seed(seed)
        np.random.seed(seed)

        indices = list(range(self.num_triples))
        random.shuffle(indices)

        split_point = int(self.num_triples * train_ratio)
        train_indices = indices[:split_point]
        test_indices = indices[split_point:]

        all_triples = np.array(self.triple_ids, dtype=np.int64)
        train_triples = all_triples[train_indices]
        test_triples = all_triples[test_indices]

        print(f"[数据划分完成] 训练集: {len(train_triples)} | 测试集: {len(test_triples)}")
        return train_triples, test_triples

    def get_entity_name(self, entity_id):
        """根据实体ID获取实体名称"""
        return self.id2entity.get(entity_id, f"Unknown({entity_id})")

    def get_relation_name(self, relation_id):
        """根据关系ID获取关系名称"""
        return self.id2relation.get(relation_id, f"Unknown({relation_id})")

    def get_entity_id(self, entity_name):
        """根据实体名称获取实体ID"""
        return self.entity2id.get(entity_name, -1)

    def print_statistics(self):
        """打印数据集的详细统计信息"""
        print("=" * 60)
        print("学术文献知识图谱数据集统计")
        print("=" * 60)
        print(f"实体总数: {self.num_entities}")
        print(f"关系总数: {self.num_relations}")
        print(f"三元组总数: {self.num_triples}")
        print("-" * 60)
        print("实体示例 (前10个):")
        for i, (name, idx) in enumerate(sorted(self.entity2id.items())[:10]):
            print(f"  [{idx}] {name}")
        print("-" * 60)
        print("关系列表:")
        for name, idx in sorted(self.relation2id.items()):
            print(f"  [{idx}] {name}")
        print("=" * 60)


# ---- 模块测试 ----
if __name__ == "__main__":
    # 测试数据加载功能
    data_path = os.path.join(os.path.dirname(__file__), "..", "auxiliary_files", "academic_kg_triples.csv")
    dataset = KnowledgeGraphDataset(data_path)
    dataset.print_statistics()

    # 测试数据划分
    train_data, test_data = dataset.split_data()
    print(f"\n训练集形状: {train_data.shape}")
    print(f"测试集形状: {test_data.shape}")

    # 测试负采样
    sample_triple = dataset.triple_ids[0]
    neg = dataset.generate_negative_samples(sample_triple, num_neg=3)
    print(f"\n正样本: {sample_triple}")
    print(f"负样本: {neg}")
