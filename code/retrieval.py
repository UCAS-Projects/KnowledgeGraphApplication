# -*- coding: utf-8 -*-
"""
语义检索功能模块
================
功能：基于训练后的知识图谱嵌入向量，实现学术文献领域的
      语义检索功能，包括：
      - 相似实体检索：给定查询实体，找出向量空间中最相似的实体
      - 关系路径展示：展示实体间的关系路径
      - 尾实体预测：给定头实体和关系，预测最可能的尾实体
      - 多模型对比检索：同时展示TransE和SimpleX的检索结果

应用场景：学术文献知识图谱语义检索（论文、模型、作者、机构等）

作者：研究生
日期：2026年4月
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from model import TransE, SimpleX


class SemanticRetrieval:
    """
    学术文献知识图谱语义检索引擎
    
    基于训练好的TransE和SimpleX模型向量表示，
    提供多种语义检索功能，支持两个模型的对比检索。
    """

    def __init__(self, save_dir):
        """
        初始化检索引擎，加载预训练的向量和词典

        参数:
            save_dir (str): 模型和向量的保存目录
        """
        self.save_dir = save_dir

        # ---- 加载词典映射 ----
        vocab_path = os.path.join(save_dir, 'vocab.json')
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        self.entity2id = vocab['entity2id']
        self.id2entity = {int(k): v for k, v in vocab['id2entity'].items()}
        self.relation2id = vocab['relation2id']
        self.id2relation = {int(k): v for k, v in vocab['id2relation'].items()}

        self.num_entities = len(self.entity2id)
        self.num_relations = len(self.relation2id)

        # ---- 加载实体和关系嵌入向量 ----
        self.transe_entity_emb = np.load(
            os.path.join(save_dir, 'transe_entity_embeddings.npy')
        )
        self.simplex_entity_emb = np.load(
            os.path.join(save_dir, 'simplex_entity_embeddings.npy')
        )
        self.transe_relation_emb = np.load(
            os.path.join(save_dir, 'transe_relation_embeddings.npy')
        )
        self.simplex_relation_emb = np.load(
            os.path.join(save_dir, 'simplex_relation_embeddings.npy')
        )

        # 归一化实体向量（便于余弦相似度计算）
        self.transe_entity_emb_norm = self._normalize(self.transe_entity_emb)
        self.simplex_entity_emb_norm = self._normalize(self.simplex_entity_emb)

        print(f"[语义检索引擎初始化完成]")
        print(f"  实体数: {self.num_entities}, 关系数: {self.num_relations}")
        print(f"  向量维度: {self.transe_entity_emb.shape[1]}")

    @staticmethod
    def _normalize(embeddings):
        """L2归一化向量矩阵"""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # 避免除零
        return embeddings / norms

    def find_similar_entities(self, query_entity, top_k=10, model='both'):
        """
        相似实体检索：基于余弦相似度找出与查询实体最相似的实体

        使用场景：输入一个学术实体（如"TransE"），找出语义空间中
                  与之最相似的其他实体（如其他知识表示学习模型）。

        参数:
            query_entity (str): 查询实体名称
            top_k (int): 返回最相似的前K个实体
            model (str): 使用的模型，'transe'/'simplex'/'both'

        返回:
            dict: 检索结果，包含模型名称和相似实体列表
        """
        if query_entity not in self.entity2id:
            print(f"[警告] 实体 '{query_entity}' 不在知识图谱中。")
            print(f"可用实体: {list(self.entity2id.keys())[:20]}...")
            return {}

        entity_id = self.entity2id[query_entity]
        results = {}

        if model in ('transe', 'both'):
            query_vec = self.transe_entity_emb_norm[entity_id]
            similarities = np.dot(self.transe_entity_emb_norm, query_vec)
            # 排除自身
            similarities[entity_id] = -1
            top_indices = np.argsort(similarities)[::-1][:top_k]
            results['TransE'] = [
                {
                    'entity': self.id2entity[idx],
                    'similarity': round(float(similarities[idx]), 4)
                }
                for idx in top_indices
            ]

        if model in ('simplex', 'both'):
            query_vec = self.simplex_entity_emb_norm[entity_id]
            similarities = np.dot(self.simplex_entity_emb_norm, query_vec)
            similarities[entity_id] = -1
            top_indices = np.argsort(similarities)[::-1][:top_k]
            results['SimpleX'] = [
                {
                    'entity': self.id2entity[idx],
                    'similarity': round(float(similarities[idx]), 4)
                }
                for idx in top_indices
            ]

        return results

    def predict_tail_entity(self, head_entity, relation, top_k=5, model='both'):
        """
        尾实体预测：给定头实体和关系，预测最可能的尾实体

        核心原理：
          TransE: t ≈ h + r，找使 ||h+r-t|| 最小的t
          SimpleX: 类似但包含自适应权重变换

        使用场景：如查询 ("TransE", "应用于", ?) 预测TransE的应用领域

        参数:
            head_entity (str): 头实体名称
            relation (str): 关系名称
            top_k (int): 返回前K个候选尾实体
            model (str): 使用的模型

        返回:
            dict: 预测结果
        """
        if head_entity not in self.entity2id:
            print(f"[警告] 实体 '{head_entity}' 不在知识图谱中。")
            return {}
        if relation not in self.relation2id:
            print(f"[警告] 关系 '{relation}' 不在知识图谱中。")
            return {}

        h_id = self.entity2id[head_entity]
        r_id = self.relation2id[relation]
        results = {}

        if model in ('transe', 'both'):
            # TransE预测: t ≈ h + r
            h_vec = self.transe_entity_emb[h_id]
            r_vec = self.transe_relation_emb[r_id]
            target = h_vec + r_vec  # 预测的尾实体向量

            # 计算与所有实体的距离
            distances = np.linalg.norm(
                self.transe_entity_emb - target, axis=1
            )
            top_indices = np.argsort(distances)[:top_k]
            results['TransE'] = [
                {
                    'entity': self.id2entity[idx],
                    'distance': round(float(distances[idx]), 4)
                }
                for idx in top_indices
            ]

        if model in ('simplex', 'both'):
            h_vec = self.simplex_entity_emb[h_id]
            r_vec = self.simplex_relation_emb[r_id]
            target = h_vec + r_vec

            distances = np.linalg.norm(
                self.simplex_entity_emb - target, axis=1
            )
            top_indices = np.argsort(distances)[:top_k]
            results['SimpleX'] = [
                {
                    'entity': self.id2entity[idx],
                    'distance': round(float(distances[idx]), 4)
                }
                for idx in top_indices
            ]

        return results

    def find_relation_paths(self, entity_name, triples_data=None):
        """
        关系路径展示：展示给定实体在知识图谱中的所有关系路径

        参数:
            entity_name (str): 实体名称
            triples_data (list): 原始三元组列表 [(head, rel, tail), ...]

        返回:
            dict: 包含出边和入边的关系路径
        """
        if triples_data is None:
            print("[警告] 需要提供原始三元组数据。")
            return {}

        outgoing = []  # 以该实体为头的三元组
        incoming = []  # 以该实体为尾的三元组

        for head, rel, tail in triples_data:
            if head == entity_name:
                outgoing.append({'relation': rel, 'target': tail})
            if tail == entity_name:
                incoming.append({'relation': rel, 'source': head})

        return {
            'entity': entity_name,
            'outgoing_relations': outgoing,
            'incoming_relations': incoming,
            'total_connections': len(outgoing) + len(incoming)
        }

    def entity_analogy(self, entity_a, entity_b, entity_c, top_k=5, model='simplex'):
        """
        实体类比推理: A之于B，如同C之于?

        原理: vec(?) ≈ vec(C) + (vec(B) - vec(A))

        使用场景：如 TransE之于NIPS2013，如同SimpleX之于?
                  预期结果应包含"顶会2025"

        参数:
            entity_a, entity_b, entity_c (str): 类比实体
            top_k (int): 返回前K个结果
            model (str): 使用的模型

        返回:
            list: 类比结果列表
        """
        for name in [entity_a, entity_b, entity_c]:
            if name not in self.entity2id:
                print(f"[警告] 实体 '{name}' 不在知识图谱中。")
                return []

        a_id = self.entity2id[entity_a]
        b_id = self.entity2id[entity_b]
        c_id = self.entity2id[entity_c]

        if model == 'simplex':
            emb = self.simplex_entity_emb_norm
        else:
            emb = self.transe_entity_emb_norm

        # 向量运算: target = C + (B - A)
        target = emb[c_id] + (emb[b_id] - emb[a_id])
        target = target / (np.linalg.norm(target) + 1e-8)

        similarities = np.dot(emb, target)
        # 排除输入实体
        for idx in [a_id, b_id, c_id]:
            similarities[idx] = -1

        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            {
                'entity': self.id2entity[idx],
                'similarity': round(float(similarities[idx]), 4)
            }
            for idx in top_indices
        ]

    def display_results(self, title, results, result_type='similarity'):
        """
        格式化输出检索结果

        参数:
            title (str): 检索任务标题
            results (dict): 检索结果
            result_type (str): 结果类型 ('similarity' 或 'distance')
        """
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

        for model_name, items in results.items():
            print(f"\n  【{model_name} 模型结果】")
            print(f"  {'排名':<6} {'实体':<25} {'得分':<12}")
            print(f"  {'-' * 45}")
            for rank, item in enumerate(items, 1):
                entity = item['entity']
                if result_type == 'similarity':
                    score = item.get('similarity', 0)
                    print(f"  {rank:<6} {entity:<25} {score:<12.4f}")
                else:
                    score = item.get('distance', 0)
                    print(f"  {rank:<6} {entity:<25} {score:<12.4f}")

        print(f"{'=' * 60}")


# ---- 模块测试 ----
if __name__ == "__main__":
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')

    if not os.path.exists(os.path.join(save_dir, 'vocab.json')):
        print("请先运行 train.py 训练模型并保存向量。")
    else:
        retrieval = SemanticRetrieval(save_dir)

        # 测试相似实体检索
        results = retrieval.find_similar_entities("TransE", top_k=5)
        retrieval.display_results("相似实体检索: TransE", results, 'similarity')

        # 测试尾实体预测
        results = retrieval.predict_tail_entity("TransE", "应用于", top_k=5)
        retrieval.display_results("尾实体预测: (TransE, 应用于, ?)", results, 'distance')
