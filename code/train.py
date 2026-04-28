# -*- coding: utf-8 -*-
"""
模型训练与优化模块
==================
功能：实现TransE和SimpleX模型的完整训练流程，包括：
      - 训练循环（正负样本构造、前向传播、损失计算、反向传播）
      - 模型评估（链接预测任务，Hits@K、MRR指标）
      - 向量表示保存与加载
      - 训练过程可视化（损失曲线记录）

技术路线：同时训练TransE与SimpleX，进行性能对比实验。

作者：研究生
日期：2026年4月
"""

import os
import time
import json
import numpy as np
import torch
import torch.optim as optim
from data_load import KnowledgeGraphDataset
from model import TransE, SimpleX, MarginRankingLoss


class Trainer:
    """
    知识图谱嵌入模型训练器
    
    支持同时训练TransE和SimpleX两个模型，记录训练过程，
    并在验证集上评估性能，输出对比实验结果。
    """

    def __init__(self, dataset, config=None):
        """
        初始化训练器

        参数:
            dataset (KnowledgeGraphDataset): 数据集对象
            config (dict): 训练配置参数，包括学习率、嵌入维度等
        """
        self.dataset = dataset

        # ---- 默认训练配置 ----
        self.config = {
            'embedding_dim': 100,      # 嵌入向量维度
            'learning_rate': 0.01,     # 学习率
            'margin': 1.0,             # 间隔损失的γ值
            'epochs': 200,             # 训练轮次
            'batch_size': 64,          # 批大小
            'num_neg': 1,              # 每个正样本的负样本数
            'norm': 1,                 # 距离范数（L1）
            'eval_interval': 20,       # 每隔多少轮评估一次
            'save_dir': 'saved_models', # 模型保存目录
            'device': 'cpu',           # 计算设备
            'seed': 42,               # 随机种子
        }

        # 覆盖默认配置
        if config:
            self.config.update(config)

        # 设置随机种子
        torch.manual_seed(self.config['seed'])
        np.random.seed(self.config['seed'])

        self.device = torch.device(self.config['device'])

        # ---- 初始化两个模型 ----
        self.transe_model = TransE(
            num_entities=dataset.num_entities,
            num_relations=dataset.num_relations,
            embedding_dim=self.config['embedding_dim'],
            margin=self.config['margin'],
            norm=self.config['norm']
        ).to(self.device)

        self.simplex_model = SimpleX(
            num_entities=dataset.num_entities,
            num_relations=dataset.num_relations,
            embedding_dim=self.config['embedding_dim'],
            margin=self.config['margin'],
            norm=self.config['norm']
        ).to(self.device)

        # ---- 优化器（TransE使用SGD，SimpleX使用Adam） ----
        # TransE原论文推荐SGD优化器
        self.transe_optimizer = optim.SGD(
            self.transe_model.parameters(),
            lr=self.config['learning_rate']
        )
        # SimpleX使用Adam优化器，收敛更稳定
        self.simplex_optimizer = optim.Adam(
            self.simplex_model.parameters(),
            lr=self.config['learning_rate'] * 0.1  # SimpleX使用较小学习率
        )

        # ---- 损失函数 ----
        self.criterion = MarginRankingLoss(margin=self.config['margin'])

        # ---- 训练记录 ----
        self.transe_losses = []     # TransE每轮的平均损失
        self.simplex_losses = []    # SimpleX每轮的平均损失
        self.eval_results = {       # 评估结果记录
            'TransE': [],
            'SimpleX': []
        }

    def _get_batch(self, train_data, batch_idx, batch_size):
        """
        获取一个训练批次的正样本和负样本

        参数:
            train_data (np.ndarray): 训练数据，shape: (n, 3)
            batch_idx (int): 当前批次索引
            batch_size (int): 批大小

        返回:
            tuple: (pos_heads, pos_rels, pos_tails, neg_heads, neg_rels, neg_tails)
                   均为Tensor，shape: (actual_batch_size,)
        """
        start = batch_idx * batch_size
        end = min(start + batch_size, len(train_data))
        batch = train_data[start:end]

        pos_heads, pos_rels, pos_tails = [], [], []
        neg_heads, neg_rels, neg_tails = [], [], []

        for triple in batch:
            h, r, t = int(triple[0]), int(triple[1]), int(triple[2])
            pos_heads.append(h)
            pos_rels.append(r)
            pos_tails.append(t)

            # 生成负样本
            neg_samples = self.dataset.generate_negative_samples(
                (h, r, t), num_neg=self.config['num_neg']
            )
            for neg_h, neg_r, neg_t in neg_samples:
                neg_heads.append(neg_h)
                neg_rels.append(neg_r)
                neg_tails.append(neg_t)

        # 处理负样本数量与正样本不一致的情况
        # 当num_neg=1时，正负样本数量一致
        min_len = min(len(pos_heads), len(neg_heads))

        return (
            torch.LongTensor(pos_heads[:min_len]).to(self.device),
            torch.LongTensor(pos_rels[:min_len]).to(self.device),
            torch.LongTensor(pos_tails[:min_len]).to(self.device),
            torch.LongTensor(neg_heads[:min_len]).to(self.device),
            torch.LongTensor(neg_rels[:min_len]).to(self.device),
            torch.LongTensor(neg_tails[:min_len]).to(self.device),
        )

    def train_one_epoch(self, model, optimizer, train_data):
        """
        训练一个epoch

        参数:
            model: 待训练的模型（TransE或SimpleX）
            optimizer: 对应的优化器
            train_data (np.ndarray): 训练数据

        返回:
            float: 该epoch的平均损失
        """
        model.train()
        total_loss = 0.0
        num_batches = 0
        batch_size = self.config['batch_size']

        # 打乱训练数据
        indices = np.random.permutation(len(train_data))
        train_data = train_data[indices]

        num_total_batches = (len(train_data) + batch_size - 1) // batch_size

        for batch_idx in range(num_total_batches):
            pos_h, pos_r, pos_t, neg_h, neg_r, neg_t = self._get_batch(
                train_data, batch_idx, batch_size
            )

            if len(pos_h) == 0:
                continue

            # 前向传播：计算正样本和负样本的得分
            pos_scores = model(pos_h, pos_r, pos_t)
            neg_scores = model(neg_h, neg_r, neg_t)

            # 计算间隔排序损失
            loss = self.criterion(pos_scores, neg_scores)

            # 反向传播与参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss

    def evaluate(self, model, test_data, model_name="Model"):
        """
        在测试集上评估模型性能

        评估指标（链接预测标准指标）：
            - MRR (Mean Reciprocal Rank): 平均倒数排名
            - Hits@1: 排名第1的比例
            - Hits@3: 排名前3的比例
            - Hits@10: 排名前10的比例

        参数:
            model: 待评估的模型
            test_data (np.ndarray): 测试数据，shape: (n, 3)
            model_name (str): 模型名称，用于输出

        返回:
            dict: 包含各项评估指标的字典
        """
        model.eval()
        ranks = []

        with torch.no_grad():
            for triple in test_data:
                h = torch.LongTensor([int(triple[0])]).to(self.device)
                r = torch.LongTensor([int(triple[1])]).to(self.device)
                t_true = int(triple[2])

                # 计算所有候选尾实体的得分
                scores = model.predict(h, r)  # (1, num_entities)
                scores = scores.squeeze(0)     # (num_entities,)

                # 对得分排序（得分越低越好）
                sorted_indices = torch.argsort(scores).cpu().numpy()

                # 找到真实尾实体的排名
                rank = np.where(sorted_indices == t_true)[0]
                if len(rank) > 0:
                    ranks.append(rank[0] + 1)  # 排名从1开始
                else:
                    ranks.append(self.dataset.num_entities)

        ranks = np.array(ranks, dtype=np.float64)

        # 计算评估指标
        mrr = np.mean(1.0 / ranks)
        hits_at_1 = np.mean(ranks <= 1) * 100
        hits_at_3 = np.mean(ranks <= 3) * 100
        hits_at_10 = np.mean(ranks <= 10) * 100
        mean_rank = np.mean(ranks)

        results = {
            'MRR': round(mrr, 4),
            'Hits@1': round(hits_at_1, 2),
            'Hits@3': round(hits_at_3, 2),
            'Hits@10': round(hits_at_10, 2),
            'MeanRank': round(mean_rank, 2)
        }

        print(f"\n[{model_name} 评估结果]")
        print(f"  MRR:      {results['MRR']:.4f}")
        print(f"  Hits@1:   {results['Hits@1']:.2f}%")
        print(f"  Hits@3:   {results['Hits@3']:.2f}%")
        print(f"  Hits@10:  {results['Hits@10']:.2f}%")
        print(f"  MeanRank: {results['MeanRank']:.2f}")

        return results

    def train(self):
        """
        执行完整的训练流程

        训练TransE和SimpleX两个模型，记录损失曲线，
        定期评估并保存最终模型与向量表示。

        返回:
            dict: 包含两个模型完整训练记录的字典
        """
        print("=" * 70)
        print("开始训练知识图谱嵌入模型")
        print("=" * 70)
        print(f"训练配置: {json.dumps(self.config, indent=2, ensure_ascii=False)}")

        # 数据划分
        train_data, test_data = self.dataset.split_data()

        epochs = self.config['epochs']
        eval_interval = self.config['eval_interval']

        start_time = time.time()

        for epoch in range(1, epochs + 1):
            # ---- 训练TransE ----
            transe_loss = self.train_one_epoch(
                self.transe_model, self.transe_optimizer, train_data
            )
            self.transe_losses.append(transe_loss)

            # ---- 训练SimpleX ----
            simplex_loss = self.train_one_epoch(
                self.simplex_model, self.simplex_optimizer, train_data
            )
            self.simplex_losses.append(simplex_loss)

            # 输出训练进度
            if epoch % 10 == 0 or epoch == 1:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch:>4d}/{epochs} | "
                      f"TransE Loss: {transe_loss:.4f} | "
                      f"SimpleX Loss: {simplex_loss:.4f} | "
                      f"Time: {elapsed:.1f}s")

            # ---- 定期评估 ----
            if epoch % eval_interval == 0 or epoch == epochs:
                print("\n" + "-" * 50)
                print(f"第 {epoch} 轮评估")
                transe_res = self.evaluate(
                    self.transe_model, test_data, "TransE"
                )
                simplex_res = self.evaluate(
                    self.simplex_model, test_data, "SimpleX"
                )
                self.eval_results['TransE'].append({
                    'epoch': epoch, **transe_res
                })
                self.eval_results['SimpleX'].append({
                    'epoch': epoch, **simplex_res
                })
                print("-" * 50)

        total_time = time.time() - start_time
        print(f"\n训练完成！总用时: {total_time:.1f}秒")

        # ---- 保存模型和向量 ----
        self._save_results()

        return {
            'transe_losses': self.transe_losses,
            'simplex_losses': self.simplex_losses,
            'eval_results': self.eval_results,
            'total_time': total_time
        }

    def _save_results(self):
        """保存模型参数和实体/关系向量表示"""
        save_dir = self.config['save_dir']
        os.makedirs(save_dir, exist_ok=True)

        # 保存模型参数
        torch.save(self.transe_model.state_dict(),
                    os.path.join(save_dir, 'transe_model.pt'))
        torch.save(self.simplex_model.state_dict(),
                    os.path.join(save_dir, 'simplex_model.pt'))

        # 保存实体向量（用于后续语义检索）
        with torch.no_grad():
            transe_ent_emb = self.transe_model.entity_embeddings.weight.cpu().numpy()
            simplex_ent_emb = self.simplex_model.entity_embeddings.weight.cpu().numpy()
            transe_rel_emb = self.transe_model.relation_embeddings.weight.cpu().numpy()
            simplex_rel_emb = self.simplex_model.relation_embeddings.weight.cpu().numpy()

        np.save(os.path.join(save_dir, 'transe_entity_embeddings.npy'), transe_ent_emb)
        np.save(os.path.join(save_dir, 'simplex_entity_embeddings.npy'), simplex_ent_emb)
        np.save(os.path.join(save_dir, 'transe_relation_embeddings.npy'), transe_rel_emb)
        np.save(os.path.join(save_dir, 'simplex_relation_embeddings.npy'), simplex_rel_emb)

        # 保存训练记录
        training_log = {
            'config': self.config,
            'transe_losses': self.transe_losses,
            'simplex_losses': self.simplex_losses,
            'eval_results': self.eval_results
        }
        with open(os.path.join(save_dir, 'training_log.json'), 'w',
                   encoding='utf-8') as f:
            json.dump(training_log, f, indent=2, ensure_ascii=False)

        # 保存词典映射
        vocab = {
            'entity2id': self.dataset.entity2id,
            'relation2id': self.dataset.relation2id,
            'id2entity': {str(k): v for k, v in self.dataset.id2entity.items()},
            'id2relation': {str(k): v for k, v in self.dataset.id2relation.items()}
        }
        with open(os.path.join(save_dir, 'vocab.json'), 'w',
                   encoding='utf-8') as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)

        print(f"\n[模型与向量已保存至 {save_dir}/]")

    def print_comparison(self):
        """
        输出TransE与SimpleX的性能对比表格
        
        用于直观展示两个模型在各项指标上的差异，
        体现SimpleX相对于TransE的改进效果。
        """
        if not self.eval_results['TransE'] or not self.eval_results['SimpleX']:
            print("暂无评估结果，请先运行训练。")
            return

        print("\n" + "=" * 70)
        print("TransE vs SimpleX 性能对比（最终评估结果）")
        print("=" * 70)

        transe_final = self.eval_results['TransE'][-1]
        simplex_final = self.eval_results['SimpleX'][-1]

        print(f"{'指标':<15} {'TransE':>12} {'SimpleX':>12} {'提升':>12}")
        print("-" * 55)

        for metric in ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']:
            t_val = transe_final[metric]
            s_val = simplex_final[metric]
            if t_val > 0:
                improvement = ((s_val - t_val) / t_val) * 100
            else:
                improvement = 0
            print(f"{metric:<15} {t_val:>12.4f} {s_val:>12.4f} {improvement:>+11.1f}%")

        mr_t = transe_final['MeanRank']
        mr_s = simplex_final['MeanRank']
        if mr_t > 0:
            mr_improvement = ((mr_t - mr_s) / mr_t) * 100
        else:
            mr_improvement = 0
        print(f"{'MeanRank':<15} {mr_t:>12.2f} {mr_s:>12.2f} {mr_improvement:>+11.1f}%")

        print("=" * 70)
        print("注：Hits指标越高越好，MeanRank越低越好")

        # 参数量对比
        transe_params = sum(p.numel() for p in self.transe_model.parameters())
        simplex_params = sum(p.numel() for p in self.simplex_model.parameters())
        print(f"\n参数量对比:")
        print(f"  TransE:  {transe_params:>10,} 参数")
        print(f"  SimpleX: {simplex_params:>10,} 参数")
        print(f"  增长率:  {(simplex_params - transe_params) / transe_params * 100:.1f}%")


# ---- 模块测试 ----
if __name__ == "__main__":
    # 使用学术文献知识图谱数据训练模型
    data_path = os.path.join(os.path.dirname(__file__), "..", "auxiliary_files", "academic_kg_triples.csv")

    dataset = KnowledgeGraphDataset(data_path)
    dataset.print_statistics()

    # 训练配置（课程作业简化版）
    config = {
        'embedding_dim': 64,
        'learning_rate': 0.01,
        'margin': 1.0,
        'epochs': 100,
        'batch_size': 32,
        'eval_interval': 50,
        'save_dir': os.path.join(os.path.dirname(__file__), '..', 'saved_models')
    }

    trainer = Trainer(dataset, config)
    results = trainer.train()
    trainer.print_comparison()
