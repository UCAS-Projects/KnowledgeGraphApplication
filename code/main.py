# -*- coding: utf-8 -*-
"""
主程序入口
==========
功能：整合数据加载、模型训练、语义检索全部模块，
      实现学术文献知识图谱从构建到检索的完整流程。

运行方式：
    python main.py

技术路线：
    数据加载 → TransE & SimpleX模型训练 → 向量保存 → 语义检索演示

作者：研究生
日期：2026年4月
"""

import os
import sys

# 将code目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_load import KnowledgeGraphDataset
from train import Trainer
from retrieval import SemanticRetrieval


def print_banner():
    """打印程序标题横幅"""
    print("\n" + "=" * 70)
    print("   学术文献领域知识图谱语义检索系统")
    print("   基于TransE与SimpleX的知识表示学习")
    print("   研究生课程期末作业")
    print("=" * 70)


def step1_load_data(data_path):
    """
    第一步：加载学术文献知识图谱数据

    从CSV文件中读取学术领域三元组数据，构建实体和关系词典。
    数据包含论文、模型、作者、机构、研究任务等学术实体。
    """
    print("\n" + "▶" * 3 + " 第一步：数据加载与预处理 " + "◀" * 3)
    print("-" * 60)

    dataset = KnowledgeGraphDataset(data_path)
    dataset.print_statistics()

    return dataset


def step2_train_models(dataset, save_dir):
    """
    第二步：训练TransE与SimpleX模型

    同时训练两个知识图谱嵌入模型：
    - TransE（经典基线）：基于向量平移假设 h + r ≈ t
    - SimpleX（前沿改进）：引入自适应权重和混合注意力
    训练完成后保存嵌入向量，用于后续语义检索。
    """
    print("\n" + "▶" * 3 + " 第二步：模型训练与评估 " + "◀" * 3)
    print("-" * 60)

    # ---- 训练配置 ----
    config = {
        'embedding_dim': 64,       # 嵌入维度（课程作业简化版）
        'learning_rate': 0.01,     # 学习率
        'margin': 1.0,             # 间隔损失的γ
        'epochs': 200,             # 训练轮次
        'batch_size': 32,          # 批大小
        'num_neg': 1,              # 负采样数
        'norm': 1,                 # L1范数
        'eval_interval': 50,       # 评估间隔
        'save_dir': save_dir,      # 保存目录
        'device': 'cpu',           # 计算设备
        'seed': 42                 # 随机种子
    }

    trainer = Trainer(dataset, config)
    results = trainer.train()

    # 输出性能对比
    trainer.print_comparison()

    return trainer, results


def step3_semantic_retrieval(save_dir, dataset):
    """
    第三步：语义检索演示

    加载训练好的嵌入向量，执行多种语义检索任务，
    包括相似实体检索、尾实体预测、关系路径展示、实体类比。
    同时展示TransE和SimpleX的对比检索结果。
    """
    print("\n" + "▶" * 3 + " 第三步：语义检索演示 " + "◀" * 3)
    print("-" * 60)

    retrieval = SemanticRetrieval(save_dir)

    # ============================================================
    # 检索任务1：相似实体检索
    # 输入一个学术实体，找出语义空间中最相似的实体
    # ============================================================
    print("\n" + "★" * 3 + " 检索任务1：相似实体检索 " + "★" * 3)

    # 查询1：与"TransE"最相似的实体
    results = retrieval.find_similar_entities("TransE", top_k=8)
    retrieval.display_results(
        "查询: 与 'TransE' 最相似的实体", results, 'similarity'
    )

    # 查询2：与"知识图谱"最相似的实体
    results = retrieval.find_similar_entities("知识图谱", top_k=8)
    retrieval.display_results(
        "查询: 与 '知识图谱' 最相似的实体", results, 'similarity'
    )

    # 查询3：与"Antoine Bordes"最相似的实体
    results = retrieval.find_similar_entities("Antoine Bordes", top_k=5)
    retrieval.display_results(
        "查询: 与 'Antoine Bordes' 最相似的实体", results, 'similarity'
    )

    # ============================================================
    # 检索任务2：尾实体预测（链接预测）
    # 给定 (头实体, 关系, ?)，预测最可能的尾实体
    # ============================================================
    print("\n" + "★" * 3 + " 检索任务2：尾实体预测 " + "★" * 3)

    # 预测1：(TransE, 应用于, ?)
    results = retrieval.predict_tail_entity("TransE", "应用于", top_k=5)
    retrieval.display_results(
        "预测: (TransE, 应用于, ?)", results, 'distance'
    )

    # 预测2：(SimpleX, 改进自, ?)
    results = retrieval.predict_tail_entity("SimpleX", "改进自", top_k=5)
    retrieval.display_results(
        "预测: (SimpleX, 改进自, ?)", results, 'distance'
    )

    # 预测3：(知识图谱, 包含技术, ?)
    results = retrieval.predict_tail_entity("知识图谱", "包含技术", top_k=5)
    retrieval.display_results(
        "预测: (知识图谱, 包含技术, ?)", results, 'distance'
    )

    # ============================================================
    # 检索任务3：关系路径展示
    # 展示实体在知识图谱中的关联关系
    # ============================================================
    print("\n" + "★" * 3 + " 检索任务3：关系路径展示 " + "★" * 3)

    # 展示TransE的所有关系路径
    paths = retrieval.find_relation_paths("TransE", dataset.triples)
    print(f"\n实体 'TransE' 的关系路径:")
    print(f"  总连接数: {paths['total_connections']}")
    if paths['outgoing_relations']:
        print(f"\n  出边关系 (TransE → ...):")
        for edge in paths['outgoing_relations']:
            print(f"    TransE --[{edge['relation']}]--> {edge['target']}")
    if paths['incoming_relations']:
        print(f"\n  入边关系 (... → TransE):")
        for edge in paths['incoming_relations']:
            print(f"    {edge['source']} --[{edge['relation']}]--> TransE")

    # 展示SimpleX的所有关系路径
    paths = retrieval.find_relation_paths("SimpleX", dataset.triples)
    print(f"\n实体 'SimpleX' 的关系路径:")
    print(f"  总连接数: {paths['total_connections']}")
    if paths['outgoing_relations']:
        print(f"\n  出边关系 (SimpleX → ...):")
        for edge in paths['outgoing_relations']:
            print(f"    SimpleX --[{edge['relation']}]--> {edge['target']}")
    if paths['incoming_relations']:
        print(f"\n  入边关系 (... → SimpleX):")
        for edge in paths['incoming_relations']:
            print(f"    {edge['source']} --[{edge['relation']}]--> SimpleX")

    # ============================================================
    # 检索任务4：实体类比推理
    # A之于B，如同C之于?
    # ============================================================
    print("\n" + "★" * 3 + " 检索任务4：实体类比推理 " + "★" * 3)

    # 类比：TransE之于NIPS2013，如同SimpleX之于?
    print("\n类比: TransE 之于 NIPS2013，如同 SimpleX 之于 ?")
    analogy_results = retrieval.entity_analogy(
        "TransE", "NIPS2013", "SimpleX", top_k=5, model='simplex'
    )
    if analogy_results:
        print(f"  {'排名':<6} {'实体':<25} {'相似度':<12}")
        print(f"  {'-' * 45}")
        for rank, item in enumerate(analogy_results, 1):
            print(f"  {rank:<6} {item['entity']:<25} {item['similarity']:<12.4f}")


def main():
    """主函数：串联整个学术文献知识图谱语义检索流程"""
    print_banner()

    # ---- 路径配置 ----
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'auxiliary_files', 'academic_kg_triples.csv')
    save_dir = os.path.join(base_dir, '..', 'saved_models')

    # 确保数据文件存在
    if not os.path.exists(data_path):
        print(f"[错误] 数据文件不存在: {data_path}")
        print("请确保 auxiliary_files/academic_kg_triples.csv 文件已放置。")
        return

    # ---- 第一步：数据加载 ----
    dataset = step1_load_data(data_path)

    # ---- 第二步：模型训练 ----
    trainer, train_results = step2_train_models(dataset, save_dir)

    # ---- 第三步：语义检索 ----
    step3_semantic_retrieval(save_dir, dataset)

    # ---- 输出总结 ----
    print("\n" + "=" * 70)
    print("   程序运行完成！")
    print(f"   模型与向量已保存至: {os.path.abspath(save_dir)}")
    print(f"   训练总用时: {train_results['total_time']:.1f}秒")
    print("=" * 70)


if __name__ == "__main__":
    main()
