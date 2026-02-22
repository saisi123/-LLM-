"""
基于个性化重排序的LLM推荐系统流行度偏差消除
数据集: MovieLens-100k
模拟LLM推荐: 使用Sentence-BERT对电影标题编码，基于用户历史平均嵌入进行余弦相似度推荐
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import jensenshannon
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import requests
import zipfile
import io
import os

# 设置 HuggingFace 镜像（国内加速）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ----------------------------- 1. 数据准备 -----------------------------
print("正在下载 MovieLens-100k 数据集...")
url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
r = requests.get(url)
z = zipfile.ZipFile(io.BytesIO(r.content))
z.extractall("ml-100k")

# 加载数据
u_cols = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
users = pd.read_csv('ml-100k/ml-100k/u.user', sep='|', names=u_cols, encoding='latin-1')

i_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL',
          'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
          'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
          'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
items = pd.read_csv('ml-100k/ml-100k/u.item', sep='|', names=i_cols, encoding='latin-1')

r_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
ratings = pd.read_csv('ml-100k/ml-100k/u.data', sep='\t', names=r_cols, encoding='latin-1')

# 合并标题信息
ratings = pd.merge(ratings, items[['movie_id', 'title']], on='movie_id')

# 时间戳排序，划分训练/测试：每个用户留最后一次交互作为测试
ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
ratings = ratings.sort_values(['user_id', 'timestamp'])
train = ratings.groupby('user_id', group_keys=False).apply(lambda x: x.iloc[:-1]).reset_index(drop=True)
test = ratings.groupby('user_id', group_keys=False).apply(lambda x: x.iloc[-1:]).reset_index(drop=True)

# 过滤掉测试集中用户没有训练交互的情况
valid_users = set(train['user_id'].unique())
test = test[test['user_id'].isin(valid_users)]
train = train[train['user_id'].isin(valid_users)]

print(f"训练集大小: {len(train)}, 测试集大小: {len(test)}")

# ----------------------------- 2. 构建项目流行度 -----------------------------
# 使用训练集交互次数作为流行度
item_pop = train['movie_id'].value_counts().to_dict()
# 分桶：长尾(0~20%)、一般(20%~80%)、热门(80%~100%)
pop_values = np.array(list(item_pop.values()))
threshold_low = np.percentile(pop_values, 20)
threshold_high = np.percentile(pop_values, 80)

def get_pop_bucket(item_id):
    pop = item_pop.get(item_id, 0)
    if pop < threshold_low:
        return 0  # 长尾
    elif pop < threshold_high:
        return 1  # 一般
    else:
        return 2  # 热门

item_pop_bins = {item_id: get_pop_bucket(item_id) for item_id in items['movie_id']}
B = 3  # 3个桶

# ----------------------------- 3. 生成项目语义嵌入 (模拟LLM语义) -----------------------------
print("正在生成项目语义嵌入 (使用 Sentence-BERT)...")
model = SentenceTransformer('all-MiniLM-L6-v2')  # 轻量模型
item_titles = items['title'].tolist()
item_embeddings = model.encode(item_titles, show_progress_bar=True, convert_to_tensor=True)
item_id_to_idx = {row['movie_id']: idx for idx, row in items.iterrows()}
item_idx_to_id = {idx: row['movie_id'] for idx, row in items.iterrows()}

# ----------------------------- 4. 模拟LLM推荐器 -----------------------------
# 对于每个用户，用其训练历史项目的平均嵌入作为用户偏好向量，然后计算与所有项目的余弦相似度，得到初始推荐列表
print("正在生成初始推荐列表...")
user_history = train.groupby('user_id')['movie_id'].apply(list).to_dict()

# 预先计算所有项目嵌入矩阵 (n_items x dim)
item_emb_matrix = item_embeddings.cpu().numpy()
item_ids = items['movie_id'].values
item_id_to_emb = {item_id: item_emb_matrix[idx] for idx, item_id in enumerate(item_ids)}

# 存储每个用户的初始候选 (Top-100) 和相关性分数
initial_candidates = {}
initial_scores = {}
for user_id, hist_items in user_history.items():
    if len(hist_items) == 0:
        continue
    # 用户偏好向量 = 历史项目嵌入平均
    user_emb = np.mean([item_id_to_emb[iid] for iid in hist_items if iid in item_id_to_emb], axis=0)
    # 计算与所有项目的相似度
    sim = cosine_similarity([user_emb], item_emb_matrix)[0]
    # 排除历史项目
    mask = np.ones(len(item_ids), dtype=bool)
    for iid in hist_items:
        if iid in item_id_to_idx:
            mask[item_id_to_idx[iid]] = False
    sim = sim[mask]
    cand_indices = np.argsort(sim)[-100:][::-1]  # Top-100
    # 映射回原始项目ID
    original_indices = np.where(mask)[0][cand_indices]
    cand_items = [item_idx_to_id[idx] for idx in original_indices]
    cand_scores = sim[cand_indices].tolist()
    initial_candidates[user_id] = cand_items
    initial_scores[user_id] = {item: score for item, score in zip(cand_items, cand_scores)}

# ----------------------------- 5. 计算用户偏好分布 -----------------------------
def compute_user_pref_dist(user_id):
    hist_items = user_history[user_id]
    bins = [item_pop_bins[iid] for iid in hist_items if iid in item_pop_bins]
    if len(bins) == 0:
        return np.ones(B) / B  # 均匀分布
    counts = np.bincount(bins, minlength=B)
    return counts / counts.sum()

user_pref_dist = {uid: compute_user_pref_dist(uid) for uid in user_history.keys()}

# ----------------------------- 6. 重排序算法 -----------------------------
def rerank(candidate_items, relevance_scores, user_pref_dist, item_pop_bins, K=10, lambda_=0.3, B=3):
    """
    贪心重排序
    candidate_items: list of item ids
    relevance_scores: dict item_id -> score
    user_pref_dist: array (B,)
    item_pop_bins: dict item_id -> bucket
    K: final list size
    lambda_: trade-off
    B: number of popularity buckets
    """
    selected = []
    remaining = set(candidate_items)

    def list_distribution(items):
        if not items:
            return np.zeros(B)
        bins = [item_pop_bins[i] for i in items if i in item_pop_bins]
        if not bins:
            return np.zeros(B)
        counts = np.bincount(bins, minlength=B)
        return counts / counts.sum()

    def objective(items):
        if not items:
            return 0
        dist = list_distribution(items)
        # 避免零分布导致JS散度无穷大，加极小平滑
        dist = np.clip(dist, 1e-10, 1)
        user_dist = np.clip(user_pref_dist, 1e-10, 1)
        rel_sum = sum(relevance_scores.get(i, 0) for i in items)
        js_div = jensenshannon(user_dist, dist)
        return rel_sum - lambda_ * js_div

    for _ in range(K):
        best_item = None
        best_gain = -np.inf
        for item in remaining:
            new_list = selected + [item]
            gain = objective(new_list) - objective(selected)
            if gain > best_gain:
                best_gain = gain
                best_item = item
        if best_item is None:
            break
        selected.append(best_item)
        remaining.remove(best_item)
    return selected

# 对每个用户进行重排序，得到最终推荐列表
print("正在执行重排序...")
final_lists = {}
for user_id, cand_items in initial_candidates.items():
    if user_id not in user_pref_dist:
        continue
    rel_scores = initial_scores[user_id]
    pref = user_pref_dist[user_id]
    final_list = rerank(cand_items, rel_scores, pref, item_pop_bins, K=10, lambda_=0.3, B=3)
    final_lists[user_id] = final_list

# ----------------------------- 7. 评估 -----------------------------
# 测试集正例：每个用户最后一个交互项目
test_dict = test.groupby('user_id')['movie_id'].apply(list).to_dict()

def hit_at_k(rec_list, true_items, k):
    if not true_items:
        return 0
    return int(true_items[0] in rec_list[:k])

def ndcg_at_k(rec_list, true_items, k):
    if not true_items:
        return 0
    true_item = true_items[0]
    if true_item in rec_list[:k]:
        rank = rec_list[:k].index(true_item) + 1
        return 1.0 / np.log2(rank + 1)
    return 0

def gini_index(item_counts):
    values = np.array(list(item_counts.values()))
    if len(values) == 0 or values.sum() == 0:
        return 0
    values = values / values.sum()
    values = np.sort(values)
    n = len(values)
    # 简化公式
    gini = (2 * np.sum((np.arange(1, n+1) * values)) / n - (n+1)/n)
    return gini

def average_popularity_lift(rec_list, user_hist_items, item_pop):
    hist_pop = [item_pop.get(iid, 0) for iid in user_hist_items]
    if len(hist_pop) == 0:
        return 0
    avg_hist = np.mean(hist_pop)
    rec_pop = [item_pop.get(iid, 0) for iid in rec_list]
    avg_rec = np.mean(rec_pop)
    if avg_hist == 0:
        return 0
    return (avg_rec - avg_hist) / avg_hist

def coverage_at_k(rec_lists, k, total_items):
    all_recs = set()
    for rec in rec_lists.values():
        all_recs.update(rec[:k])
    return len(all_recs) / total_items

# 初始化统计变量
hit_10_base, ndcg_10_base = [], []
hit_10_rerank, ndcg_10_rerank = [], []
all_items = set(items['movie_id'])
base_rec_counts = defaultdict(int)
rerank_rec_counts = defaultdict(int)
user_ap_lifts_base, user_ap_lifts_rerank = [], []

for user_id in test_dict.keys():
    true_items = test_dict[user_id]
    if user_id not in initial_candidates or user_id not in final_lists:
        continue
    base_list = initial_candidates[user_id][:10]
    rerank_list = final_lists[user_id][:10]

    # 准确性
    hit_10_base.append(hit_at_k(base_list, true_items, 10))
    ndcg_10_base.append(ndcg_at_k(base_list, true_items, 10))
    hit_10_rerank.append(hit_at_k(rerank_list, true_items, 10))
    ndcg_10_rerank.append(ndcg_at_k(rerank_list, true_items, 10))

    # 计数用于基尼
    for item in base_list:
        base_rec_counts[item] += 1
    for item in rerank_list:
        rerank_rec_counts[item] += 1

    # APL
    hist_items = user_history.get(user_id, [])
    ap_base = average_popularity_lift(base_list, hist_items, item_pop)
    ap_rerank = average_popularity_lift(rerank_list, hist_items, item_pop)
    user_ap_lifts_base.append(ap_base)
    user_ap_lifts_rerank.append(ap_rerank)

# 计算平均指标
print("\n===== 评估结果 =====")
print(f"基线 HR@10: {np.mean(hit_10_base):.4f}")
print(f"重排序 HR@10: {np.mean(hit_10_rerank):.4f}")
print(f"基线 NDCG@10: {np.mean(ndcg_10_base):.4f}")
print(f"重排序 NDCG@10: {np.mean(ndcg_10_rerank):.4f}")
print(f"基线 Gini: {gini_index(base_rec_counts):.4f}")
print(f"重排序 Gini: {gini_index(rerank_rec_counts):.4f}")
print(f"基线 APL: {np.mean(user_ap_lifts_base):.4f}")
print(f"重排序 APL: {np.mean(user_ap_lifts_rerank):.4f}")
print(f"基线 Coverage@10: {coverage_at_k({uid: initial_candidates[uid] for uid in test_dict.keys()}, 10, len(all_items)):.4f}")
print(f"重排序 Coverage@10: {coverage_at_k(final_lists, 10, len(all_items)):.4f}")