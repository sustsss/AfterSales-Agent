"""Small in-memory policy index. All policies and orders are fictional."""
from collections import Counter
from math import log
import re

POLICIES = {
    "C01": "取消订单：未发货的订单可申请取消，发货后请走退货流程。",
    "C02": "取消订单后，优惠券在有效期内退回原账户。",
    "R01": "退货：签收后七天内可申请，商品需保持完好。",
    "R02": "退货运费：质量问题由商家承担，其他情形请查看商品说明。",
    "F01": "退款到账时间：审核通过后，款项将在一至三个工作日原路退回。",
    "F02": "退款进度：在订单详情页的售后记录中查询审核状态。",
}


def tokens(text):
    # Chinese character bigrams, preserving Latin words and numbers.
    for word in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text.lower()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            yield from (word[i:i + 2] for i in range(len(word) - 1))


def bm25(query, docs, k1=1.5, b=0.75):
    counts = {key: Counter(tokens(doc)) for key, doc in docs.items()}
    lengths = {key: sum(tf.values()) for key, tf in counts.items()}
    avg = sum(lengths.values()) / max(1, len(counts)) or 1
    scores = Counter()
    for term in set(tokens(query)):
        df = sum(term in tf for tf in counts.values())
        idf = log(1 + (len(counts) - df + 0.5) / (df + 0.5))
        for key, tf in counts.items():
            if tf[term]:
                norm = 1 - b + b * lengths[key] / avg
                scores[key] += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * norm)
    return [key for key, _ in scores.most_common()]


def rrf(*rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for pos, key in enumerate(ranking, 1):
            scores[key] += 1 / (k + pos)
    return [key for key, _ in scores.most_common()]


class PolicyIndex:
    def __init__(self, models=None):
        self.models = models

    def search(self, query):
        sparse = bm25(query, POLICIES)
        if not self.models:
            return sparse[:2]
        dense = self.models.retrieve(query)
        candidates = rrf(sparse[:4], dense[:4])[:4]
        return self.models.rerank(query, candidates)[:2]


class LocalModels:
    """Optional local BGE bi-encoder and cross-encoder. No API keys."""
    def __init__(self, encoder_path, reranker_path):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.encoder = SentenceTransformer(encoder_path, local_files_only=True)
        self.ranker = CrossEncoder(reranker_path, local_files_only=True)
        self.keys = list(POLICIES)
        self.embeddings = self.encoder.encode(
            list(POLICIES.values()), normalize_embeddings=True
        )

    def retrieve(self, query):
        vec = self.encoder.encode(query, normalize_embeddings=True)
        scores = self.embeddings @ vec
        return [self.keys[i] for i in (-scores).argsort()]

    def rerank(self, query, candidates):
        pairs = [(query, POLICIES[key]) for key in candidates]
        scores = self.ranker.predict(pairs)
        return [key for _, key in sorted(zip(scores, candidates), reverse=True)]
