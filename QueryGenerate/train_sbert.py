#!/usr/bin/env python3
"""
train_sbert.py — 用 (查詢, 遊戲文本) 配對微調 all-MiniLM-L6-v2。建議在 Colab（開 GPU）執行。

  pip install -U sentence-transformers datasets
  python train_sbert.py --train data_out/train.jsonl --val-ir data_out/val_ir.json --out minilm-steam-v1

流程：
  1. 先用驗證集量「未微調」的基準分數（NDCG@10、MRR@10、Accuracy@k…）。
  2. 用 MultipleNegativesRankingLoss 訓練（批次內其他遊戲當負例）。
     BatchSamplers.NO_DUPLICATES：避免同一批次出現相同文本（同一款遊戲有多句查詢，會變成偽負例）。
  3. 訓練後再量一次驗證分數，並和基準比較；模型存到 --out。

注意：
  * 訓練用的 game_text 必須和 C 建 FAISS 索引時的文本完全一致（都是 doc_text）。
  * 之後建索引與查詢編碼都要 normalize_embeddings=True，IndexFlatIP 才等於 cosine。
  * 若驗證分數沒有比基準好，請保留未微調版本，並把它當作報告中的發現（不是失敗）。
"""
import argparse, json, random

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers


def keymetrics(res):
    """不同版本的 evaluator 回傳 float 或 dict；統一印出重點指標。"""
    if isinstance(res, dict):
        return {k: round(float(v), 4) for k, v in res.items()
                if any(t in k for t in ("ndcg@10", "mrr@10", "accuracy@1", "accuracy@5", "accuracy@10", "recall@10", "map@100"))}
    return {"score": round(float(res), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val-ir", required=True)
    ap.add_argument("--base-model", default="all-MiniLM-L6-v2"); ap.add_argument("--out", default="minilm-steam-v1")
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seq-len", type=int, default=256)
    a = ap.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    rows = [json.loads(l) for l in open(a.train, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["query"].strip() and r["game_text"].strip()]
    print(f"訓練配對 {len(rows)} 筆、{len({r['game_id'] for r in rows})} 款遊戲")
    ds = Dataset.from_dict({"anchor": [r["query"] for r in rows], "positive": [r["game_text"] for r in rows]})

    ir = json.load(open(a.val_ir, encoding="utf-8"))
    evaluator = InformationRetrievalEvaluator(
        queries=ir["queries"], corpus=ir["corpus"], relevant_docs={q: set(v) for q, v in ir["relevant_docs"].items()},
        mrr_at_k=[10], ndcg_at_k=[10], accuracy_at_k=[1, 5, 10], precision_recall_at_k=[10], map_at_k=[100],
        name="val", show_progress_bar=False)

    model = SentenceTransformer(a.base_model)
    model.max_seq_length = a.max_seq_len
    base = keymetrics(evaluator(model))
    print("【基準：未微調】", base)

    args = SentenceTransformerTrainingArguments(
        output_dir=f"{a.out}-checkpoints", num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
        learning_rate=a.lr, warmup_ratio=0.1, fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=20, save_strategy="no", report_to="none", seed=a.seed)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                                         loss=losses.MultipleNegativesRankingLoss(model))
    trainer.train()

    after = keymetrics(evaluator(model))
    print("\n【微調後】", after)
    print("\n=== 比較（微調後 − 基準）===")
    for k in after:
        if k in base:
            print(f"{k:45s} {base[k]:.4f} → {after[k]:.4f}  ({after[k] - base[k]:+.4f})")
    model.save(a.out)
    json.dump({"base": base, "after": after, "args": vars(a), "n_pairs": len(rows)},
              open(f"{a.out}/train_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n模型已存到 {a.out}/ ；請把整個資料夾交給 C 重新編碼並重建 FAISS。")


if __name__ == "__main__":
    main()
