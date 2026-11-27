# -*- coding: utf-8 -*-
"""入库去重：同一份政策被重复抓取时，标出冗余副本并从检索中排除。

为什么需要：
    同一份文件常常有两个 URL（详情页 / 附件页 / 图解页），抓两次就有两条记录。
    实测同一部《关于调整本市失业保险金支付标准的通知》有 4 条记录，
    其中一条的 publish_date 还是错的（批量导入日期）。

为什么用「软删除」而不是 DELETE：
    直接删数据不可逆，而且重复副本里可能有一条正文更全。
    标记 dup_of 后只从检索里排除，原始数据还在，判断错了改回来即可。

判定规则（三条同时满足才算重复）：
    ① 归一化标题相同（复用 retrieve._norm_title，取书名号最内层）
    ② 发布日相差不超过 60 天（同一年发两次的可能性极低，跨年的一定不是重复）
    ③ 正文相似度够高（长度比 > 0.7，避免把「通知」和「政策问答」错并）

保留哪个：
    条款数多的 → 正文长的 → 发布日期新的（依次比较）

用法：
    python scripts/dedup_docs.py                 # 只报告，不改数据
    python scripts/dedup_docs.py --apply         # 真的标记
    python scripts/dedup_docs.py --apply --undo  # 撤销所有标记
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import date
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.services.retrieve import _norm_title  # noqa: E402

DATE_WINDOW_DAYS = 60
LEN_RATIO_MIN = 0.7

ENSURE_COL = """
ALTER TABLE documents ADD COLUMN IF NOT EXISTS dup_of bigint
"""


def _len_ratio(a: int, b: int) -> float:
    if not a or not b:
        return 0.0
    return min(a, b) / max(a, b)


def _score(row) -> tuple:
    """保留优先级：条款数 > 正文长度 > 发布日期新。"""
    return (row["n_clauses"], row["body_len"],
            row["publish_date"] or date.min)


async def main() -> int:
    ap = argparse.ArgumentParser(description="入库去重（默认只报告）")
    ap.add_argument("--apply", action="store_true", help="真的写 dup_of")
    ap.add_argument("--undo", action="store_true", help="清除所有 dup_of 标记")
    ap.add_argument("--window", type=int, default=DATE_WINDOW_DAYS)
    args = ap.parse_args()

    dsn = os.getenv("DATABASE_URL")
    conn = await asyncpg.connect(dsn, ssl="require" if "supabase" in dsn else None)
    try:
        await conn.execute(ENSURE_COL)

        if args.undo:
            n = await conn.execute("UPDATE documents SET dup_of = NULL WHERE dup_of IS NOT NULL")
            print(f"已撤销标记：{n}")
            return 0

        rows = await conn.fetch("""
            SELECT d.id, d.title, d.publish_date,
                   -- 不选 d.body：1367 篇正文约 7 MB，跨境链路会直接断连。
                   -- body_len 列是入库时算好的，缺失时用条款长度之和兜底。
                   coalesce(d.body_len,
                            (SELECT sum(length(c.content)) FROM clauses c
                              WHERE c.doc_id = d.id), 0) AS body_len,
                   (SELECT count(*) FROM clauses c WHERE c.doc_id = d.id) AS n_clauses
              FROM documents d
             WHERE d.dup_of IS NULL
             ORDER BY d.publish_date DESC NULLS LAST""")

        groups: dict[str, list] = {}
        for r in rows:
            key = _norm_title(r["title"])
            if len(key) < 8:          # 标题太短，归一化后不可靠，不参与
                continue
            groups.setdefault(key, []).append(r)

        dup_pairs = []   # (keep_id, drop_id, key, reason)
        for key, items in groups.items():
            if len(items) < 2:
                continue
            items = sorted(items, key=_score, reverse=True)
            keeper = items[0]
            for other in items[1:]:
                # ② 日期窗口
                a, b = keeper["publish_date"], other["publish_date"]
                ratio = _len_ratio(keeper["body_len"], other["body_len"])
                if a and b:
                    # 两边都有日期：超过窗口的一定是不同年份的版本，不能并
                    if abs((a - b).days) > args.window:
                        continue
                    if ratio < LEN_RATIO_MIN:
                        continue
                else:
                    # 日期缺失时没法判断是不是「同名不同年」，
                    # 只有正文长度几乎一致（>0.95）才敢认为是同一份
                    if ratio < 0.95:
                        continue
                dup_pairs.append((keeper, other, key))

        print(f"扫描 {len(rows)} 篇，归并出 {len(groups)} 组标题")
        print(f"判定为重复的副本：{len(dup_pairs)} 篇\n")
        if not dup_pairs:
            print("没有发现重复。")
            return 0

        print(f"{'保留':<24}{'丢弃':<8}{'标题'}")
        print("-" * 78)
        for keeper, other, key in dup_pairs[:30]:
            k = f"{keeper['id']}({keeper['n_clauses']}条)"
            o = f"{other['id']}({other['n_clauses']}条)"
            print(f"{k:<24}{o:<8}{key[:36]}")
        if len(dup_pairs) > 30:
            print(f"… 另有 {len(dup_pairs) - 30} 组")

        if not args.apply:
            print("\n这是检查模式，没有改数据。确认无误后加 --apply。")
            return 0

        async with conn.transaction():
            for keeper, other, _ in dup_pairs:
                await conn.execute(
                    "UPDATE documents SET dup_of = $1 WHERE id = $2",
                    keeper["id"], other["id"])

        kept = await conn.fetchval("SELECT count(*) FROM documents WHERE dup_of IS NULL")
        dropped = await conn.fetchval("SELECT count(*) FROM documents WHERE dup_of IS NOT NULL")
        print(f"\n✓ 已标记 {len(dup_pairs)} 篇为重复")
        print(f"  有效文档 {kept} 篇，排除 {dropped} 篇")
        print("\n注意：检索已按 dup_of IS NULL 过滤，被标记的不会再出现在结果里。")
        return 0
    finally:
        await conn.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
