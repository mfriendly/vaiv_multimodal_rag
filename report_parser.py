#!/usr/bin/env python3
import argparse
import json
import re
from collections import Counter
from pathlib import Path

NEWS_ITEM = re.compile(r"^-\s+\*\*(?P<title>.+?)\*\*\s*:\s*(?P<body>.*)$")
SRC_LINK = re.compile(r"\(출처:\s*\[(?P<name>[^\]]+)\]\((?P<url>https?://[^)]+)\)\s*\)\s*$")
SRC_PLAIN = re.compile(r"\(출처:\s*(?P<name>[^)\[]+?)\s*\)\s*$")
SNS_TITLE = re.compile(r"^\s*\d+\.\s+\*\*(?P<title>.+?)\*\*\s*$")
SNS_FIELD = re.compile(r"^\s*-\s+\*\*(?P<key>[^*]+?)\*\*\s*:\s*(?P<val>.*)$")
BARE_URL = re.compile(r"https?://[^\s)\]]+")
YT_ID = re.compile(r"(?:영상\s*ID|video[_ ]?id)\D{0,4}([A-Za-z0-9_-]{11})", re.I)
YT_URL = "https://www.youtube.com/watch?v="


def parse_news(text, max_items):
    items = []
    for line in text.splitlines():
        m = NEWS_ITEM.match(line.rstrip())
        if not m:
            continue
        title, body = m.group("title").strip(), m.group("body").strip()
        link = SRC_LINK.search(body)
        if link:
            source, url = link.group("name").strip(), link.group("url")
            body = body[: link.start()].strip()
        else:
            plain = SRC_PLAIN.search(body)
            source = plain.group("name").strip() if plain else ""
            url = ""
            if plain:
                body = body[: plain.start()].strip()
        items.append({"title": title, "summary": body, "source": source, "url": url})
    return items[:max_items]


def parse_sns(text, max_items):
    items, cur = [], None
    for line in text.splitlines():
        t = SNS_TITLE.match(line)
        if t:
            cur = {"title": t.group("title").strip(), "channel": "", "date": "",
                   "views": "", "summary": "", "url": ""}
            items.append(cur)
            continue
        if cur is None:
            continue
        f = SNS_FIELD.match(line)
        if not f:
            continue
        key, val = f.group("key").strip(), f.group("val").strip()
        if key == "영상 ID":
            cur["url"] = YT_URL + val
        elif key == "채널명":
            cur["channel"] = val
        elif key == "게시일":
            cur["date"] = val
        elif key == "조회수":
            cur["views"] = val
        elif key == "설명":
            cur["summary"] = val
    return items[:max_items]


def group_of(path):
    parts = Path(path).stem.split("_")
    return parts[1] if len(parts) > 2 else "?"


def scan(snapshot_dir, max_items, sample_chars, show_samples):
    paths = sorted(Path(snapshot_dir).glob("collection_*.json"))
    print(f"{'=' * 72}\nSCAN  dir={snapshot_dir}  files={len(paths)}\n{'=' * 72}")

    stat = {}
    zero_sns, zero_news = [], []
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        rep = d.get("reports", {})
        news_txt, sns_txt = rep.get("news") or "", rep.get("sns") or ""
        n_items = parse_news(news_txt, max_items)
        s_items = parse_sns(sns_txt, max_items)
        g = group_of(p)
        st = stat.setdefault(g, Counter())
        st["files"] += 1
        st["news_items"] += len(n_items)
        st["news_url"] += sum(1 for x in n_items if x["url"])
        st["sns_items"] += len(s_items)
        st["sns_url"] += sum(1 for x in s_items if x["url"])
        st["news_chars"] += len(news_txt)
        st["sns_chars"] += len(sns_txt)
        st["disaster_chars"] += len(rep.get("disaster") or "")
        st["news_bare_url"] += len(BARE_URL.findall(news_txt))
        st["sns_bare_url"] += len(BARE_URL.findall(sns_txt))
        st["sns_ytid"] += len(YT_ID.findall(sns_txt))
        if not s_items and len(sns_txt) > 50:
            zero_sns.append(p)
        if not n_items and len(news_txt) > 50:
            zero_news.append(p)

    print(f"\n{'group':12s} {'files':>6s} {'news':>6s} {'w/url':>6s} {'sns':>6s} {'w/url':>6s} "
          f"{'ytID':>6s} {'nchar':>7s} {'schar':>7s} {'dchar':>7s}")
    for g, st in sorted(stat.items()):
        f = st["files"]
        print(f"{g:12s} {f:6d} {st['news_items']:6d} {st['news_url']:6d} {st['sns_items']:6d} "
              f"{st['sns_url']:6d} {st['sns_ytid']:6d} {st['news_chars'] // f:7d} "
              f"{st['sns_chars'] // f:7d} {st['disaster_chars'] // f:7d}")
    print("\n(nchar/schar/dchar = mean chars per file for reports.news/sns/disaster)")
    print(f"\nparsed 0 news but text present: {len(zero_news)} files")
    print(f"parsed 0 sns  but text present: {len(zero_sns)} files")

    if show_samples:
        for label, group in (("NEWS", zero_news), ("SNS", zero_sns)):
            for p in group[:show_samples]:
                d = json.loads(p.read_text(encoding="utf-8"))
                key = "news" if label == "NEWS" else "sns"
                print(f"\n{'-' * 72}\nUNPARSED {label}  {p.name}\n{'-' * 72}")
                print((d["reports"].get(key) or "")[:sample_chars])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--news")
    ap.add_argument("--sns")
    ap.add_argument("--snapshot")
    ap.add_argument("--scan")
    ap.add_argument("--max-items", type=int, default=99)
    ap.add_argument("--sample-chars", type=int, default=900)
    ap.add_argument("--show-samples", type=int, default=2)
    a = ap.parse_args()

    if a.scan:
        scan(a.scan, a.max_items, a.sample_chars, a.show_samples)
        return

    news_txt = sns_txt = ""
    if a.snapshot:
        d = json.loads(Path(a.snapshot).read_text(encoding="utf-8"))
        news_txt = d["reports"].get("news") or ""
        sns_txt = d["reports"].get("sns") or ""
    if a.news:
        news_txt = Path(a.news).read_text(encoding="utf-8")
    if a.sns:
        sns_txt = Path(a.sns).read_text(encoding="utf-8")

    out = {"news": parse_news(news_txt, a.max_items), "sns": parse_sns(sns_txt, a.max_items)}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
