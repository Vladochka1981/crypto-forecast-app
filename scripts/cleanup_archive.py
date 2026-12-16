#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Очистка старых версий моделей в archive/ (раз в месяц).

Удаляет директории data/models/{model}/archive/{model}_vYYYYMMDD_HHMM_{deploy,eval},
старше N дней, кроме текущего чемпиона (версия из deploy/comparison.json).

Запуск:
    python scripts/cleanup_archive.py --days 30
    python scripts/cleanup_archive.py --days 30 --dry-run
"""
import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODELS = ["attention_gru", "arimax_lstm"]
_VERSION_RE = re.compile(r"_v(\d{8})_(\d{4})_")


def parse_version_date(dirname: str):
    """Извлекает дату из имени директории вида ..._v20261129_1239_..."""
    m = _VERSION_RE.search(dirname)
    if not m:
        return None
    try:
        return datetime.strptime(
            f"{m.group(1)}{m.group(2)}", "%Y%m%d%H%M"
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def current_champion(model_dir: Path):
    """Текущий чемпион (version) из deploy/comparison.json, если есть."""
    cmp = model_dir / "deploy" / "comparison.json"
    if not cmp.exists():
        return None
    try:
        return json.loads(cmp.read_text(encoding="utf-8")).get("version")
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30,
                    help="Удалять версии старше N дней (default 30)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Только показать, что будет удалено")
    ap.add_argument("--models-dir", default="data/models")
    args = ap.parse_args()

    base = Path(args.models_dir)
    cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
    removed = 0
    kept = 0

    for model in MODELS:
        archive_dir = base / model / "archive"
        if not archive_dir.exists():
            continue
        champion = current_champion(base / model)
        for p in archive_dir.iterdir():
            if not p.is_dir():
                continue
            version_date = parse_version_date(p.name)
            if version_date is None:
                kept += 1
                continue
            # не трогаем текущего чемпиона
            if champion and champion in p.name:
                kept += 1
                continue
            if version_date < cutoff:
                if args.dry_run:
                    print(f"[dry-run] удалил бы: {p}")
                else:
                    shutil.rmtree(p, ignore_errors=True)
                    print(f"удалено: {p}")
                removed += 1
            else:
                kept += 1

    print(f"Готово: удалено {removed}, оставлено {kept} директорий в archive/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
