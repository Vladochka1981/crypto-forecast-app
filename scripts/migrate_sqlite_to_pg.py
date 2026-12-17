"""Миграция данных SQLite → PostgreSQL.

Использует async DatabaseRepository (два драйвера). Идемпотентно:
повторный запуск не создаёт дубликатов (ON CONFLICT DO NOTHING/UPDATE).

Запуск (из корня crypto-forecast-app/):
    python scripts/migrate_sqlite_to_pg.py

Переменные окружения (опционально):
    SQLITE_URL (default: sqlite:///data/crypto.db)
    PG_URL     (default: postgresql://crypto:crypto@localhost:5432/crypto)
"""
import asyncio
import logging
import os
import sys
from pathlib import Path

# Чтобы работал импорт app.* при запуске из корня
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.database_repository import DatabaseRepository

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("migrate")

SQLITE_URL = os.getenv("SQLITE_URL", "sqlite:///data/crypto.db")
PG_URL = os.getenv("PG_URL") or os.getenv("DB_URL") or "postgresql://crypto:crypto@localhost:5432/crypto"

# (table, columns, conflict_target)
TABLES = [
    ("klines",
     ["date", "open", "high", "low", "close", "volume"],
     "date"),
    ("fear_greed",
     ["date", "fear_greedy_value"],
     "date"),
    ("onchain_metrics",
     ["date", "hash_rate", "difficulty", "n_tx",
      "miners_revenue_btc", "trade_volume_btc"],
     "date"),
    ("macro_metrics",
     ["date", "SP500", "VIXCLS", "DCOILWTICO",
      "NASDAQQGLDI", "DFF", "GEPUCURRENT"],
     "date"),
    ("predictions",
     ["created_at", "model", "horizon", "anchor", "point",
      "lower", "upper", "is_stale", "q_used", "target_time",
      "is_updated", "alpha_t", "version"],
     None),  # id SERIAL — пропускаем, ON CONFLICT не нужен
    ("model_versions",
     ["id", "model_name", "version", "file_path", "is_active",
      "trained_at", "created_at", "metrics_snapshot",
      "dataset_fingerprint"],
     "model_name, version"),
    ("training_runs",
         ["model_version_id", "started_at", "finished_at", "status",
          "hyperparameters", "metrics", "dataset_fingerprint",
          "decision", "n_train", "n_val", "champion_run_id"],
         None),
        # -- новые таблицы (v2) --
        ("strategy_config",
         ["model_name", "horizon"],
         None),
        ("virtual_portfolio",
         ["balance", "updated_at"],
         None),
        ("virtual_trades",
         ["model_name", "horizon", "direction", "entry_price", "exit_price",
          "qty", "pnl", "status", "manual", "opened_at", "closed_at"],
         None),
        ("news",
         ["title", "link", "description", "categories", "pub_date", "created_at"],
         "link"),
    ]


async def migrate_table(src: DatabaseRepository, dst: DatabaseRepository,
                        table: str, cols: list[str], conflict: str | None) -> tuple[int, int]:
    # 1. Читаем из SQLite
    async with src._connect() as conn:
        rows = await src._fetchall(
            conn, f"SELECT {', '.join(cols)} FROM {table}",
        )
    n_src = len(rows)
    if n_src == 0:
        log.info("%s: 0 rows (skip)", table)
        return 0, 0

    # 2. Пишем в Postgres
    placeholders = ", ".join("?" for _ in cols)
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})"
    if conflict:
        # id (первичный ключ) не обновляем при конфликте — переносим явно
        skip = set(conflict.split(", ")) | {"id"}
        updates = ", ".join(
            f"{c}=EXCLUDED.{c}" for c in cols if c not in skip
        )
        sql += f" ON CONFLICT ({conflict}) DO UPDATE SET {updates}"
    else:
        sql += " ON CONFLICT DO NOTHING"

    records = [tuple(r[c] for c in cols) for r in rows]
    async with dst._connect() as conn:
        await dst._executemany(conn, sql, records)

    # 3. Считаем в Postgres
    async with dst._connect() as conn:
        row = await dst._fetchone(conn, f"SELECT COUNT(*) AS c FROM {table}")
    n_dst = int(row["c"]) if row else 0
    log.info("%s: src=%s → dst=%s (inserted/updated %s)", table, n_src, n_dst, n_src)
    return n_src, n_dst


async def main() -> int:
    log.info("SQLite: %s", SQLITE_URL)
    log.info("Postgres: %s", PG_URL)
    src = DatabaseRepository(db_url=SQLITE_URL)
    dst = DatabaseRepository(db_url=PG_URL)

    # Проверка подключения
    try:
        async with dst._connect():
            pass
    except Exception as e:
        log.error("Не удалось подключиться к Postgres: %s", e)
        return 1

    failures = 0
    for table, cols, conflict in TABLES:
        try:
            await migrate_table(src, dst, table, cols, conflict)
        except Exception:
            log.exception("Ошибка миграции таблицы %s — продолжаем", table)
            failures += 1

    if failures:
        log.warning("Миграция завершена с %d ошибками (пропущено таблиц)", failures)
    else:
        log.info("Миграция завершена.")

    # Выравниваем SERIAL-последовательность model_versions (id перенесены явно),
    # иначе следующая вставка без id наткнётся на занятый первичный ключ.
    try:
        async with dst._connect() as conn:
            await dst._fetchone(
                conn,
                "SELECT setval(pg_get_serial_sequence('model_versions','id'), "
                "COALESCE((SELECT MAX(id) FROM model_versions), 1))",
            )
    except Exception:
        log.exception("Не удалось выровнять sequence model_versions")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))