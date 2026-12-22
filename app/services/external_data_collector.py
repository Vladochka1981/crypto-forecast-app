"""
Сборщик внешних данных: ончейн (Blockchain.com), Fear & Greed (Alternative.me),
макро (FRED).

Задача модуля — доставить сырые данные из API. Заполнение пропусков (ffill),
ресемплинг и мерж с OHLCV выполняются в FeatureEngineer.
"""
import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp
import pandas as pd
from fredapi import Fred

from app.core.config import settings
from app.services.cache_manager import cache_manager

logger = logging.getLogger(__name__)

# FRED-серии
FRED_SERIES = {
    "SP500": "SP500",
    "VIXCLS": "VIXCLS",
    "DCOILWTICO": "DCOILWTICO",
    "NASDAQQGLDI": "NASDAQQGLDI",
    "DFF": "DFF",
    "GEPUCURRENT": "GEPUCURRENT",
}

# Blockchain.com chart names -> колонки
BLOCKCHAIN_CHARTS = {
    "hash-rate": "hash_rate",
    "difficulty": "difficulty",
    "n-transactions": "n_tx",
    "miners-revenue": "miners_revenue_btc",
    "trade-volume": "trade_volume_btc",
}

ONCHAIN_COLUMNS = [
    "date", "hash_rate", "difficulty", "n_tx",
    "miners_revenue_btc", "trade_volume_btc",
]
MACRO_COLUMNS = [
    "date", "SP500", "VIXCLS", "DCOILWTICO",
    "NASDAQQGLDI", "DFF", "GEPUCURRENT",
]


class ExternalDataCollector:
    """Сборщик ончейн- и макро-данных."""

    def __init__(self, timeout_seconds: int = 30):
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.fred = Fred(api_key=settings.fred_api_key) if settings.fred_api_key else None

    # ---------- Blockchain.com ----------

    async def _fetch_blockchain_chart(
        self,
        chart: str,
        start_date: str = "2020-01-01",
        chunk_days: int = 90,
        pause_seconds: float = 0.5,
    ) -> pd.DataFrame:
        """
        Загрузка одного chart из Blockchain.com чанками по chunk_days,
        чтобы API не сэмплировал данные (daily вместо ~4-days).
        Если данных нет — возвращает пустой DataFrame (не ошибка).
        """
        from datetime import datetime as dt
        from datetime import timedelta

        start = dt.strptime(start_date, "%Y-%m-%d")
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        col = BLOCKCHAIN_CHARTS.get(chart, chart)
        frames: list[pd.DataFrame] = []

        current = start
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            while current <= end:
                chunk_end = min(current + timedelta(days=chunk_days - 1), end)
                params = {
                    "start": int(current.timestamp()),
                    "end": int(chunk_end.timestamp()),
                    "format": "json",
                    "timezone": "UTC",
                }
                url = f"{settings.blockchain_api_url}/charts/{chart}"
                try:
                    async with session.get(url, params=params) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"{chart} {resp.status}")
                        data = await resp.json()
                    values = data.get("values", [])
                    if values:
                        df = pd.DataFrame(values)
                        df["date"] = pd.to_datetime(df["x"], unit="s", utc=True)
                        df = df.rename(columns={"y": col})[["date", col]]
                        frames.append(df)
                except Exception as e:
                    logger.warning(
                        f"Blockchain.com {chart} {current.date()}-{chunk_end.date()}: {e}"
                    )
                current = chunk_end + timedelta(days=1)
                if current <= end:
                    await asyncio.sleep(pause_seconds)

        if not frames:
            return pd.DataFrame(columns=["date", col])

        merged = pd.concat(frames, ignore_index=True)
        merged = merged.drop_duplicates(subset=["date"]).sort_values("date")
        return merged.reset_index(drop=True)

    async def _fetch_mempool_onchain(self) -> pd.DataFrame:
        """Fallback-источник ончейн-данных: mempool.space (бесплатный, без ключа).

        Возвращает DataFrame [date, hash_rate, difficulty] или пустой.
        hash_rate масштабируется в TH/s (как у Blockchain.com): avgHashrate (H/s) / 1e12.
        difficulty совпадает по масштабу с Blockchain.com (проверено).
        """
        url = "https://mempool.space/api/v1/mining/hashrate/1m"
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.warning("mempool.space: HTTP %s", resp.status)
                        return pd.DataFrame()
                    data = await resp.json()
        except Exception as e:
            logger.warning("mempool.space: ошибка: %s", e)
            return pd.DataFrame()

        rows = []
        for h in data.get("hashrates", []):
            ts = h.get("timestamp")
            val = h.get("avgHashrate")
            if ts is not None and val is not None:
                rows.append({
                    "date": pd.to_datetime(int(ts), unit="s", utc=True).floor("D"),
                    "hash_rate": float(val) / 1e12,  # H/s -> TH/s (масштаб Blockchain.com)
                })
        df = pd.DataFrame(rows)

        diff_rows = []
        for d in data.get("difficulty", []):
            ts = d.get("time")
            val = d.get("difficulty")
            if ts is not None and val is not None:
                diff_rows.append({
                    "date": pd.to_datetime(int(ts), unit="s", utc=True).floor("D"),
                    "difficulty": float(val),
                })
        if diff_rows:
            df_diff = pd.DataFrame(diff_rows)
            if df.empty:
                df = df_diff
            else:
                df = df.merge(df_diff, on="date", how="outer")
        if not df.empty:
            df = df.drop_duplicates(subset=["date"]).sort_values("date")
            df = df.reset_index(drop=True)
        return df

    async def _fetch_blockchair_onchain(self) -> pd.DataFrame:
        """Fallback-источник: n_tx, miners_revenue, trade_volume из Blockchair (бесплатно).

        Blockchair отдаёт текущий снимок за 24 часа (не историю), поэтому возвращает
        ОДНУ строку с сегодняшней датой. Масштабы приводятся к данным Blockchain.com:
          - n_tx: transactions_24h (прямое совпадение)
          - miners_revenue_btc: inflation_24h (сатоши) -> USD (как в старых данных)
          - trade_volume_btc: volume_24h (сатоши) -> BTC
        """
        url = "https://api.blockchair.com/bitcoin/stats"
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.warning("Blockchair: HTTP %s", resp.status)
                        return pd.DataFrame()
                    payload = await resp.json()
        except Exception as e:
            logger.warning("Blockchair: ошибка: %s", e)
            return pd.DataFrame()

        data = payload.get("data", {}) if isinstance(payload, dict) else {}
        today = pd.Timestamp.utcnow().floor("D")
        row = {"date": today}

        if data.get("transactions_24h") is not None:
            row["n_tx"] = float(data["transactions_24h"])

        inflation_sats = data.get("inflation_24h")
        price = data.get("market_price_usd")
        if inflation_sats is not None and price:
            # сатоши -> USD (соответствует старым данным Blockchain.com)
            row["miners_revenue_btc"] = float(inflation_sats) / 1e8 * float(price)

        return pd.DataFrame([row])

    async def get_onchain(self, force_refresh: bool = False) -> tuple[pd.DataFrame, bool]:
        """
        Полная загрузка всех ончейн-метрик.
        Возвращает сырые данные (без ffill).
        """
        cache_key = "external_onchain"

        async def loader() -> list[dict]:
            frames = []
            mempool_df: pd.DataFrame | None = None  # ленивый fallback (hash-rate, difficulty)
            blockchair_df: pd.DataFrame | None = None  # ленивый fallback (n_tx, revenue, volume)
            for chart in BLOCKCHAIN_CHARTS:
                df = await self._fetch_blockchain_chart(chart)
                if df.empty and chart in ("hash-rate", "difficulty"):
                    # Fallback: mempool.space (Blockchain.com недоступен)
                    if mempool_df is None:
                        mempool_df = await self._fetch_mempool_onchain()
                    col = BLOCKCHAIN_CHARTS[chart]
                    if not mempool_df.empty and col in mempool_df.columns:
                        df = mempool_df[["date", col]].dropna(subset=[col])
                        if not df.empty:
                            logger.info(
                                "Fallback mempool.space: %s (%d точек)", chart, len(df))
                elif df.empty and chart in ("n-transactions", "miners-revenue"):
                    # Fallback: Blockchair (Blockchain.com недоступен)
                    if blockchair_df is None:
                        blockchair_df = await self._fetch_blockchair_onchain()
                    col = BLOCKCHAIN_CHARTS[chart]
                    if not blockchair_df.empty and col in blockchair_df.columns:
                        df = blockchair_df[["date", col]].dropna(subset=[col])
                        if not df.empty:
                            logger.info(
                                "Fallback Blockchair: %s (%d точек)", chart, len(df))
                if not df.empty:
                    frames.append(df)
            if not frames:
                raise RuntimeError("Blockchain.com: все чарты вернули пустой ответ")
            merged = frames[0]
            for f in frames[1:]:
                merged = merged.merge(f, on="date", how="outer")
            # гарантируем все 5 колонок, даже если часть серий пустая
            for col in BLOCKCHAIN_CHARTS.values():
                if col not in merged.columns:
                    merged[col] = float("nan")
            merged = merged.sort_values("date").reset_index(drop=True)
            out = merged[ONCHAIN_COLUMNS].copy()
            out["date"] = out["date"].astype(str)
            return out.to_dict(orient="records")

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader, force_refresh=force_refresh,
        )
        df = pd.DataFrame(records)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df, is_stale

    async def get_onchain_incremental(
        self, force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, bool, int]:
        """
        Инкрементальная загрузка ончейн-метрик с перекрытием 7 дней
        (для компенсации задержек публикации разных чартов).
        """
        from app.services.database_repository import db_repository

        last_date = await db_repository.get_onchain_last_date()   # ★ await
        if last_date is None:
            df, is_stale = await self.get_onchain(force_refresh=force_refresh)
            return df, is_stale, len(df)

        start_date = (last_date - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        cache_key = "onchain_incremental"

        async def loader() -> list[dict]:
            frames = []
            mempool_df: pd.DataFrame | None = None  # ленивый fallback (hash-rate, difficulty)
            blockchair_df: pd.DataFrame | None = None  # ленивый fallback (n_tx, revenue, volume)
            for chart in BLOCKCHAIN_CHARTS:
                df = await self._fetch_blockchain_chart(
                    chart, start_date=start_date, chunk_days=90,
                )
                if df.empty and chart in ("hash-rate", "difficulty"):
                    if mempool_df is None:
                        mempool_df = await self._fetch_mempool_onchain()
                    col = BLOCKCHAIN_CHARTS[chart]
                    if not mempool_df.empty and col in mempool_df.columns:
                        df = mempool_df[["date", col]].dropna(subset=[col])
                elif df.empty and chart in ("n-transactions", "miners-revenue"):
                    if blockchair_df is None:
                        blockchair_df = await self._fetch_blockchair_onchain()
                    col = BLOCKCHAIN_CHARTS[chart]
                    if not blockchair_df.empty and col in blockchair_df.columns:
                        df = blockchair_df[["date", col]].dropna(subset=[col])
                if not df.empty:
                    frames.append(df)
            if not frames:
                return []
            merged = frames[0]
            for f in frames[1:]:
                merged = merged.merge(f, on="date", how="outer")
            for col in BLOCKCHAIN_CHARTS.values():
                if col not in merged.columns:
                    merged[col] = float("nan")
            merged = merged.sort_values("date").reset_index(drop=True)
            out = merged[ONCHAIN_COLUMNS].copy()
            out["date"] = out["date"].astype(str)
            return out.to_dict(orient="records")

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader,
            force_refresh=force_refresh,
            ttl_seconds=6 * 3600,
        )
        new_df = pd.DataFrame(records)
        if not new_df.empty:
            new_df["date"] = pd.to_datetime(new_df["date"], utc=True)
        return new_df, is_stale, len(new_df)

    # ---------- Alternative.me (Fear & Greed) ----------

    async def get_fear_greed(self, force_refresh: bool = False) -> tuple[pd.DataFrame, bool]:
        """Fear & Greed Index (вся история)."""
        cache_key = "external_fear_greed"

        async def loader() -> list[dict]:
            url = f"{settings.alternative_api_url}/fng/"
            params = {"limit": 0, "format": "json"}
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Alternative.me: {resp.status}")
                    data = await resp.json()
            rows = data.get("data", [])
            if not rows:
                raise RuntimeError("Alternative.me: пустой ответ")
            out = []
            for r in rows:
                out.append({
                    "date": pd.to_datetime(int(r["timestamp"]), unit="s", utc=True).isoformat(),
                    "fear_greedy_value": int(r["value"]),
                })
            return out

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader, force_refresh=force_refresh,
        )
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.sort_values("date").reset_index(drop=True), is_stale

    async def get_fear_greed_incremental(
        self, force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, bool, int]:
        """Инкрементальная загрузка Fear & Greed: только после max(date) в БД."""
        from app.services.database_repository import db_repository

        last_date = await db_repository.get_fear_greed_last_date()   # ★ await
        if last_date is None:
            df, is_stale = await self.get_fear_greed(force_refresh=force_refresh)
            return df, is_stale, len(df)

        cache_key = "fear_greed_incremental"

        async def loader() -> list[dict]:
            # Alternative.me не поддерживает фильтр по дате — качаем всё
            url = f"{settings.alternative_api_url}/fng/"
            params = {"limit": 0, "format": "json"}
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Alternative.me: {resp.status}")
                    data = await resp.json()
            rows = data.get("data", [])
            if not rows:
                return []
            out = []
            for r in rows:
                d = pd.to_datetime(int(r["timestamp"]), unit="s", utc=True)
                if d >= last_date - pd.Timedelta(days=3):
                    out.append({
                        "date": d.isoformat(),
                        "fear_greedy_value": int(r["value"]),
                    })
            return out

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader,
            force_refresh=force_refresh,
            ttl_seconds=6 * 3600,
        )
        new_df = pd.DataFrame(records)
        if not new_df.empty:
            new_df["date"] = pd.to_datetime(new_df["date"], utc=True)
        return new_df, is_stale, len(new_df)

    # ---------- FRED ----------

    def _fetch_fred_one(
        self, series_id: str, start_date: str, end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Синхронная загрузка одной FRED-серии (fredapi синхронный)."""
        if self.fred is None:
            raise RuntimeError("FRED_API_KEY не задан в .env")
        end_date = end_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        s = self.fred.get_series(
            series_id, observation_start=start_date, observation_end=end_date,
        )
        if s is None or s.empty:
            raise RuntimeError(f"FRED {series_id}: пустой ответ")
        df = pd.DataFrame({"date": s.index, series_id: s.values}).dropna()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.reset_index(drop=True)

    async def get_fred(
        self, start_date: str = "2020-01-01", force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, bool]:
        """
        Полная загрузка всех FRED-серий.
        Возвращает сырые данные (без ffill).
        """
        cache_key = f"external_fred_{start_date}"

        async def loader() -> list[dict]:
            loop = asyncio.get_running_loop()
            results = await asyncio.gather(*[
                loop.run_in_executor(None, self._fetch_fred_one, sid, start_date)
                for sid in FRED_SERIES.values()
            ], return_exceptions=True)
            frames = [
                r for r in results
                if isinstance(r, pd.DataFrame) and not r.empty
            ]
            if not frames:
                raise RuntimeError("FRED: все серии вернули пустой ответ")
            merged = frames[0]
            for f in frames[1:]:
                merged = merged.merge(f, on="date", how="outer")
            for sid in FRED_SERIES.values():
                if sid not in merged.columns:
                    merged[sid] = float("nan")
            merged = merged.sort_values("date").reset_index(drop=True)
            out = merged[MACRO_COLUMNS].copy()
            out["date"] = out["date"].astype(str)
            return out.to_dict(orient="records")

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader, force_refresh=force_refresh,
        )
        df = pd.DataFrame(records)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        return df, is_stale

    async def get_fred_incremental(
        self, force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, bool, int]:
        """Инкрементальная загрузка FRED с перекрытием 45 дней (чтобы ловить месячные серии, напр. GEPUCURRENT)."""
        from app.services.database_repository import db_repository

        last_date = await db_repository.get_macro_last_date()   # ★ await
        if last_date is None:
            df, is_stale = await self.get_fred(force_refresh=force_refresh)
            return df, is_stale, len(df)

        start_date = (last_date - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        cache_key = "fred_incremental"

        async def loader() -> list[dict]:
            loop = asyncio.get_running_loop()
            results = await asyncio.gather(*[
                loop.run_in_executor(None, self._fetch_fred_one, sid, start_date)
                for sid in FRED_SERIES.values()
            ], return_exceptions=True)
            frames = [
                r for r in results
                if isinstance(r, pd.DataFrame) and not r.empty
            ]
            if not frames:
                return []
            merged = frames[0]
            for f in frames[1:]:
                merged = merged.merge(f, on="date", how="outer")
            for sid in FRED_SERIES.values():
                if sid not in merged.columns:
                    merged[sid] = float("nan")
            merged = merged.sort_values("date").reset_index(drop=True)
            out = merged[MACRO_COLUMNS].copy()
            out["date"] = out["date"].astype(str)
            return out.to_dict(orient="records")

        records, is_stale = await cache_manager.get_or_load_async(
            cache_key, loader,
            force_refresh=force_refresh,
            ttl_seconds=12 * 3600,
        )
        new_df = pd.DataFrame(records)
        if not new_df.empty:
            new_df["date"] = pd.to_datetime(new_df["date"], utc=True)
        return new_df, is_stale, len(new_df)

    # ---------- агрегатор ----------

    async def get_all_external(
        self, start_date: str = "2020-01-01", force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Все внешние данные, смерженные по date (outer join).
        Без ffill — это делает FeatureEngineer.
        """
        onchain, s1 = await self.get_onchain(force_refresh)
        fng, s2 = await self.get_fear_greed(force_refresh)
        fred, s3 = await self.get_fred(start_date, force_refresh)

        merged = onchain.merge(fng, on="date", how="outer")
        merged = merged.merge(fred, on="date", how="outer")
        merged = merged.sort_values("date").reset_index(drop=True)

        stale_flags = {"onchain": s1, "fear_greed": s2, "fred": s3}
        return merged, stale_flags


# Глобальный экземпляр
external_data_collector = ExternalDataCollector()