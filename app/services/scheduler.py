"""Планировщик фоновых задач: сбор данных + еженедельное переобучение.

Async-версия: AsyncIOScheduler в том же event loop, что FastAPI.
Все вызовы db_repository — await.
"""
import asyncio
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from zoneinfo import ZoneInfo
from app.services.data_collector import data_collector
from app.services.external_data_collector import external_data_collector
from app.services.database_repository import db_repository
from app.services.att_gru_predictor import att_gru_predictor
from app.services.arimax_predictor import arimax_predictor
from app.services.news_collector import collect_news

logger = logging.getLogger(__name__)

scheduler = AsyncIOScheduler()
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Виртуальная торговля: фиксированный размер позиции и минимальный свободный депозит.
# Обе величины равны $1000 по ТЗ: новая сделка открывается, если свободного баланса
# хватает на одну сделку (в минус от депозита не уходим).
TRADE_SIZE = 1000.0          # размер каждой сделки, USD
MIN_FREE_BALANCE = 1000.0    # минимальный свободный остаток для новой сделки, USD

# Сериализует «проверку баланса + открытие сделки» (робот и ручные входы),
# чтобы два одновременных входа не ушли в минус из-за гонки.
_trade_lock = asyncio.Lock()


async def _update_aci():
    """Обновляет ACI (alpha_t) по наступившим фактам для обеих моделей."""
    try:
        pending = await db_repository.get_pending_predictions()
        if not pending:
            logger.info("scheduler: _update_aci — нет прогнозов для обновления")
            return

        n_updates = 0
        for row in pending:
            y_true = await db_repository.get_close_at(row["target_time"])
            if y_true is None:
                continue  # свеча ещё не закрыта, ждём следующего цикла

            q_used = row["q_used"]
            if q_used is None:
                await db_repository.mark_prediction_updated(row["id"])
                continue

            model = row["model"]
            h = row["horizon"]
            point = row["point"]

            if model == "attention_gru":
                att_gru_predictor.update_aci(h, y_true, point, q_used)
            elif model == "arimax_lstm":
                arimax_predictor.update_aci(h, y_true, point, q_used)

            await db_repository.mark_prediction_updated(row["id"])
            n_updates += 1

        logger.info("scheduler: _update_aci обновил %s прогнозов", n_updates)
    except Exception:
        logger.exception("scheduler: _update_aci failed")


async def _collect_klines(check_signal: bool = True):
    """Каждые 4 часа — свечи из Binance (incremental, save внутри).

    check_signal=False — для boot-запуска: только догнать данные и закрыть
    просроченные сделки, без открытия новой сделки по сигналу.
    """
    try:
        df, _, n = await data_collector.get_incremental()
        logger.info("scheduler: klines incremental: %s new rows", n)
        # Кэш price обновится при следующем /dashboard (TTL 60с)
        await _update_aci()
        await _update_virtual_trading()
        if check_signal:
            await _check_signal_and_open()
    except Exception:
        logger.exception("scheduler: collect_klines failed")

async def _open_trade(direction: str, manual: bool = False) -> dict:
    """Открывает виртуальную сделку BUY/SELL по текущей рыночной цене.

    Общая логика для авто-стратегии и ручного входа. Возвращает параметры сделки.
    """
    from datetime import datetime, timedelta, timezone as _tz
    from app.services.data_collector import data_collector

    # 1. Стратегия (модель + горизонт) для авто-закрытия
    strategy = await db_repository.get_strategy_config()
    if not strategy:
        raise RuntimeError("Стратегия не задана (strategy_config пуст)")
    model_name = strategy["model_name"]
    horizon = strategy["horizon"]

    # 2. Текущая цена (реальный вход по рынку) — вне критической секции
    current_price = await data_collector.get_current_price("BTCUSDT")

    FEE_RATE = 0.001        # 0.1% комиссия биржи
    SLIPPAGE = 0.0001       # 0.01% проскальзывание (совпадает с бэктестом)

    # 3. Критическая секция: проверка баланса + списание (атомарно по lock),
    #    чтобы два одновременных входа не ушли в минус из-за гонки.
    async with _trade_lock:
        balance = await db_repository.get_balance()
        if balance < MIN_FREE_BALANCE:
            raise RuntimeError(
                f"Недостаточно свободного депозита: {balance:.2f} < {MIN_FREE_BALANCE:.2f}")

        position_value = TRADE_SIZE

        if direction == "BUY":
            entry_price = current_price * (1 + SLIPPAGE)
        else:
            entry_price = current_price * (1 - SLIPPAGE)

        qty_gross = position_value / entry_price
        qty = qty_gross * (1 - FEE_RATE)
        new_balance = balance - position_value

        trade_id = await db_repository.open_virtual_trade(
            model_name, horizon, direction, entry_price, qty, new_balance,
            manual=manual,
        )

    # 4. Точный таймер закрытия: opened_at + horizon*4h
    close_at = datetime.now(_tz.utc) + timedelta(hours=horizon * 4)
    scheduler.add_job(
        _close_single_trade, "date", run_date=close_at,
        args=[trade_id], id=f"close_trade_{trade_id}",
        replace_existing=True, misfire_grace_time=300,
    )

    logger.info(
        "scheduler: Открыта сделка #%d %s h=%d (manual=%s). Вход: %.2f, Qty: %.6f, "
        "Баланс: %.2f, Закрытие: %s",
        trade_id, direction, horizon, manual, entry_price, qty, new_balance,
        close_at.astimezone().strftime("%H:%M:%S"),
    )

    return {
        "trade_id": trade_id,
        "direction": direction,
        "model_name": model_name,
        "horizon": horizon,
        "entry_price": entry_price,
        "qty": qty,
        "manual": manual,
        "close_at": close_at.isoformat(),
    }


async def _check_signal_and_open():
    """Вызывается после сбора свечи. Делает прогноз и открывает сделку, если сигнал BUY/SELL."""
    from app.services.orchestrator import orchestrator

    try:
        # 1. Свободный депозит: если меньше MIN_FREE_BALANCE — новую сделку не открываем
        balance = await db_repository.get_balance()
        if balance < MIN_FREE_BALANCE:
            return

        # 2. Читаем стратегию
        strategy = await db_repository.get_strategy_config()
        if not strategy:
            return
        model_name = strategy["model_name"]
        horizon = strategy["horizon"]

        # 3. Прогноз → сигнал
        pred = await orchestrator.predict(horizon=horizon, model=model_name)
        signal = pred["prediction"].get("signal", "HOLD")
        if signal not in ("BUY", "SELL"):
            return

        # 4. Открываем сделку
        await _open_trade(signal, manual=False)
    except Exception:
        logger.exception("scheduler: _check_signal_and_open failed")


async def open_manual_trade(direction: str) -> dict:
    """Принудительное ручное открытие сделки (BUY/SELL), игнорируя сигнал модели."""
    direction = (direction or "").upper()
    if direction not in ("BUY", "SELL"):
        raise ValueError("direction должен быть BUY или SELL")
    return await _open_trade(direction, manual=True)

async def _collect_external():
    """Раз в день — F&G, onchain, macro (incremental + save)."""
    try:
        fng, _, _ = await external_data_collector.get_fear_greed_incremental()
        if not fng.empty:
            n = await db_repository.save_fear_greed(fng)
            logger.info("scheduler: fng saved %s", n)

        onchain, _, _ = await external_data_collector.get_onchain_incremental()
        if not onchain.empty:
            n = await db_repository.save_onchain(onchain)
            logger.info("scheduler: onchain saved %s", n)

        macro, _, _ = await external_data_collector.get_fred_incremental()
        if not macro.empty:
            n = await db_repository.save_macro(macro)
            logger.info("scheduler: macro saved %s", n)
    except Exception:
        logger.exception("scheduler: collect_external failed")


def _retrain_weekly():
    """Еженедельное переобучение (subprocess, не блокирует веб).

    Синхронная (subprocess.run) — обёрнута в asyncio.to_thread,
    чтобы не блокировать event loop на 2.5ч.
    """
    try:
        logger.info("scheduler: weekly retrain started")
        result = subprocess.run(
            [sys.executable, "-m", "app.services.trainer.weekly", "--model", "both"],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=6 * 3600,
        )
        if result.returncode == 0:
            logger.info("scheduler: weekly retrain done")
        else:
            logger.error("scheduler: weekly retrain failed rc=%s", result.returncode)
            logger.error("scheduler: stderr: %s", result.stderr[-1000:])
    except subprocess.TimeoutExpired:
        logger.error("scheduler: weekly retrain TIMEOUT")
    except Exception:
        logger.exception("scheduler: weekly retrain failed")


async def _retrain_weekly_async():
    """Обёртка для AsyncIOScheduler: subprocess.run в отдельном потоке."""
    import asyncio
    await asyncio.to_thread(_retrain_weekly)


async def _cleanup_archive_monthly():
    """Раз в месяц — чистка старых моделей в archive/ (subprocess)."""
    import asyncio
    try:
        logger.info("scheduler: archive cleanup started")
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "scripts/cleanup_archive.py", "--days", "30"],
            cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0:
            logger.info("scheduler: archive cleanup done: %s",
                        result.stdout.strip()[-200:])
        else:
            logger.error("scheduler: archive cleanup failed: %s",
                         result.stderr[-500:])
    except Exception:
        logger.exception("scheduler: archive cleanup failed")


async def _update_virtual_trading():
    """Виртуальная торговля: закрывает просроченные сделки + сразу проверяет новый сигнал.

    Вызывается каждые 30 минут (fallback) и после сбора свечей.
    """
    from datetime import datetime, timezone as _tz
    from app.services.data_collector import data_collector

    try:
        open_trades = await db_repository.get_open_trades()
        if not open_trades:
            return  # нечего закрывать

        current_time = datetime.now(_tz.utc)
        for open_trade in open_trades:
            # Горизонт самой сделки (сохранён при открытии), а не текущей стратегии
            horizon = int(open_trade["horizon"])

            opened_at = datetime.fromisoformat(str(open_trade["opened_at"]))
            if opened_at.tzinfo is None:
                opened_at = opened_at.replace(tzinfo=_tz.utc)
            time_held = (current_time - opened_at).total_seconds() / 3600

            # Если прошло заданное время (h * 4 часа) — закрываем
            if time_held >= horizon * 4:
                await _close_single_trade(int(open_trade["id"]))
    except Exception:
        logger.exception("scheduler: _update_virtual_trading failed")


async def _close_single_trade(trade_id: int, force: bool = False) -> dict | None:
    """Закрывает конкретную сделку по текущей цене и возвращает капитал.

    Вызывается точным one-shot таймером (date job), fallback-опросом и
    ручным закрытием (force=True — немедленно, не дожидаясь горизонта).
    Возвращает параметры закрытия или None, если сделка не была закрыта.
    """
    from datetime import datetime, timezone as _tz
    from app.services.data_collector import data_collector

    try:
        trade = await db_repository.get_trade_by_id(trade_id)
        if not trade or trade["status"] != "OPEN":
            logger.info("scheduler: _close_single_trade #%d уже закрыта/не найдена", trade_id)
            return None

        # ★ Перепроверка горизонта (кроме ручного закрытия force=True)
        if not force:
            opened_at = datetime.fromisoformat(str(trade["opened_at"]))
            if opened_at.tzinfo is None:
                opened_at = opened_at.replace(tzinfo=_tz.utc)
            horizon_hours = float(trade["horizon"]) * 4
            time_held = (datetime.now(_tz.utc) - opened_at).total_seconds() / 3600
            if time_held < horizon_hours:
                from datetime import timedelta
                close_at = opened_at + timedelta(hours=horizon_hours)
                scheduler.add_job(
                    _close_single_trade, "date", run_date=close_at,
                    args=[trade_id], id=f"close_trade_{trade_id}",
                    replace_existing=True, misfire_grace_time=300,
                )
                logger.info("scheduler: _close_single_trade #%d ещё рано (%.1f/%.1f ч) — таймер переназначен",
                            trade_id, time_held, horizon_hours)
                return None

        direction = trade["direction"]
        entry_price = float(trade["entry_price"])
        qty = float(trade["qty"])

        FEE_RATE = 0.001
        SLIPPAGE = 0.0001

        current_price = await data_collector.get_current_price("BTCUSDT")

        # Цена выхода с проскальзыванием
        if direction == "BUY":
            exit_price = current_price * (1 - SLIPPAGE)
            pnl = (exit_price - entry_price) * qty
        else:  # SELL
            exit_price = current_price * (1 + SLIPPAGE)
            pnl = (entry_price - exit_price) * qty

        # Комиссия за выход
        fee_close = abs(exit_price * qty) * FEE_RATE
        net_pnl = pnl - fee_close

        # ★ Возврат замороженного капитала (position_value)
        # position_value = qty * entry_price / (1 - FEE_RATE)
        capital_used = (qty * entry_price) / (1 - FEE_RATE)

        # Критическая секция: перепроверка статуса + чтение баланса + запись
        # (атомарно по lock), чтобы два одновременных закрытия не вернули
        # капитал дважды (отсюда «лишняя тысяча» на балансе).
        async with _trade_lock:
            # ★ Повторная проверка статуса ВНУТРИ lock — защита от двойного закрытия
            trade_now = await db_repository.get_trade_by_id(trade_id)
            if not trade_now or trade_now["status"] != "OPEN":
                logger.info(
                    "scheduler: _close_single_trade #%d закрыта конкурентно — пропускаем",
                    trade_id,
                )
                return None
            balance = await db_repository.get_balance()
            new_balance = balance + capital_used + net_pnl
            await db_repository.close_virtual_trade(trade_id, exit_price, net_pnl, new_balance)

        # Снимаем отработанный one-shot таймер (если он ещё висит)
        try:
            scheduler.remove_job(f"close_trade_{trade_id}")
        except Exception:
            pass

        logger.info(
            "scheduler: Сделка #%d закрыта. Вход: %.2f, Выход: %.2f, "
            "PnL: %.2f, Капитал: %.2f, Баланс: %.2f",
            trade_id, entry_price, exit_price, net_pnl, capital_used, new_balance,
        )

        return {
            "trade_id": trade_id,
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl": net_pnl,
            "balance": new_balance,
        }
    except Exception:
        logger.exception("scheduler: _close_single_trade #%d failed", trade_id)
        return None


async def close_trade_manually(trade_id: int) -> dict:
    """Ручное закрытие сделки по текущей цене (игнорируя горизонт)."""
    result = await _close_single_trade(trade_id, force=True)
    if result is None:
        raise RuntimeError(f"Сделка #{trade_id} не найдена или уже закрыта")
    return result


async def _collect_news():
    """Сбор новостей из RSS Bits.media."""
    try:
        await collect_news()
    except Exception:
        logger.exception("scheduler: _collect_news failed")


def start_scheduler():
    """Регистрирует задачи и запускает AsyncIOScheduler."""
    
    # 1. Сбор свечей: строго каждые 4 часа, через 1 минуту после закрытия (00:01, 04:01, 08:01...)
    scheduler.add_job(_collect_klines, "cron", hour="0,4,8,12,16,20", minute=1, timezone=ZoneInfo("UTC"), id="klines",
                      max_instances=1, coalesce=True)
    
    # 2. Сбор внешних данных: раз в день в 03:00
    scheduler.add_job(_collect_external, "cron", hour=3, minute=0, timezone=ZoneInfo("UTC"), id="external",
                      max_instances=1, coalesce=True)
    
    # 3. Переобучение: воскресенье в 01:00 по МСК (Europe/Moscow)
    scheduler.add_job(_retrain_weekly_async, "cron", day_of_week="sun", hour=1, minute=0,
                      timezone=ZoneInfo("Europe/Moscow"),
                      id="retrain_weekly", max_instances=1, coalesce=True)
    
    # 4. Виртуальная торговля: каждые 30 минут (независимо от свечей)
    scheduler.add_job(_update_virtual_trading, "interval", minutes=30, id="virtual_trading",
                      max_instances=1, coalesce=True)

    # 5. Новости: сразу при старте, затем каждый час
    scheduler.add_job(_collect_news, "interval", hours=1, id="news",
                      next_run_time=datetime.now(timezone.utc),
                      max_instances=1, coalesce=True)

    # 6. Чистка старых моделей в archive/: 1-го числа месяца в 04:00 UTC
    scheduler.add_job(_cleanup_archive_monthly, "cron", day=1, hour=4, minute=0,
                      timezone=ZoneInfo("UTC"), id="archive_cleanup",
                      max_instances=1, coalesce=True)

    scheduler.start()
    logger.info("scheduler: started (klines 00:01/04:01..., external 03:00, retrain Sun 02:00, virtual_trading 30m, news 1h, archive_cleanup monthly)")

def stop_scheduler():
    """Останавливает Scheduler (вызывается из lifespan в main.py)."""
    scheduler.shutdown()
    logger.info("scheduler: stopped")