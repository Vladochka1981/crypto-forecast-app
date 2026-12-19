import logging
import math
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.core.config import settings
from app.services.orchestrator import orchestrator

from fastapi.responses import StreamingResponse
import io
import csv

logger = logging.getLogger(__name__)
router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


def _sanitize_nan(obj):
    """Рекурсивно заменяет NaN/Inf на None."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nan(v) for v in obj]
    return obj


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Главная страница — отдаёт HTML-шаблон дашборда."""
    return templates.TemplateResponse(
        request=request, name="index.html", context={},
    )


@router.get("/predict")
async def predict(horizon: int = 6, model: str = "attention_gru", version: str | None = None):
    """Прогноз на один горизонт выбранной моделью (точечная оценка + интервал + сигнал)."""
    try:
        result = await orchestrator.predict(horizon=horizon, model=model, version=version)
        encoded = jsonable_encoder(result)
        sanitized = _sanitize_nan(encoded)
        return JSONResponse(sanitized)
    except Exception as e:
        logger.exception("Ошибка в /predict")
        return JSONResponse({"error": str(e)}, status_code=500)
    
    
@router.get("/dashboard")
async def dashboard(model: str | None = None):
    """Сводные данные дашборда: цена, F&G, статус источников, стратегия, метрики."""
    try:
        # ★ Очищаем кэш дашборда перед каждым запросом
        from app.services.cache_manager import cache_manager
        cache_manager.invalidate("dashboard")
        
        data = await orchestrator.get_dashboard(model=model)
        return JSONResponse(_sanitize_nan(jsonable_encoder(data)))
    except Exception as e:
        logger.exception("Ошибка в /dashboard")
        return JSONResponse({"error": str(e)}, status_code=500)

@router.get("/strategy")
async def get_strategy():
    """Текущая торговая стратегия (model_name, horizon) из strategy_config."""
    from app.services.database_repository import db_repository
    cfg = await db_repository.get_strategy_config()
    if not cfg:
        return JSONResponse({"model_name": None, "horizon": None})
    return JSONResponse(cfg)

@router.post("/strategy")
async def set_strategy(model_name: str, horizon: int):
    """Задать торговую стратегию вручную (перезаписывает strategy_config)."""
    from app.services.database_repository import db_repository
    if model_name not in ("attention_gru", "arimax_lstm"):
        return JSONResponse({"error": "Неизвестная модель"}, status_code=400)
    if horizon not in (1, 3, 6, 12, 18):
        return JSONResponse({"error": "Неизвестный горизонт"}, status_code=400)
    await db_repository.set_strategy_config(model_name, horizon)
    return JSONResponse({"status": "ok", "model_name": model_name, "horizon": horizon})
    
@router.get("/metrics")
async def metrics():
    """Метрики качества champion-моделей и история переобучений."""
    try:
        data = await orchestrator.get_metrics()
        return JSONResponse(_sanitize_nan(jsonable_encoder(data)))
    except Exception as e:
        logger.exception("Ошибка в /metrics")
        return JSONResponse({"error": str(e)}, status_code=500)
    
@router.get("/predict_all")
async def predict_all(model: str = "attention_gru", version: str | None = None):
    """Прогнозы по всем пяти горизонтам одной моделью (для дашборда)."""
    try:
        result = await orchestrator.predict_all_horizons(model=model, version=version)
        return JSONResponse(_sanitize_nan(jsonable_encoder(result)))
    except Exception as e:
        logger.exception("Ошибка в /predict_all")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/chart_data")
async def chart_data():
    """Только свечи для графика (без прогноза) — быстро, для мгновенной отрисовки."""
    from app.services.feature_engineer import feature_engineer
    try:
        chart_df = feature_engineer.build_features_for_chart(limit=200)
        return JSONResponse(_sanitize_nan(jsonable_encoder(chart_df.to_dict(orient="records"))))
    except Exception as e:
        logger.exception("Ошибка в /chart_data")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/current_price")
async def current_price():
    """Текущая рыночная цена BTCUSDT (живой тикер Binance, по запросу)."""
    from app.services.data_collector import data_collector
    from datetime import datetime, timezone
    try:
        price = await data_collector.get_current_price("BTCUSDT")
        return JSONResponse({
            "symbol": "BTCUSDT",
            "price": price,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    except Exception as e:
        logger.exception("Ошибка в /current_price")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/trade/manual")
async def trade_manual(direction: str):
    """Принудительное ручное открытие сделки (BUY/SELL), игнорируя сигнал модели."""
    from app.services.scheduler import open_manual_trade
    try:
        result = await open_manual_trade(direction)
        return JSONResponse({"status": "ok", **result})
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except Exception as e:
        logger.exception("Ошибка в /trade/manual")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/trade/close")
async def trade_close(trade_id: int):
    """Ручное закрытие открытой сделки по текущей цене (игнорируя горизонт)."""
    from app.services.scheduler import close_trade_manually
    try:
        result = await close_trade_manually(trade_id)
        return JSONResponse({"status": "ok", **result})
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except Exception as e:
        logger.exception("Ошибка в /trade/close")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/versions")
def versions():
    """Список версий для UI (из archive/) — только с aci_state.json."""
    import json
    out = {"attention_gru": [], "arimax_lstm": []}
    for mn in out:
        base = Path(settings.models_dir) / mn / "archive"
        if not base.exists():
            continue
        for p in sorted(base.iterdir(), reverse=True):
            if not (p.is_dir() and p.name.startswith(mn + "_v")):
                continue
            
            # Читаем metadata один раз
            meta_path = p / "metadata.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
                
            # ★ фильтр: только версии с aci_state.json
            if not meta.get("has_aci", False):
                continue
                
            version = p.name[len(mn) + 1:]
            # ★ только deploy-версии (eval — внутренняя, для сравнения)
            if "_eval" in version:
                continue
            metrics = meta.get("metrics", {})
            out[mn].append({"version": version, "metrics": metrics})
            
    return JSONResponse(_sanitize_nan(jsonable_encoder(out)))

@router.get("/comparison")
def comparison(model: str = "attention_gru"):
    """Последний comparison.json (лог сравнения при переобучении)."""
    import json
    deploy_dir = Path(settings.models_dir) / model / "deploy"
    cmp_path = deploy_dir / "comparison.json"
    if not cmp_path.exists():
        return JSONResponse({"error": "comparison.json не найден"}, status_code=404)
    try:
        return JSONResponse(json.loads(cmp_path.read_text(encoding="utf-8")))
    except Exception as e:
        logger.exception("Ошибка в /comparison")
        return JSONResponse({"error": str(e)}, status_code=500)
    
@router.get("/debug_cache")
def debug_cache():
    """Служебное состояние кэша (ключи, статус, возраст) — для отладки."""
    from app.services.cache_manager import cache_manager
    return JSONResponse({
        "price_status": cache_manager.last_status("price"),
        "price_age": cache_manager.last_age_seconds("price"),
        "memory_keys": list(cache_manager._memory.keys()),
        "memory_timestamps": {k: v.get("timestamp") for k, v in cache_manager._memory.items()},
    })

@router.get("/backtest")
def backtest(model: str = "attention_gru", version: str | None = None):
    """Читает backtest.json для deploy (или archive/vX_deploy для version)."""
    import json
    base = Path(settings.models_dir) / model
    if version:
        bt_path = base / "archive" / f"{model}_{version}" / "backtest.json"
    else:
        bt_path = base / "deploy" / "backtest.json"
    if not bt_path.exists():
        return JSONResponse({"error": "backtest.json не найден"}, status_code=404)
    return JSONResponse(json.loads(bt_path.read_text(encoding="utf-8")))

_retrain_task = None

@router.post("/retrain")
async def trigger_retrain(model: str = "all"):
    """Запуск переобучения моделей вручную (фоновый таск)."""
    global _retrain_task
    if _retrain_task and not _retrain_task.done():
        return JSONResponse({"status": "already_running", "message": "Переобучение уже идёт"}, status_code=409)

    from app.services.scheduler import _retrain_weekly_async
    import asyncio

    async def run_retrain():
        try:
            await _retrain_weekly_async()
            logger.info("Ручное переобучение завершено")
        except Exception as e:
            logger.exception("Ошибка при ручном переобучении: %s", e)

    _retrain_task = asyncio.create_task(run_retrain())
    return JSONResponse({"status": "started", "message": "Переобучение запущено"})

@router.get("/export_predictions")
async def export_predictions():
    """
    Выгружает все предсказания из БД в CSV.
    """
    # Получаем данные из БД (нужно узнать, как они называются)
    # Предположим, у тебя есть метод get_all_predictions()
    # Если нет — используй SQL-запрос через db_repository
    from app.services.database_repository import db_repository

    async with db_repository._connect() as conn:
        rows = await db_repository._fetchall(
            conn, "SELECT * FROM predictions ORDER BY created_at DESC"
        )

    # Формируем CSV в памяти
    output = io.StringIO()
    writer = csv.writer(output, delimiter=';')  # ; — чтобы Excel правильно открывал русский

    # Заголовки
    if rows:
        headers = list(rows[0].keys())
        writer.writerow(headers)
        for row in rows:
            writer.writerow([row[h] for h in headers])
    else:
        writer.writerow(["Нет данных"])

    output.seek(0)
    
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"}
    )
    
@router.get("/virtual_portfolio")
async def get_virtual_portfolio():
    """Виртуальный счёт: баланс, открытые позиции, история сделок."""
    from app.services.database_repository import db_repository

    balance = await db_repository.get_balance()
    open_trades = await db_repository.get_open_trades()
    history = await db_repository.get_closed_trades(limit=20)

    return JSONResponse({
        "balance": balance,
        "open_trades": open_trades,
        "history": history
    })
    
@router.get("/export_trades")
async def export_trades():
    """Скачивает историю виртуальных сделок в формате CSV."""
    import io
    from fastapi.responses import StreamingResponse
    from app.services.database_repository import db_repository

    rows = await db_repository.get_all_trades(order_desc=True)

    output = io.StringIO()
    output.write("id,model,horizon,direction,entry_price,exit_price,qty,pnl,status,opened_at,closed_at\n")
    for r in rows:
        pnl = r["pnl"] if r["pnl"] is not None else ""
        exit_p = r["exit_price"] if r["exit_price"] is not None else ""
        closed = r["closed_at"] if r["closed_at"] else ""
        output.write(f"{r['id']},{r['model_name']},{r['horizon']},{r['direction']},{r['entry_price']},{exit_p},{r['qty']},{pnl},{r['status']},{r['opened_at']},{closed}\n")

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=virtual_trades.csv"}
    )

@router.get("/export_features")
async def export_features(model: str = "arimax_lstm", limit: int = 300):
    """Скачивает текущий датасет признаков (как его видит predict) в CSV."""
    import pandas as pd
    from starlette.concurrency import run_in_threadpool
    from app.services.predictor import model_predictor
    from app.services.feature_engineer import feature_engineer

    resolved = model if model in ("attention_gru", "arimax_lstm") else "arimax_lstm"
    try:
        predictor = model_predictor.get_predictor(resolved, None)
        features = await run_in_threadpool(
            feature_engineer.build_features,
            limit=limit,
            winsor_params=predictor.winsor_params,
            n_keep=limit,
        )
    except Exception as e:
        logger.exception("Ошибка в /export_features")
        return JSONResponse({"error": str(e)}, status_code=500)

    if not isinstance(features, pd.DataFrame):
        return JSONResponse({"error": "build_features вернул не DataFrame"}, status_code=500)

    out = features.copy()
    if "date" in out.columns:
        try:
            out["date"] = pd.to_datetime(out["date"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            pass

    csv_buf = io.StringIO()
    out.to_csv(csv_buf, index=False, sep=";")
    csv_buf.seek(0)
    return StreamingResponse(
        iter([csv_buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=features_{resolved}_{limit}.csv"},
    )
    
@router.get("/virtual_equity")
async def get_virtual_equity():
    """Кривая капитала (equity curve) по закрытым сделкам."""
    from app.services.database_repository import db_repository

    rows = await db_repository.get_all_trades(order_desc=False)

    INITIAL = 10000.0
    # только закрытые сделки, в хронологическом порядке закрытия
    closed = [r for r in rows if r["status"] == "CLOSED" and r["closed_at"]]
    closed.sort(key=lambda r: r["closed_at"])

    equity = INITIAL
    points = []

    # стартовая точка — начальный капитал до первой сделки
    if rows:
        points.append({"time": str(rows[0]["opened_at"]).replace(" ", "T") + "Z", "value": INITIAL})

    # каждое закрытие двигает кривую на чистый PnL сделки
    for r in closed:
        pnl = float(r["pnl"]) if r["pnl"] is not None else 0.0
        equity += pnl
        points.append({"time": str(r["closed_at"]).replace(" ", "T") + "Z", "value": round(equity, 2)})

    return JSONResponse(points)

@router.get("/virtual_markers")
async def get_virtual_markers():
    """Маркеры входов/выходов сделок для наложения на график."""
    from app.services.database_repository import db_repository

    rows = await db_repository.get_all_trades(order_desc=False)

    markers = []
    for r in rows:
        # Точка входа
        markers.append({
            "time": str(r["opened_at"]).replace(" ", "T") + "Z",
            "price": r["entry_price"],
            "type": "entry",
            "direction": r["direction"]
        })
        # Точка выхода (если закрыта)
        if r["closed_at"]:
            markers.append({
                "time": str(r["closed_at"]).replace(" ", "T") + "Z",
                "price": r["exit_price"],
                "type": "exit",
                "direction": r["direction"]
            })
    return JSONResponse(markers)


@router.get("/news")
async def get_news():
    """Лента новостей (RSS Bits.media) + статистика."""
    from app.services.database_repository import db_repository
    try:
        feed = await db_repository.get_news(limit=9)
        stats = await db_repository.get_news_stats()
        return JSONResponse({"feed": feed, "stats": stats})
    except Exception as e:
        logger.exception("Ошибка в /news")
        return JSONResponse({"error": str(e)}, status_code=500)