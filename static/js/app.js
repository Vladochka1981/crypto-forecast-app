// static/js/app.js
const HORIZONS_HOURS = { 1: 4, 3: 12, 6: 24, 12: 48, 18: 72 };

let chart = null;
let candleSeries = null;
let macdChart = null;
let macdLineSeries = null;
let macdSignalSeries = null;
let macdHistSeries = null;
let volumeChart = null;
let volumeSeries = null;
let tradeMarkerSeries = null;

const forecastSeries = {
    gru:    { line: null, lower: null, upper: null },
    arimax: { line: null, lower: null, upper: null },
};

function toTimestamp(dateStr) {
    return Math.floor(new Date(dateStr).getTime() / 1000);
}

// Форматирование времени оси — всегда московское (независимо от таймзоны браузера)
const _mskFmt = new Intl.DateTimeFormat('ru-RU', {
    timeZone: 'Europe/Moscow',
    day: '2-digit', month: '2-digit',
    hour: '2-digit', minute: '2-digit',
    hour12: false,
});
function mskTimeFormatter(time) {
    const d = (typeof time === 'number') ? new Date(time * 1000) : new Date(time);
    if (isNaN(d.getTime())) return String(time);
    return _mskFmt.format(d).replace(',', '');
}

// Только время (ЧЧ:ММ) — для оси графика; дату выводим через localization.dateFormat
const _mskTimeOnly = new Intl.DateTimeFormat('ru-RU', {
    timeZone: 'Europe/Moscow',
    hour: '2-digit', minute: '2-digit',
    hour12: false,
});
function mskAxisFormatter(time) {
    const d = (typeof time === 'number') ? new Date(time * 1000) : new Date(time);
    if (isNaN(d.getTime())) return String(time);
    return _mskTimeOnly.format(d);
}

// 'YYYY-MM-DD HH:MM:SS' (UTC, как в БД) -> ЧЧ:ММ по Москве
function mskTimeFromSqlite(s) {
    if (!s) return '—';
    const m = String(s).match(/^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/);
    if (!m) return String(s).slice(11, 16);
    const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]));
    return _mskTimeOnly.format(d);
}

// 'YYYY-MM-DD ...' (UTC, как в БД) -> 'ДД-ММ-ГГГГ'
function fmtDateDDMMYYYY(s) {
    if (!s) return '—';
    const d = String(s).slice(0, 10);  // 'YYYY-MM-DD'
    if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) return d;
    return `${d.slice(8, 10)}-${d.slice(5, 7)}-${d.slice(0, 4)}`;  // 'ДД-ММ-ГГГГ'
}

// 'YYYY-MM-DD HH:MM:SS' (UTC) -> 'ДД.ММ ЧЧ:ММ' по Москве
function mskDateTimeFromSqlite(s) {
    if (!s) return '—';
    const m = String(s).match(/^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/);
    if (!m) return String(s);
    const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]));
    return _mskFmt.format(d).replace(',', '');
}

function initChart() {
    const el = document.getElementById('chart');
    if (!el) return;
    chart = LightweightCharts.createChart(el, {
        width: el.clientWidth,
        height: 380,
        layout: { background: { color: '#fff' }, textColor: '#333' },
        grid: { vertLines: { color: '#eee' }, horzLines: { color: '#eee' } },
        rightPriceScale: { borderColor: '#ddd' },
        timeScale: { borderColor: '#ddd', timeVisible: true },
        localization: { locale: 'ru-RU', dateFormat: 'dd.MM', timeFormatter: mskAxisFormatter },
    });



    // === MACD chart (отдельная панель) ===
    /* const macdEl = document.getElementById('macd-chart');
    if (macdEl) {
        macdChart = LightweightCharts.createChart(macdEl, {
            width: macdEl.clientWidth,
            height: 90,
            layout: { background: { color: '#fff' }, textColor: '#333' },
            grid: { vertLines: { color: '#eee' }, horzLines: { color: '#eee' } },
            rightPriceScale: { borderColor: '#ddd' },
            timeScale: { visible: false },  // синхронизация с основным
            crosshair: { mode: 0 },
        });
        macdLineSeries = macdChart.addLineSeries({ color: '#3b82f6', lineWidth: 1, title: 'MACD' });
        macdSignalSeries = macdChart.addLineSeries({ color: '#f59e0b', lineWidth: 1, title: 'Signal' });
        macdHistSeries = macdChart.addHistogramSeries({
            color: '#16a34a', priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
            priceLineVisible: false, lastValueVisible: false,
        });
        // Синхронизация timeScale с основным графиком
        chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
            if (range) macdChart.timeScale().setVisibleLogicalRange(range);
        });
        new ResizeObserver(() => macdChart.applyOptions({ width: macdEl.clientWidth })).observe(macdEl);
    } */

    // === Volume chart (отдельная панель) ===
    const volEl = document.getElementById('volume-chart');
    if (volEl) {
        volumeChart = LightweightCharts.createChart(volEl, {
            width: volEl.clientWidth,
            height: 70,
            layout: { background: { color: '#fff' }, textColor: '#333' },
            grid: { vertLines: { color: '#eee' }, horzLines: { color: '#eee' } },
            rightPriceScale: { borderColor: '#ddd' },
            timeScale: { visible: false },
        });
        /* volumeSeries = volumeChart.addHistogramSeries({
            color: '#9ca3af',
            priceFormat: { type: 'volume' },
            priceLineVisible: false, lastValueVisible: false,
        }); */
        chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
            if (range) volumeChart.timeScale().setVisibleLogicalRange(range);
        });
        new ResizeObserver(() => volumeChart.applyOptions({ width: volEl.clientWidth })).observe(volEl);
    }

    candleSeries = chart.addCandlestickSeries({
        upColor: '#16a34a', downColor: '#dc2626',
        borderVisible: false, wickUpColor: '#16a34a', wickDownColor: '#dc2626',
    });
    
    // ★ Скрытая серия для маркеров сделок — точное время, без привязки к свечам
    tradeMarkerSeries = chart.addLineSeries({
        lineVisible: false,
        lastValueVisible: false,
        priceLineVisible: false,
        crosshairMarkerVisible: false,
    });
    
    forecastSeries.gru.line = chart.addLineSeries({ color: '#8b5cf6', lineWidth: 2, title: 'GRU' });
    forecastSeries.gru.lower = chart.addLineSeries({ color: 'rgba(87, 15, 105, 0.2)', lineWidth: 1 });
    forecastSeries.gru.upper = chart.addLineSeries({ color: 'rgba(87, 15, 105, 0.2)', lineWidth: 1 });

    forecastSeries.arimax.line = chart.addLineSeries({ color: '#2563eb', lineWidth: 2, title: 'ARIMAX' });
    forecastSeries.arimax.lower = chart.addLineSeries({ color: 'rgba(37,99,235,0.2)', lineWidth: 1 });
    forecastSeries.arimax.upper = chart.addLineSeries({ color: 'rgba(37,99,235,0.2)', lineWidth: 1 });

    new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth })).observe(el);
}

function renderChart(chartData, predictions) {
    const candles = chartData.map(d => ({
        time: toTimestamp(d.date),   // ← unix seconds, не строка
        open: d.open, high: d.high, low: d.low, close: d.close,
    }));
    candleSeries.setData(candles);

    
    // === MACD ===
    /* const closes = chartData.map(d => d.close);
    const times = chartData.map(d => toTimestamp(d.date));
    const m = macd(closes, 12, 26, 9);

    if (macdLineSeries) {
        macdLineSeries.setData(
            m.macdLine.map((v, i) => v !== null ? { time: times[i], value: v } : null).filter(Boolean)
        );
        macdSignalSeries.setData(
            m.signalLine.map((v, i) => v !== null ? { time: times[i], value: v } : null).filter(Boolean)
        );
        macdHistSeries.setData(
            m.hist.map((v, i) => v !== null ? {
                time: times[i], value: v,
                color: v >= 0 ? 'rgba(22,163,74,0.6)' : 'rgba(220,38,38,0.6)',
            } : null).filter(Boolean)
        );
    } */

    // === Volume ===
    /* if (volumeSeries) {
        volumeSeries.setData(
            chartData.map(d => ({
                time: toTimestamp(d.date),
                value: d.volume || 0,
                color: d.close >= d.open ? 'rgba(22,163,74,0.6)' : 'rgba(220,38,38,0.6)',
            }))
        );
    } */

    const showAll = document.getElementById('toggle-all-h')?.checked;
    const showGru = document.getElementById('toggle-gru')?.checked;
    const showArimax = document.getElementById('toggle-arimax')?.checked;

    const lastDate = chartData[chartData.length - 1].date;
    const lastAnchor = chartData[chartData.length - 1].close;
    const lastTs = toTimestamp(lastDate);

    function renderForecast(key, pred, series) {
        if (!pred || !series.line) return;
        let points = [];
        if (showAll) {
            // 5 точек: anchor + h=1,3,6,12,18
            points = [{ time: lastTs, value: lastAnchor }];
            for (const h of [1, 3, 6, 12, 18]) {
                const p = pred[`point_h${h}`] ?? null;
                if (p != null) {
                    points.push({ time: lastTs + HORIZONS_HOURS[h] * 3600, value: p });
                }
            }
        } else {
            const h = pred.horizon || 6;
            points = [
                { time: lastTs, value: lastAnchor },
                { time: lastTs + HORIZONS_HOURS[h] * 3600, value: pred.point },
            ];
        }
        series.line.setData(points);

        // Интервалы (если есть lower/upper по всем h)
        if (showAll && pred.lower_h1 != null) {
            const lo = [{ time: lastTs, value: lastAnchor }];
            const hi = [{ time: lastTs, value: lastAnchor }];
            for (const h of [1, 3, 6, 12, 18]) {
                const loV = pred[`lower_h${h}`];
                const hiV = pred[`upper_h${h}`];
                if (loV != null && hiV != null) {
                    lo.push({ time: lastTs + HORIZONS_HOURS[h] * 3600, value: loV });
                    hi.push({ time: lastTs + HORIZONS_HOURS[h] * 3600, value: hiV });
                }
            }
            series.lower.setData(lo);
            series.upper.setData(hi);
        } else {
            series.lower.setData([]);
            series.upper.setData([]);
        }
    }

    // GRU
    if (showGru && predictions.gru) renderForecast('gru', predictions.gru, forecastSeries.gru);
    else {
        forecastSeries.gru.line.setData([]);
        forecastSeries.gru.lower.setData([]);
        forecastSeries.gru.upper.setData([]);
    }

    // ARIMAX
    if (showArimax && predictions.arimax) renderForecast('arimax', predictions.arimax, forecastSeries.arimax);
    else {
        forecastSeries.arimax.line.setData([]);
        forecastSeries.arimax.lower.setData([]);
        forecastSeries.arimax.upper.setData([]);
    }
}

async function runForecast() {
    const modelSel = document.getElementById('model').value;
    const horizonSel = document.getElementById('horizon').value;
    const versionSel = document.getElementById('model-version')?.value || '';
    const btn = document.getElementById('btn-forecast');
    const summary = document.getElementById('summary');
    const resultEl = document.getElementById('forecast-result');

    btn.disabled = true;
    summary.style.display = 'block';
    summary.innerText = 'Загрузка...';
    resultEl.innerHTML = '<div class="fc-loading">Расчёт прогноза...</div>';

    try {
        const modelsToRun = (modelSel === 'auto')
            ? ['attention_gru', 'arimax_lstm']
            : [modelSel];

        // Версию применяем только если выбрана ОДНА модель
        const vParam = (modelSel !== 'auto' && versionSel) ? `&version=${versionSel}` : '';

        const results = await Promise.all(
            modelsToRun.map(m =>
                fetch(`/predict_all?model=${m}${vParam}`).then(r => r.json())
            )
        );

        const KEY_MAP = { attention_gru: 'gru', arimax_lstm: 'arimax' };
        const predictions = {};
        let firstChart = null;
        const errors = [];

        for (let i = 0; i < modelsToRun.length; i++) {
            const modelName = modelsToRun[i];
            const data = results[i];

            if (data && data.error) {
                errors.push(`${modelName}: ${data.error}`);
                continue;
            }
            if (!data || !data.predictions) {
                errors.push(`${modelName}: нет predictions`);
                continue;
            }
            predictions[KEY_MAP[modelName]] = data.predictions;
            if (!firstChart && data.chart) firstChart = data.chart;
        }

        if (errors.length > 0) {
            summary.innerText = 'Ошибка: ' + errors.join('; ');
            resultEl.innerHTML = '';
            return;
        }
        if (!firstChart) {
            summary.innerText = 'Ошибка: нет данных для графика';
            resultEl.innerHTML = '';
            return;
        }

        // Фильтр по горизонту
        let filtered = {};
        for (const [key, preds] of Object.entries(predictions)) {
            filtered[key] = (horizonSel === 'all')
                ? preds
                : preds.filter(p => p.horizon === parseInt(horizonSel, 10));
        }

        // Карточки
        let cardsHtml = '';
        for (const [key, preds] of Object.entries(filtered)) {
            if (!preds.length) continue;
            const label = key === 'gru' ? 'Attention-GRU' : 'ARIMAX-LSTM';
            cardsHtml += `<div class="fc-group"><h4>${label}</h4><div class="forecast-cards">`;
            for (const p of preds) {
                const diff = p.point - p.anchor;
                const cls = diff > 0 ? 'up' : (diff < 0 ? 'down' : 'flat');
                cardsHtml += `
                    <div class="fc-card">
                        <div class="fc-h">h=${p.horizon} (${p.horizon * 4}ч)</div>
                        <div class="fc-price">$${p.point.toFixed(2)}</div>
                        <div class="fc-range">[$${p.lower.toFixed(2)}, $${p.upper.toFixed(2)}]</div>
                        <div class="fc-diff ${cls}">Δ ${diff.toFixed(2)} (${(diff / p.anchor * 100).toFixed(2)}%)</div>
                    </div>`;
            }
            cardsHtml += `</div></div>`;
        }
        resultEl.innerHTML = cardsHtml;

        // Сводка: активная модель + версия
        const activeModel = modelSel === 'auto' ? 'Обе модели' : modelSel;
        const vLabel = (modelSel !== 'auto' && versionSel) ? versionSel : 'Текущая (deploy)';
        summary.innerText = `Активная модель: ${activeModel} (${vLabel})`;

        renderChartAllHorizons(firstChart, filtered);
    } catch (e) {
        console.error('runForecast:', e);
        summary.innerText = 'Ошибка: ' + e;
        resultEl.innerHTML = '';
    } finally {
        btn.disabled = false;
        loadSignals();
        loadBacktest(); 
    }
}

async function loadSignals() {
    const el = document.getElementById('signal-body');
    if (!el) return;
    const modelSel = document.getElementById('model')?.value || 'arimax_lstm';
    const versionSel = document.getElementById('model-version')?.value || '';

    // Если "auto" — показываем обе модели
    const models = modelSel === 'auto' ? ['attention_gru', 'arimax_lstm'] : [modelSel];

    try {
        let html = '';
        for (const m of models) {
            const label = m === 'attention_gru' ? 'GRU' : 'ARIMAX';
            const vParam = versionSel && modelSel !== 'auto' ? `&version=${versionSel}` : '';
            const r = await fetch(`/predict_all?model=${m}${vParam}`);
            const d = await r.json();
            if (d.error || !d.predictions) {
                html += `<div class="dash-muted">${label}: нет данных</div>`;
                continue;
            }
            html += `<div class="signal-model"><b>${label}</b></div>`;
            for (const p of d.predictions) {
                const sig = p.signal || 'HOLD';
                const cls = sig === 'BUY' ? 'buy' : (sig === 'SELL' ? 'sell' : 'hold');
                const icon = sig === 'BUY' ? '🟢' : (sig === 'SELL' ? '🔴' : '⚪');
                const expPct = p.exp_ret != null ? (p.exp_ret * 100).toFixed(2) : '—';
                html += `<div class="signal-row">
                    <span class="signal-h">h=${p.horizon}</span>
                    <span class="signal-badge ${cls}">${icon} ${sig}</span>
                    <span class="signal-exp">${expPct}%</span>
                </div>`;
            }
        }
        el.innerHTML = html;
    } catch (e) {
        el.innerHTML = `<span class="warn">Ошибка: ${e}</span>`;
    }
}

function renderChartAllHorizons(chartData, predictions) {
    const candles = chartData.map(d => ({
        time: toTimestamp(d.date),
        open: d.open, high: d.high, low: d.low, close: d.close,
    }));
    candleSeries.setData(candles);

    
    // === MACD ===
    const closes = chartData.map(d => d.close);
    const times = chartData.map(d => toTimestamp(d.date));
    const m = macd(closes, 12, 26, 9);

    if (macdLineSeries) {
        macdLineSeries.setData(
            m.macdLine.map((v, i) => v !== null ? { time: times[i], value: v } : null).filter(Boolean)
        );
        macdSignalSeries.setData(
            m.signalLine.map((v, i) => v !== null ? { time: times[i], value: v } : null).filter(Boolean)
        );
        macdHistSeries.setData(
            m.hist.map((v, i) => v !== null ? {
                time: times[i], value: v,
                color: v >= 0 ? 'rgba(22,163,74,0.6)' : 'rgba(220,38,38,0.6)',
            } : null).filter(Boolean)
        );
    }

    // === Volume ===
    if (volumeSeries) {
        volumeSeries.setData(
            chartData.map(d => ({
                time: toTimestamp(d.date),
                value: d.volume || 0,
                color: d.close >= d.open ? 'rgba(22,163,74,0.6)' : 'rgba(220,38,38,0.6)',
            }))
        );
    }

    const lastDate   = chartData[chartData.length - 1].date;
    const lastAnchor = chartData[chartData.length - 1].close;
    const lastTs     = toTimestamp(lastDate);

    // Собираем максимальный горизонт (для расширения оси X)
    let maxHorizon = 0;

    function renderModel(key, series) {
        const preds = predictions[key] || [];
        if (!preds.length) {
            series.line.setData([]);
            series.lower.setData([]);
            series.upper.setData([]);
            return;
        }
        const line = [{ time: lastTs, value: lastAnchor }];
        const lo   = [{ time: lastTs, value: lastAnchor }];
        const hi   = [{ time: lastTs, value: lastAnchor }];
        for (const p of preds) {
            const t = lastTs + p.horizon * 4 * 3600;
            line.push({ time: t, value: p.point });
            lo.push({   time: t, value: p.lower });
            hi.push({   time: t, value: p.upper });
            if (p.horizon > maxHorizon) maxHorizon = p.horizon;
        }
        series.line.setData(line);
        series.lower.setData(lo);
        series.upper.setData(hi);
    }

    renderModel('gru',    forecastSeries.gru);
    renderModel('arimax', forecastSeries.arimax);

    // ★ Расширяем видимый диапазон оси X, чтобы прогноз (и его даты) были видны
    if (maxHorizon > 0) {
        const startTs = toTimestamp(chartData[0].date);
        const endTs   = lastTs + maxHorizon * 4 * 3600 + 4 * 3600; // +1 бар запаса
        chart.timeScale().setVisibleRange({ from: startTs, to: endTs });
    }
}

function ema(values, period) {
    const k = 2 / (period + 1);
    const result = [];
    let prev = null;
    for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v === null || v === undefined) { result.push(null); continue; }
        if (prev === null) { prev = v; result.push(v); }
        else { prev = v * k + prev * (1 - k); result.push(prev); }
    }
    return result;
}

function macd(closes, fast = 12, slow = 26, signal = 9) {
    const emaFast = ema(closes, fast);
    const emaSlow = ema(closes, slow);
    const macdLine = emaFast.map((f, i) =>
        (f !== null && emaSlow[i] !== null) ? f - emaSlow[i] : null
    );
    const signalLine = ema(macdLine, signal);
    const hist = macdLine.map((m, i) =>
        (m !== null && signalLine[i] !== null) ? m - signalLine[i] : null
    );
    return { macdLine, signalLine, hist };
}

function renderFearGreedGauge(value, label, date) {
    const size = 200;
    const stroke = 14;
    const radius = (size - stroke) / 2;
    const cx = size / 2;
    const cy = size / 2;
    const v = Math.max(0, Math.min(100, value));
    const angle = Math.PI - (v / 100) * Math.PI;
    const needleLen = radius - 6;
    const nx = cx + needleLen * Math.cos(angle);
    const ny = cy - needleLen * Math.sin(angle);

    const arc = (from, to) => {
        const a0 = Math.PI - (from / 100) * Math.PI;
        const a1 = Math.PI - (to / 100) * Math.PI;
        const x0 = cx + radius * Math.cos(a0);
        const y0 = cy - radius * Math.sin(a0);
        const x1 = cx + radius * Math.cos(a1);
        const y1 = cy - radius * Math.sin(a1);
        return `M ${x0} ${y0} A ${radius} ${radius} 0 0 1 ${x1} ${y1}`;
    };

    const segments = [
        { from: 0, to: 25, color: '#dc2626' },   // Extreme Fear
        { from: 25, to: 45, color: '#f59e0b' },  // Fear
        { from: 45, to: 55, color: '#9ca3af' },  // Neutral
        { from: 55, to: 75, color: '#84cc16' },  // Greed
        { from: 75, to: 100, color: '#16a34a' }, // Extreme Greed
    ];

    const segs = segments.map(s =>
        `<path d="${arc(s.from, s.to)}" fill="none" stroke="${s.color}" stroke-width="${stroke}" stroke-linecap="round" opacity="0.9"/>`
    ).join('');

    return `
        <svg width="${size}" height="${size / 2 + stroke}" viewBox="0 0 ${size} ${size / 2 + stroke}" style="display:block;margin:0 auto;">
            ${segs}
            <line x1="${cx}" y1="${cy}" x2="${nx}" y2="${ny}" stroke="#222" stroke-width="3" stroke-linecap="round"/>
            <circle cx="${cx}" cy="${cy}" r="6" fill="#222"/>
            <circle cx="${cx}" cy="${cy}" r="2.5" fill="#fff"/>
        </svg>
        <div style="margin-top:-6px;">
            <div class="fng-value">${v}</div>
            <div class="fng-label">${label || '—'}</div>
            <div class="fng-date">${date || ''}</div>
        </div>`;
}

// ===== DASHBOARD =====
async function loadDashboard() {
    try {
        const model = document.getElementById('model')?.value || 'arimax_lstm';
        const r = await fetch(`/dashboard?model=${encodeURIComponent(model)}`);
        const d = await r.json();
        if (d.error) {
            document.getElementById('fng-body').innerHTML = `<span class="warn">${d.error}</span>`;
            return;
        }

        // Fear & Greed
        const fng = d.fear_greed || {};
        const fngVal = fng.value != null ? fng.value : null;
        if (fngVal != null) {
            document.getElementById('fng-body').innerHTML = renderFearGreedGauge(fngVal, fng.label, fng.date);
        } else {
            document.getElementById('fng-body').innerHTML = `<span class="warn">Нет данных</span>`;
        }

        // BTC price
        const p = d.price || {};
        const dir = p.direction || 'flat';
        const arrow = dir === 'up' ? '▲' : (dir === 'down' ? '▼' : '—');
        const cls = dir === 'up' ? 'up' : (dir === 'down' ? 'down' : 'flat');
        const last = p.last != null ? p.last.toLocaleString('en-US', {maximumFractionDigits: 2}) : '—';
        const dAbs = p.delta_abs != null ? p.delta_abs.toFixed(2) : '—';
        const dPct = p.delta_pct != null ? p.delta_pct.toFixed(2) : '—';
        const priceDate = p.date ? mskTimeFormatter(toTimestamp(p.date)) : '';
        document.getElementById('price-body').innerHTML = `
            <div class="price-last">$${last}</div>
            <div class="price-delta ${cls}">${arrow} ${dAbs} (${dPct}%)</div>
            <div class="price-date">${priceDate}</div>`;

        // Data status
        const st = d.data_status || {};
        const fngSt = st.fng || {};
        const priceSt = st.price || {};
        const onchainSt = st.onchain || {};
        const macroSt = st.macro || {};

        const badge = (s) => {
            if (s === 'live') return '<span class="badge live">live</span>';
            if (s === 'cache') return '<span class="badge cache">cache</span>';
            if (s === 'stale') return '<span class="badge stale">stale</span>';
            return '<span class="badge unknown">—</span>';
        };

        const fmtShort = (iso) => {
            if (!iso) return '';
            try {
                const dt = new Date(iso);
                if (isNaN(dt.getTime())) return iso;
                return dt.toLocaleString('ru-RU', {
                    day: '2-digit', month: '2-digit',
                    hour: '2-digit', minute: '2-digit'
                });
            } catch {
                return iso;
            }
        };

       document.getElementById('status-body').innerHTML = `
            <div class="status-cell"><span class="status-label">F&amp;G:</span> ${badge(fngSt.status)} <span class="dash-muted">${fngSt.age_seconds != null ? Math.round(fngSt.age_seconds) + 's' : ''}</span></div>
            <div class="status-cell"><span class="status-label">Price:</span> ${badge(priceSt.status)} <span class="dash-muted">${priceSt.age_seconds != null ? Math.round(priceSt.age_seconds) + 's' : ''}</span></div>
            <div class="status-cell"><span class="status-label">Onchain:</span> ${badge(onchainSt.status)} <span class="dash-muted">${fmtShort(onchainSt.last_date)}</span></div>
            <div class="status-cell"><span class="status-label">Macro:</span> ${badge(macroSt.status)} <span class="dash-muted">${fmtShort(macroSt.last_date)}</span></div>`;
        
        const retrainEl = document.getElementById('last-retrain-date');
        if (retrainEl) {
            retrainEl.textContent = fmtShort(d.last_retrain) || '—';
        }

        // Warnings (плашки)
        const warns = d.warnings || [];
        const warnEl = document.getElementById('warnings-body');
        if (warnEl) {
            warnEl.innerHTML = warns.length
                ? warns.map(w => `<div class="warn-badge">🚨 ${w}</div>`).join('')
                : '';
        }
    } catch (e) {
        console.error('loadDashboard:', e);
        document.getElementById('fng-body').innerHTML = `<span class="warn">Ошибка: ${e}</span>`;
    }
}

async function loadMetrics() {
    const el = document.getElementById('model-quality-body');
    if (!el) return;

    const modelSel = document.getElementById('model')?.value || 'arimax_lstm';
    const versionSel = document.getElementById('model-version')?.value || '';

    const fetchModel = modelSel === 'auto' ? 'arimax_lstm' : modelSel;
    const vParam = versionSel ? `&version=${versionSel}` : '';

    try {
        const r = await fetch(`/metrics?model=${fetchModel}${vParam}`);
        const data = await r.json();
        if (data.error) {
            el.innerHTML = `<span class="warn">Ошибка: ${data.error}</span>`;
            return;
        }
        const models = data.models || {};
        let html = '';
        for (const [name, m] of Object.entries(models)) {
            const label = name === 'attention_gru' ? 'Attention-GRU' : 'ARIMAX-LSTM';
            if (!m) {
                html += `<div class="mq-model"><b>${label}</b>: <span class="warn">нет данных</span></div>`;
                continue;
            }
            const metrics = m.metrics || {};
            html += `<div class="mq-model">
                <div class="mq-title"><b>${label}</b> <span class="mq-meta">${m.version} · ${(m.trained_at || '').slice(0, 16)}</span></div>
                <table class="mq-table">
                    <tr><th>h</th><th>MAE</th><th>R²</th><th>DA</th></tr>`;
            for (const h of [1, 3, 6, 12, 18]) {
                const mm = metrics[`h${h}`];
                if (!mm) continue;
                const mae = mm.mae != null ? mm.mae.toFixed(0) : '—';
                const r2 = mm.r2 != null ? mm.r2.toFixed(3) : '—';
                const da = mm.da != null ? mm.da.toFixed(1) + '%' : '—';
                html += `<tr><td>${h}</td><td>${mae}</td><td>${r2}</td><td>${da}</td></tr>`;
            }
            html += `</table></div>`;
        }
        el.innerHTML = html;
    } catch (e) {
        el.innerHTML = `<span class="warn">Ошибка: ${e}</span>`;
    }
}

async function loadBacktest() {
    const el = document.getElementById('backtest-body');
    if (!el) return;

    const modelSel = document.getElementById('model')?.value || 'arimax_lstm';
    const versionSel = document.getElementById('model-version')?.value || '';

    // Если "auto" — показываем обе модели; иначе — только выбранную
    const models = modelSel === 'auto'
        ? ['attention_gru', 'arimax_lstm']
        : [modelSel];

    try {
        let html = '';
        for (const m of models) {
            const label = m === 'attention_gru' ? 'Attention-GRU' : 'ARIMAX-LSTM';
            const vParam = (modelSel !== 'auto' && versionSel) ? `&version=${versionSel}` : '';
            const r = await fetch(`/backtest?model=${m}${vParam}`);
            const d = await r.json();
            if (d.error) {
                html += `<div class="bt-title">Backtest (${label}): нет данных</div>`;
                continue;
            }
            html += `<div class="bt-title">Backtest — ${label}${vParam ? ` (${versionSel})` : ''}</div>`;
            html += `<table class="bt-table"><tr><th>h</th><th>Sharpe</th><th>Return</th><th>MaxDD</th><th>Trades</th></tr>`;
            for (const h of [1, 3, 6, 12, 18]) {
                const hb = d.horizons[h];
                if (!hb) continue;
                const sharpeCls = hb.sharpe > 0 ? 'up' : 'down';
                html += `<tr>
                    <td>${h}</td>
                    <td class="${sharpeCls}">${hb.sharpe.toFixed(2)}</td>
                    <td>${(hb.total_return * 100).toFixed(1)}%</td>
                    <td>${(hb.max_drawdown * 100).toFixed(1)}%</td>
                    <td>${hb.n_trades}</td>
                </tr>`;
            }
            html += `</table>`;
            // Buy&Hold — общий для обеих моделей (на test)
            if (d.horizons["1"]) {
                html += `<div class="bt-bh">B&H: Sharpe ${d.horizons["1"].buy_hold_sharpe.toFixed(2)}, Return ${(d.horizons["1"].buy_hold_return * 100).toFixed(1)}%</div>`;
            }
        }
        el.innerHTML = html;
    } catch (e) {
        el.innerHTML = `<span class="warn">Ошибка: ${e}</span>`;
    }
}

async function loadComparison() {
    const el = document.getElementById('comparison-body');
    if (!el) return;

    const modelSel = document.getElementById('model')?.value || 'arimax_lstm';
    // «auto» → обе модели, иначе только выбранная
    const models = modelSel === 'auto' ? ['attention_gru', 'arimax_lstm'] : [modelSel];

    try {
        const results = await Promise.all(models.map(m =>
            fetch(`/comparison?model=${m}`).then(r => r.json())
        ));

        let html = '';
        for (let i = 0; i < models.length; i++) {
            const d = results[i];
            const m = models[i];
            if (i > 0) html += '<div style="margin:8px 0; border-top:1px solid #dee2e6;"></div>';
            if (d.error) {
                html += `<div class="comp-row dash-muted">${m}: переобучения ещё не было</div>`;
                continue;
            }
            const dec = d.decision === 'promote' ? '✅ promote' : '⏸ keep';
            const delta = Object.entries(d.delta_mae || {})
                .map(([h, v]) => `h${h}: ${(v * 100).toFixed(2)}%`)
                .join(', ');
            const name = m === 'attention_gru' ? 'Attention-GRU' : 'ARIMAX-LSTM';
            html += `
                <div class="comp-title">${name} — <b>${d.version}</b></div>
                <div class="comp-row">${dec} — <span class="dash-muted">${d.reason || ''}</span></div>
                <div class="comp-row dash-muted">Δ MAE: ${delta || '—'}</div>
                <div class="comp-row dash-muted">Дата: ${(d.trained_at || '').slice(0, 16)}</div>
            `;
        }
        el.innerHTML = html;
    } catch (e) {
        el.innerHTML = `<span class="warn">Ошибка: ${e}</span>`;
    }
}

function renderForecastCards(data) {
    const p = data.prediction;
    const html = `
        <div class="forecast-cards">
            <div class="fc-card">
                <div class="fc-h">h=${p.horizon}</div>
                <div class="fc-price">$${p.point.toFixed(2)}</div>
                <div class="fc-range">[$${p.lower.toFixed(2)}, $${p.upper.toFixed(2)}]</div>
                <div class="fc-diff">Δ ${(p.point - p.anchor).toFixed(2)}</div>
            </div>
        </div>`;
    document.getElementById('forecast-result').innerHTML = html;
}

async function loadInitialChart() {
    // 1. Свечи — быстро (0.2 с), график рисуется сразу
    try {
        const r = await fetch('/chart_data');
        const d = await r.json();
        if (d && d.length) {
            renderChartAllHorizons(d, {});
        }
    } catch (e) {
        console.error('loadInitialChart (chart_data):', e);
    }

    // 2. Прогноз — асинхронно (~12 с), дорисовывается когда готов
    try {
        const r = await fetch('/predict_all?model=arimax_lstm');
        const d = await r.json();
        if (d && d.chart && d.predictions) {
            renderChartAllHorizons(d.chart, { 'arimax': d.predictions });
        }
    } catch (e) {
        console.error('loadInitialChart (predict_all):', e);
    }
}

async function loadVersions() {
    const modelSel = document.getElementById('model').value;
    const versionSel = document.getElementById('model-version');
    if (!versionSel) return;

    // Если "auto" — скрываем выбор версии
    if (modelSel === 'auto') {
        versionSel.style.display = 'none';
        versionSel.innerHTML = '<option value="">—</option>';
        return;
    } else {
        versionSel.style.display = 'block';
    }

    try {
        const r = await fetch('/versions');
        const d = await r.json();
        const list = d[modelSel] || [];
        
        versionSel.innerHTML = '<option value="">Текущая (deploy)</option>';
        for (const v of list) {
            const h1 = v.metrics?.h1?.mae;
            const maeStr = h1 ? `MAE: ${h1.toFixed(0)}$` : 'нет метрик';
            versionSel.innerHTML += `<option value="${v.version}">${v.version} (${maeStr})</option>`;
        }
    } catch (e) {
        console.error('loadVersions:', e);
    }
}

async function triggerRetrain() {
    const btn = document.getElementById('btn-retrain');
    const status = document.getElementById('retrain-status');
    btn.disabled = true;
    status.textContent = 'Запуск...';
    status.style.color = '#666';
    
    try {
        const resp = await fetch('/retrain', { method: 'POST' });
        const data = await resp.json();
        if (resp.ok) {
            status.textContent = '⏳ Переобучение запущено (смотрите логи)';
            status.style.color = 'orange';
        } else if (resp.status === 409) {
            status.textContent = '⏳ Переобучение уже идёт';
            status.style.color = 'orange';
        } else {
            status.textContent = '❌ Ошибка: ' + (data.error || 'неизвестно');
            status.style.color = 'red';
        }
    } catch (e) {
        status.textContent = '❌ Ошибка сети';
        status.style.color = 'red';
    } finally {
        btn.disabled = false;
    }
}

function exportCsv() {
    window.location.href = '/export_predictions';
}

function exportFeatures() {
    const model = document.getElementById('model')?.value || 'arimax_lstm';
    window.location.href = `/export_features?model=${encodeURIComponent(model)}&limit=300`;
}

async function refreshLivePrice() {
    const el = document.getElementById('live-price-body');
    if (!el) return;
    el.innerHTML = 'Загрузка...';
    try {
        const r = await fetch('/current_price');
        const d = await r.json();
        if (d.error) {
            el.innerHTML = `<span style="color:red;">Ошибка: ${d.error}</span>`;
            return;
        }
        const price = Number(d.price).toLocaleString('en-US', { maximumFractionDigits: 2 });
        const ts = d.updated_at ? mskTimeFormatter(new Date(d.updated_at)) : '';
        el.innerHTML = `Живая цена: <b>$${price}</b> <span style="color:#888; font-size:0.8em;">(обновлено ${ts} МСК)</span>`;
    } catch (e) {
        el.innerHTML = '<span style="color:red;">Ошибка сети</span>';
    }
}

async function openManualTrade(direction) {
    const msg = document.getElementById('manual-trade-msg');
    if (msg) { msg.textContent = 'Открываем...'; msg.style.color = '#666'; }
    try {
        const r = await fetch(`/trade/manual?direction=${encodeURIComponent(direction)}`, { method: 'POST' });
        const d = await r.json();
        if (d.error) {
            if (msg) { msg.textContent = 'Ошибка: ' + d.error; msg.style.color = 'red'; }
            return;
        }
        if (msg) { msg.textContent = `✓ Открыта ${d.direction}, вход $${d.entry_price.toFixed(2)}`; msg.style.color = '#22c55e'; }
        loadVirtualPortfolio();
        loadEquityChart();
    } catch (e) {
        if (msg) { msg.textContent = 'Ошибка сети'; msg.style.color = 'red'; }
    }
}

async function closeManualTrade(tradeId) {
    const msg = document.getElementById('manual-trade-msg');
    if (msg) { msg.textContent = 'Закрываем...'; msg.style.color = '#666'; }
    try {
        const r = await fetch(`/trade/close?trade_id=${tradeId}`, { method: 'POST' });
        const d = await r.json();
        if (d.error) {
            if (msg) { msg.textContent = 'Ошибка: ' + d.error; msg.style.color = 'red'; }
            return;
        }
        if (msg) { msg.textContent = `✓ Закрыта #${tradeId}, PnL $${d.pnl.toFixed(2)}`; msg.style.color = '#22c55e'; }
        loadVirtualPortfolio();
        loadEquityChart();
    } catch (e) {
        if (msg) { msg.textContent = 'Ошибка сети'; msg.style.color = 'red'; }
    }
}

async function loadVirtualPortfolio() {
    try {
        const res = await fetch('/virtual_portfolio');
        const data = await res.json();
        
        // 1. Обновляем карточку счета
        const el = document.getElementById('vp-content');
        if (el) {
            let html = `<div style="font-size: 24px; font-weight: bold; margin-bottom: 10px;">$${data.balance.toFixed(2)}</div>`;
            const openTrades = data.open_trades || [];
            if (openTrades.length > 0) {
                html += `<div style="font-weight: bold; margin-bottom: 4px;">Открытые позиции (${openTrades.length}):</div>`;
                openTrades.forEach(t => {
                    const color = t.direction === 'BUY' ? '#22c55e' : '#ef4444';
                    const manualBadge = t.manual ? ' <span title="Ручная сделка">🖐</span>' : '';
                    html += `<div style="margin-bottom: 6px; padding: 6px; border: 1px solid #eee; border-radius: 4px;">`;
                    html += `<div style="display: flex; justify-content: space-between; align-items: center;">`;
                    html += `<div><span style="color: ${color}; font-weight: bold;">${t.direction}</span>${manualBadge} — $${t.entry_price.toFixed(2)}</div>`;
                    html += `<button onclick="closeManualTrade(${t.id})" style="padding: 3px 8px; background: #6b7280; color: white; border: none; border-radius: 4px; font-size: 12px; cursor: pointer;">Закрыть</button>`;
                    html += `</div>`;
                    html += `<div style="font-size: 12px; color: #666;">Открыта (МСК): ${mskDateTimeFromSqlite(t.opened_at)}</div>`;
                    html += `<div style="font-size: 12px; color: #666;">Модель: ${t.model_name}, h=${t.horizon}</div>`;
                    html += `</div>`;
                });
            } else {
                html += `<div style="color: #666;">Нет открытых позиций</div>`;
            }
            // Кнопки ручной торговли (активны, если свободного депозита хватает на сделку $1000)
            const canTrade = data.balance >= 1000;
            const disabled = canTrade ? '' : 'disabled';
            const op = canTrade ? 'cursor: pointer;' : 'opacity: 0.45; cursor: not-allowed;';
            html += `<div style="margin-top: 12px; display: flex; gap: 6px;">`;
            html += `<button onclick="openManualTrade('BUY')" ${disabled} style="flex:1; padding: 6px; background: #22c55e; color: white; border: none; border-radius: 4px; ${op} font-size: 13px;">📈 Купить</button>`;
            html += `<button onclick="openManualTrade('SELL')" ${disabled} style="flex:1; padding: 6px; background: #ef4444; color: white; border: none; border-radius: 4px; ${op} font-size: 13px;">📉 Продать</button>`;
            html += `</div>`;
            html += `<div id="manual-trade-msg" style="font-size: 0.75em; color: #666; margin-top: 4px;"></div>`;
            el.innerHTML = html;
        }

        // 2. Обновляем таблицу истории
        const tableEl = document.getElementById('trades-history');
        if (tableEl) {
            if (!data.history || data.history.length === 0) {
                tableEl.innerHTML = '<div style="color: #666;">Сделок пока нет</div>';
            } else {
                let table = `<div style="max-height: 165px; overflow-y: auto;">
                    <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
                    <thead>
                        <tr style="border-bottom: 1px solid #ddd; text-align: left;">
                            <th style="padding: 5px;">Дата открытия</th>
                            <th style="padding: 5px;">Дата закрытия</th>
                            <th style="padding: 5px;">Модель</th>
                            <th style="padding: 5px;">Время</th>
                            <th style="padding: 5px;">Напр.</th>
                            <th style="padding: 5px;">Вход</th>
                            <th style="padding: 5px;">Выход</th>
                            <th style="padding: 5px;">PnL</th>
                        </tr>
                    </thead>
                    <tbody>`;
                
                data.history.forEach(t => {
                    const pnlColor = t.pnl >= 0 ? '#22c55e' : '#ef4444';
                    const openDate = fmtDateDDMMYYYY(t.opened_at);
                    const closeDate = fmtDateDDMMYYYY(t.closed_at);
                    const modelLabel = t.model_name === 'attention_gru' ? 'GRU' : 'ARIMAX';
                    const timeStr = `${mskTimeFromSqlite(t.opened_at)}→${mskTimeFromSqlite(t.closed_at)}`;
                    const manualBadge = t.manual ? ' 🖐' : '';
                    table += `<tr style="border-bottom: 1px solid #eee;">
                        <td style="padding: 5px;">${openDate}</td>
                        <td style="padding: 5px;">${closeDate}</td>
                        <td style="padding: 5px;">${modelLabel} h=${t.horizon}</td>
                        <td style="padding: 5px; font-size: 11px;">${timeStr}</td>
                        <td style="padding: 5px; color: ${t.direction === 'BUY' ? '#22c55e' : '#ef4444'}">${t.direction}${manualBadge}</td>
                        <td style="padding: 5px;">$${t.entry_price.toFixed(2)}</td>
                        <td style="padding: 5px;">$${t.exit_price.toFixed(2)}</td>
                        <td style="padding: 5px; color: ${pnlColor};">$${t.pnl.toFixed(2)}</td>
                    </tr>`;
                });
                table += `</tbody></table></div>`;
                tableEl.innerHTML = table;
            }
        }
    } catch (e) {
        console.error("Ошибка загрузки портфеля:", e);
    }
}

let equityChart = null;

async function loadEquityChart() {
    try {
        const res = await fetch('/virtual_equity');
        const data = await res.json();
        if (data.length === 0) return;

        const container = document.getElementById('equity-chart');
        if (!container) return;

        if (!equityChart) {
            equityChart = LightweightCharts.createChart(container, {
                layout: { background: { color: '#ffffff' }, textColor: '#333' },
                grid: { vertLines: { color: '#f0f3fa' }, horzLines: { color: '#f0f3fa' } },
                rightPriceScale: { borderColor: 'rgba(197, 203, 206, 0.8)' },
                timeScale: { borderColor: 'rgba(197, 203, 206, 0.8)', timeVisible: true },
                localization: { locale: 'ru-RU', dateFormat: 'dd.MM', timeFormatter: mskAxisFormatter },
            });
            equityChart.addLineSeries({ color: '#22c55e', lineWidth: 2 });
            new ResizeObserver(() => equityChart.applyOptions({ width: container.clientWidth })).observe(container);
        }

        const series = equityChart.serieses ? equityChart.serieses()[0] : equityChart.addLineSeries({ color: '#22c55e', lineWidth: 2 });
        
        const chartData = data.map(d => ({
            time: new Date(d.time).getTime() / 1000,
            value: d.value
        }));
        
        series.setData(chartData);
        equityChart.timeScale().fitContent();
    } catch (e) {
        console.error("Ошибка графика капитала:", e);
    }
}

async function loadTradeMarkers() {
    try {
        const res = await fetch('/virtual_markers');
        const data = await res.json();
        if (!data.length || !tradeMarkerSeries) return;

        // Точки данных на скрытой серии — по точному времени маркеров
        const points = data.map(m => ({
            time: new Date(m.time).getTime() / 1000,
            value: m.price,
        }));
        points.sort((a, b) => a.time - b.time);
        tradeMarkerSeries.setData(points);

        const markers = data.map(m => {
            const isBuy = m.direction === 'BUY';
            const isEntry = m.type === 'entry';
            return {
                time: new Date(m.time).getTime() / 1000,
                position: isBuy ? 'belowBar' : 'aboveBar',
                color: isBuy ? '#22c55e' : '#ef4444',
                shape: isBuy ? 'arrowUp' : 'arrowDown',
                text: isEntry ? 'Вход' : 'Выход'
            };
        });

        tradeMarkerSeries.setMarkers(markers);
    } catch (e) {
        console.error("Ошибка маркеров:", e);
    }
}

// ===== НОВОСТИ =====
async function loadNews() {
    const body = document.getElementById('news-body');
    if (!body) return;
    try {
        const res = await fetch('/news');
        const d = await res.json();
        if (d.error) {
            body.innerHTML = `Ошибка: ${d.error}`;
            return;
        }
        // статус новостей (в колонке Data status)
        const newsStatusEl = document.getElementById('news-status-body');
        if (newsStatusEl && d.stats) {
            const total = d.stats.total_articles != null ? Number(d.stats.total_articles).toLocaleString('ru-RU') : '—';
            const td = String(d.stats.last_date || '');
            const dateLabel = td.length >= 10 ? `${td.slice(8, 10)}.${td.slice(5, 7)}` : (td || '—');
            newsStatusEl.innerHTML = `Новости: <b>${total}</b> статей · обновлено: <b>${dateLabel}</b>`;
        }
        // лента
        if (!d.feed || !d.feed.length) {
            body.innerHTML = 'Новостей нет';
            return;
        }
        body.innerHTML = d.feed.map(n => {
            const title = (n.title || '').slice(0, 110);
            const link = n.link ? `<a href="${n.link}" target="_blank" rel="noopener">${title}</a>` : title;
            // pub_date в формате "2026-12-15T18:24:25Z" -> московское время
            let ts = '';
            const m = (n.pub_date || '').match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
            if (m) {
                const unix = Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]) / 1000;
                ts = mskTimeFormatter(unix);
            }
            const desc = n.description ? `<div style="font-size:0.8em; color:#666; margin-top:2px;">${(n.description || '').slice(0, 160)}</div>` : '';
            return `<div style="padding:6px 0; border-bottom:1px solid #eee;">
                <div style="font-size:0.72em; color:#888;">${ts}</div>
                <div>${link}</div>
                ${desc}
            </div>`;
        }).join('') + `<div style="margin-top:8px; padding-top:6px; font-size:0.72em; color:#888; text-align:center;">
            Источник: <a href="https://bits.media" target="_blank" rel="noopener">Bits.media</a>
        </div>`;
    } catch (e) {
        console.error('loadNews:', e);
        body.innerHTML = 'Ошибка загрузки новостей';
    }
}

// ===== СТАТУС ПЛАНИРОВЩИКА =====
function updatePlannerStatus() {
    const el = document.getElementById('planner-status-body');
    if (!el) return;
    // Сбор свечей: каждые 4 часа в XX:01 UTC (00:01, 04:01, 08:01, 12:01, 16:01, 20:01)
    const now = new Date();
    const d = new Date(now);
    d.setUTCSeconds(0, 0);
    d.setUTCMinutes(1);
    while (d.getUTCHours() % 4 !== 0) {
        d.setUTCHours(d.getUTCHours() + 1);
    }
    if (d.getTime() <= now.getTime()) {
        d.setUTCHours(d.getUTCHours() + 4);
    }
    el.innerHTML = `След. сбор свечи: <b>${_mskTimeOnly.format(d)}</b> (МСК) · новости: каждый час`;
}

// ===== СТРАТЕГИЯ (торговая) =====
async function loadStrategy() {
    const el = document.getElementById('strategy-status');
    if (!el) return;
    try {
        const r = await fetch('/strategy');
        const d = await r.json();
        if (d && d.model_name) {
            const name = d.model_name === 'attention_gru' ? 'Attention-GRU' : 'ARIMAX-LSTM';
            el.innerHTML = `<b>${name}</b>, h=${d.horizon} (${d.horizon * 4}ч)`;
            const ms = document.getElementById('strategy-model');
            const hs = document.getElementById('strategy-horizon');
            if (ms) ms.value = d.model_name;
            if (hs) hs.value = String(d.horizon);
        } else {
            el.innerHTML = '<span class="dash-muted">не задана</span>';
        }
    } catch (e) {
        el.innerHTML = '—';
    }
}

async function applyStrategy() {
    const model = document.getElementById('strategy-model')?.value;
    const horizon = document.getElementById('strategy-horizon')?.value;
    const msg = document.getElementById('strategy-msg');
    try {
        const r = await fetch(`/strategy?model_name=${encodeURIComponent(model)}&horizon=${encodeURIComponent(horizon)}`, { method: 'POST' });
        const d = await r.json();
        if (d.error) {
            if (msg) { msg.textContent = 'Ошибка: ' + d.error; msg.style.color = 'red'; }
            return;
        }
        if (msg) { msg.textContent = '✓ сохранено'; msg.style.color = '#22c55e'; }
        loadStrategy();
        setTimeout(() => { if (msg) { msg.textContent = ''; } }, 3000);
    } catch (e) {
        if (msg) { msg.textContent = 'Ошибка сети'; msg.style.color = 'red'; }
    }
}

window.addEventListener('load', () => {
    initChart();
    loadDashboard();
    loadMetrics();
    loadComparison();
    loadVersions();
    loadInitialChart();
    loadSignals();
    loadBacktest();           // ← NEW
    loadVirtualPortfolio();
    loadEquityChart();
    loadTradeMarkers();
    loadNews();
    updatePlannerStatus();
    setInterval(updatePlannerStatus, 60000);
    loadStrategy();
    refreshLivePrice();

    document.getElementById('model').addEventListener('change', () => {
        loadVersions();
        loadMetrics();
        loadComparison();
        loadSignals();
        
        loadBacktest();      // ← NEW
    });
    document.getElementById('model-version').addEventListener('change', () => {
        loadMetrics();
        loadSignals(); 
        loadBacktest();     // ← NEW
    });
});