Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "      Запуск Crypto Forecast App" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# Проверяем, что docker установлен
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "[ОШИБКА] Docker не найден! Пожалуйста, установите Docker Desktop." -ForegroundColor Red
    pause
    exit
}

# Проверяем, что Docker запущен; если нет — запускаем Docker Desktop и ждём
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[0/5] Docker не запущен. Запускаем Docker Desktop и ждём..." -ForegroundColor Yellow
    $dockerDesktop = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    if (Test-Path $dockerDesktop) {
        Start-Process $dockerDesktop
    } else {
        Write-Host "[ОШИБКА] Docker Desktop не найден по пути $dockerDesktop" -ForegroundColor Red
        Write-Host "Запустите Docker Desktop вручную и повторите." -ForegroundColor Red
        pause
        exit
    }

    $waited = 0
    while ($true) {
        Start-Sleep -Seconds 5
        $waited += 5
        docker info *> $null
        if ($LASTEXITCODE -eq 0) { break }
        if ($waited -ge 180) {
            Write-Host "[ОШИБКА] Docker не запустился за 3 минуты. Откройте Docker Desktop вручную," -ForegroundColor Red
            Write-Host "дождитесь зелёного статуса в трее и запустите start.bat снова." -ForegroundColor Red
            pause
            exit
        }
        Write-Host "  ... ждём Docker ($waited сек)" -ForegroundColor Gray
    }
    Write-Host "Docker запущен!" -ForegroundColor Green
}

# [1/5] Создание .env (БЕЗ BOM)
if (-not (Test-Path ".env")) {
    Write-Host "[1/5] Создаем файл конфигурации .env..." -ForegroundColor Yellow

    if (Test-Path ".env.example") {
        # Копируем шаблон без BOM (иначе docker-compose может неверно прочитать первую строку)
        $content = Get-Content ".env.example" -Raw -Encoding UTF8
        [System.IO.File]::WriteAllText("$PWD\.env", $content, (New-Object System.Text.UTF8Encoding $false))
    } else {
        Write-Host "[ОШИБКА] Файл .env.example не найден!" -ForegroundColor Red
        pause
        exit
    }

    Write-Host ""
    Write-Host "Введите ваш ключ FRED API (если есть). Если ключа нет, нажмите Enter."
    $fredKey = Read-Host "FRED_API_KEY"

    if (-not [string]::IsNullOrWhiteSpace($fredKey)) {
        $content = Get-Content ".env"
        $content = $content -replace "^FRED_API_KEY=.*", "FRED_API_KEY=$fredKey"
        # Запись БЕЗ BOM
        [System.IO.File]::WriteAllText("$PWD\.env", ($content -join "`r`n"), (New-Object System.Text.UTF8Encoding $false))
        Write-Host "Ключ сохранен!" -ForegroundColor Green
    } else {
        Write-Host "Ключ пропущен." -ForegroundColor Gray
    }
} else {
    Write-Host "[1/5] Файл .env уже существует. Используем сохраненные настройки." -ForegroundColor Yellow
}

# [2/5] Запуск контейнеров
Write-Host "[2/5] Собираем и запускаем контейнеры (это может занять время)..." -ForegroundColor Yellow
docker compose up -d --build
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ОШИБКА] Не удалось запустить Docker Compose!" -ForegroundColor Red
    pause
    exit
}

# [3/5] Ожидание готовности PostgreSQL
Write-Host "[3/5] Ожидаем готовности PostgreSQL" -ForegroundColor Yellow -NoNewline
$dots = "."
while ($true) {
    docker compose exec -T postgres pg_isready -U crypto -d crypto *> $null
    if ($LASTEXITCODE -eq 0) { break }

    Write-Host $dots -NoNewline
    Start-Sleep -Seconds 1
    $dots += "."
    if ($dots.Length -gt 4) { $dots = "." }
}
Write-Host ""
Write-Host "База данных готова!" -ForegroundColor Green

# [4/5] Миграция данных (если хотя бы одна ключевая таблица пуста)
Write-Host "[4/5] Проверяем данные в базе..." -ForegroundColor Yellow
$countKlines = (docker compose exec -T postgres psql -U crypto -d crypto -t -c "SELECT COUNT(*) FROM klines;").Trim()
$countTrades = (docker compose exec -T postgres psql -U crypto -d crypto -t -c "SELECT COUNT(*) FROM virtual_trades;").Trim()
$countNews = (docker compose exec -T postgres psql -U crypto -d crypto -t -c "SELECT COUNT(*) FROM news;").Trim()

if ($countKlines -eq "0" -or $countTrades -eq "0" -or $countNews -eq "0") {
    Write-Host "База неполная (klines=$countKlines, trades=$countTrades, news=$countNews). Загружаем данные из SQLite..." -ForegroundColor Yellow
    docker compose exec -T app python scripts/migrate_sqlite_to_pg.py
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ОШИБКА] Миграция завершилась с ошибкой. Проверьте логи выше." -ForegroundColor Red
        pause
        exit
    }
    Write-Host "Данные успешно загружены!" -ForegroundColor Green
} else {
    Write-Host "Данные уже загружены (klines=$countKlines, trades=$countTrades, news=$countNews). Пропускаем миграцию." -ForegroundColor Green
}

# [5/5] Ожидание готовности приложения (чтобы сайт не открылся раньше времени)
Write-Host "[5/5] Ожидаем полной загрузки приложения..." -ForegroundColor Yellow -NoNewline
$appReady = $false
$attempts = 0
while (-not $appReady -and $attempts -lt 120) {
    Start-Sleep -Seconds 1
    $attempts++
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8000/" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($response.StatusCode -eq 200) {
            $appReady = $true
        }
    } catch {
        # Ещё не готово — ждём дальше
    }
    Write-Host "." -NoNewline
}
Write-Host ""

if ($appReady) {
    Write-Host "========================================================" -ForegroundColor Green
    Write-Host "✅ Приложение успешно запущено!" -ForegroundColor Green
    Write-Host "🌐 Открываем http://localhost:8000/" -ForegroundColor Green
    Write-Host "========================================================" -ForegroundColor Green
    Start-Process "http://localhost:8000/"
} else {
    Write-Host "⚠️ Приложение запущено, но не отвечает. Проверьте логи:" -ForegroundColor Red
    Write-Host "   docker compose logs app --tail 50" -ForegroundColor Gray
}

Write-Host ""
Write-Host "Для остановки приложения выполните: docker compose down"
pause
