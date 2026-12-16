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

if (-not (Test-Path ".env")) {
    Write-Host "[1/5] Создаем файл конфигурации .env..." -ForegroundColor Yellow
    
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
    } else {
        Set-Content -Path ".env" -Value "FRED_API_KEY="
    }
    
    Write-Host ""
    Write-Host "Введите ваш ключ FRED API (если есть). Если ключа нет, нажмите Enter."
    $fredKey = Read-Host "FRED_API_KEY"
    
    if (-not [string]::IsNullOrWhiteSpace($fredKey)) {
        $content = Get-Content ".env"
        $content = $content -replace "^FRED_API_KEY=.*", "FRED_API_KEY=$fredKey"
        Set-Content -Path ".env" -Value $content -Encoding UTF8
        Write-Host "Ключ сохранен!" -ForegroundColor Green
    } else {
        Write-Host "Ключ пропущен." -ForegroundColor Gray
    }
} else {
    Write-Host "[1/5] Файл .env уже существует. Используем сохраненные настройки." -ForegroundColor Yellow
}

Write-Host "[2/5] Собираем и запускаем контейнеры (это может занять время)..." -ForegroundColor Yellow
docker compose up -d --build
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ОШИБКА] Не удалось запустить Docker Compose!" -ForegroundColor Red
    pause
    exit
}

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

Write-Host "[4/5] Проверяем данные в базе..." -ForegroundColor Yellow
$countOutput = docker compose exec -T postgres psql -U crypto -d crypto -t -c "SELECT COUNT(*) FROM klines;"
$count = $countOutput.Trim()

if ($count -eq "0" -or [string]::IsNullOrEmpty($count)) {
    Write-Host "База пуста. Загружаем данные из SQLite (это может занять минуту)..." -ForegroundColor Yellow
    docker compose exec -T app python scripts/migrate_sqlite_to_pg.py
    #python scripts/migrate_sqlite_to_pg.py  #упадет, если не установлен python 
    Write-Host "Данные успешно загружены!" -ForegroundColor Green
} else {
    Write-Host "Данные уже загружены (найдено $count свечей). Пропускаем миграцию." -ForegroundColor Green
}

Write-Host "[5/5] Все готово!" -ForegroundColor Yellow
Write-Host ""
Write-Host "========================================================" -ForegroundColor Green
Write-Host "✅ Приложение успешно запущено!" -ForegroundColor Green
Write-Host "🌐 Открываем http://localhost:8000/" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Green
Start-Sleep -Seconds 2
Start-Process "http://localhost:8000/"

Write-Host ""
Write-Host "Для остановки приложения выполните: docker compose down"
pause