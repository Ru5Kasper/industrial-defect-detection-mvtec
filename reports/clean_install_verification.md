# Проверка установки и запуска в чистом окружении

Дата: 28 ноября 2026 года. Исходный код: коммит 66c6269 из origin/main. Проверка выполнена в новом клоне репозитория, в отдельном .venv, на Windows 11 x64 с Python 3.13.7 и CPU. Затем в эту копию внесены проверяемые исправления README, requirements-report.txt и пояснения в scripts/build_report.py; вычислительная логика моделей не менялась.

## Изоляция

- До установки `python -m pip list` содержал только pip 25.2.
- В pyvenv.cfg: `include-system-site-packages = false`; `site.ENABLE_USER_SITE` равен False, sys.prefix отличается от sys.base_prefix.
- Пути импортированных torch, torchvision, numpy, pandas, sklearn, cv2, matplotlib, yaml и docx находятся внутри нового .venv. Исходники обеих моделей импортируются из нового клона.
- В клоне изначально отсутствовали обученные артефакты. Для загрузки ImageNet-весов задан отдельный, изначально отсутствующий TORCH_HOME. Старый кеш весов и модели не использовались.
- ResNet-18 (44.7 MiB) скачан с download.pytorch.org. SHA256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
- Полный список установленных пакетов, включая дополнительные зависимости отчёта: [clean_install_freeze.txt](clean_install_freeze.txt). Основные версии совпали с requirements-verified.txt; импорт torch сообщает 2.14.0+cpu, CUDA недоступна.

## Команды и результаты

Команды выполнялись из корня нового клона, после `python -m venv .venv` и активации `.\.venv\Scripts\Activate.ps1`. Для CPU заданы OMP_NUM_THREADS=2 и MKL_NUM_THREADS=2, как теперь показано в README. Датасет прочитан из существующей распакованной копии MVTec AD; сами данные не переустанавливались.

| Команда | Наблюдаемый результат |
| --- | --- |
| python -m pip install -r requirements-verified.txt | все закреплённые зависимости установились без ошибок |
| python -m pip check | No broken requirements found; также после установки зависимостей отчёта |
| python -m unittest discover -s tests -v | 14 тестов прошли |
| python -m compileall -q src scripts tests | код завершения 0 |
| python scripts/analyze_dataset.py --data-root "<MVTec AD>" | 15 категорий, 3629 train/good, 1725 test, 1258 масок, 0 критических проблем и 0 предупреждений |
| python -m src.train_padim --data-root "<MVTec AD>" --device cpu | новые статистики bottle/cable/carpet; 209/224/280 нормальных изображений |
| python -m src.evaluate_padim --data-root "<MVTec AD>" --results-dir results/integration/padim --device cpu | все три категории оценены; 19 визуализаций |
| python -m src.train_patchcore --data-root "<MVTec AD>" --device cpu | новые модели; банки 214/229/287; сохранён манифест обучения |
| python -m src.evaluate_patchcore --config configs/integration_patchcore.yaml --data-root "<MVTec AD>" --device cpu | 350 уникальных записей, 6 отдельных визуализаций |
| python scripts/validate_results.py | сводная таблица, согласованные количества, Image AUROC по per-image CSV, допустимые границы метрик |
| python -m pip install -r requirements-report.txt | установлены python-docx 1.2.0 и lxml 6.2.0 |
| python scripts/build_report.py | DOCX успешно создан в outputs; все внутренние файлы DOCX побайтово совпали с ранее визуально проверенной версией; 4 таблицы, 3 встроенных рисунка |

Все CLI завершились с кодом 0. После установки дополнения для отчёта повторены полный набор тестов, compileall и pip check.

## Найденная проблема и исправление

После основной установки команда `python scripts/build_report.py` завершалась с кодом 1: `ModuleNotFoundError: No module named 'docx'`. README упоминал python-docx, но не содержал команды установки, а пояснение в скрипте ссылалось на специальное окружение автора.

Добавлен отдельный requirements-report.txt с проверенной версией python-docx==1.2.0. README теперь явно показывает установку этого дополнения и сборку отчёта, указывает Python 3.13 x64, рабочий каталог и проверенные параметры потоков CPU. Пояснение скрипта больше не требует специального окружения. Исходно неудачная команда повторена после установки дополнения и прошла.

## Сверка качества с опубликованными результатами

Сравнивались три метрики по ключу model/category; времена инференса в сверку качества не входят.

| Модель | Максимальное отличие Image AUROC | Pixel AUROC | AUPRO |
| --- | ---: | ---: | ---: |
| PaDiM | 0 | 8.80e-10 | 1.38e-8 |
| PatchCore | 0 | 0 | 0 |

У PatchCore совпали также пути, метки и все 350 image scores. Сводные таблицы полного EDA совпали с исходными результатами Даудова. Результаты чистого прогона создавались в отдельном клоне; опубликованные CSV первоначальных экспериментов не перезаписывались.

## Границы проверки

Проверен рекомендованный путь README: Windows x64, Python 3.13.7, CPU, requirements-verified.txt и дополнительный requirements-report.txt. Linux, macOS, GPU, другие версии Python и альтернативные незакреплённые файлы зависимостей отдельно не проверялись. Использован существующий базовый интерпретатор Python; новый образ операционной системы не создавался. Модели по-прежнему оценены на трёх пилотных категориях, а EDA — на всех 15.
