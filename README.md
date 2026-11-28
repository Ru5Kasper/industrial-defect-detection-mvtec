# Поиск промышленных дефектов на MVTec AD

Командный проект по обнаружению и локализации аномалий. Обе модели обучаются только на исправных объектах: PaDiM описывает распределения признаков, PatchCore строит банк нормальных патчей.

## Команда и материалы

| Участник | Выполненная часть |
| --- | --- |
| Даудов Даниил | EDA всех 15 категорий, качество данных, статистика и галереи |
| Сазанович | PatchCore, обучение, инференс, сохранение моделей и пилот |
| Башмаков Артём | PaDiM, интеграция, общий оценщик, проверки и отчёт |

- [Общий отчёт](reports/final_report.md) и [Word-версия](reports/final_report.docx).
- [Проверки объединённого проекта](reports/integration_verification.md).
- [Установка и полный запуск в чистом окружении](reports/clean_install_verification.md).
- [Сводные результаты общего оценщика](results/integration/comparison.csv).
- Исторические пилоты: [PaDiM](reports/padim_pilot.md), [PatchCore](reports/patchcore_pilot.md).
- [Описание датасета](reports/dataset_analysis.md), [инструкция EDA](docs/daudov_run.md).

## Установка

Для проверенного варианта установите 64-битный Python 3.13 и Git. Проверено на Windows x64, Python 3.13.7, CPU. Выполняйте команды из корня репозитория; окружение создаётся отдельно для этого проекта:

```powershell
git clone https://github.com/Ru5Kasper/industrial-defect-detection-mvtec.git
cd industrial-defect-detection-mvtec
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-verified.txt
python -m pip check
```

В Linux/macOS активируйте окружение командой `source .venv/bin/activate`.
`requirements.txt` и `requirements-patchcore.txt` содержат незакреплённые зависимости; подтверждённый запуск относится к `requirements-verified.txt`. Для GPU нужна подходящая сборка PyTorch; CPU-путь полностью поддерживается.

## Данные

Скачайте [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) и распакуйте так, чтобы корень содержал `bottle`, `cable`, `carpet` и остальные категории. Структура: `category/train/good`, `category/test/good`, `category/test/<defect>`, `category/ground_truth/<defect>/*_mask.png`.

Локальный путь передаётся через `--data-root`. Датасет распространяется по CC BY-NC-SA 4.0 и не загружается в Git. Обучающие CLI не используют test и ground_truth при построении модели.

## Проверка и запуск

В проверенном CPU-прогоне число вычислительных потоков ограничено двумя. Для такого же запуска в PowerShell перед командами обучения и оценки выполните:

```powershell
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
```

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
python scripts/analyze_dataset.py --data-root "<путь к MVTec AD>"
python -m src.train_padim --data-root "<путь к MVTec AD>" --device cpu
python -m src.evaluate_padim --data-root "<путь к MVTec AD>" --results-dir results/integration/padim --device cpu
python -m src.train_patchcore --data-root "<путь к MVTec AD>" --device cpu
python -m src.evaluate_patchcore --config configs/integration_patchcore.yaml --data-root "<путь к MVTec AD>" --device cpu
```

При первом обучении скачиваются ImageNet-веса ResNet-18. Модели/статистики находятся в `artifacts/padim/` и `artifacts/patchcore/`, исключённых из Git. Внешняя ссылка на веса пока не опубликована: для воспроизведения используются команды обучения. Загружайте только доверенные `.pt`-артефакты.

Размер входа 256 × 256, seed 42. Модели запускаются по трём пилотным категориям: `bottle`, `cable`, `carpet`. Полный анализ данных покрывает все 15 категорий, но качество моделей на остальных 12 не измерено. Для нового прогона на всех категориях измените список `dataset.categories`.

## Результаты

Среднее по трём категориям после повторной оценки общей функцией:

| Модель | Image AUROC | Pixel AUROC | AUPRO |
| --- | ---: | ---: | ---: |
| PaDiM | 0.9512 | 0.9806 | 0.9324 |
| PatchCore | 0.9640 | 0.9580 | 0.8817 |

AUPRO: 300 порогов, равный вес 8-связных областей, FPR ≤ 0.30 с линейной интерполяцией границы. Это приближённая метрика в разрешении 256 × 256. Новые результаты — в `results/integration/`; исходные пилотные таблицы `results/metrics.csv` и `results/patchcore_metrics.csv` сохранены без изменений. Небольшие различия старого и нового AUPRO объясняются изменением оценщика.

Порог для бинарного предсказания калибруется только по нормальному train. Он требует дополнительной проверки на отложенной норме: у PatchCore на carpet наблюдаются 20 ложных срабатываний из 28 исправных тестовых изображений. Тепловые карты имеют индивидуальную цветовую нормализацию. Скорости из разных запусков нельзя строго сравнивать из-за batch size и условий замера.

## Структура

`src/` — модели, загрузчики, CLI и общие метрики; `scripts/` — EDA, сверка результатов и сборка отчёта; `configs/` — параметры; `tests/` — тесты; `results/` — таблицы и компактные примеры; `reports/` — отчёты.

Для сборки DOCX установите дополнительные зависимости в активированное окружение:

```powershell
python -m pip install -r requirements-report.txt
python scripts/build_report.py
```

Готовый файл появится в `outputs/Итоговый_отчёт_MVTec_AD.docx`. Сборка DOCX и тесты проекта не требуют Word или LibreOffice. Источники методов приведены в общем отчёте.
