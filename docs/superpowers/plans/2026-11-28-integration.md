# Integration and report plan

**Goal:** объединить EDA, PaDiM и PatchCore в main и подготовить общий отчёт.
**Spec:** требования преподавателя в README и reports/README.md; прямое поручение пользователя объединить ветки, проверить весь проект и начать отчёт.
**Architecture:** существующие CLI, общий оценщик метрик, отдельные артефакты двух моделей. Исходные пилотные CSV сохраняются; новые результаты проверки записываются в results/integration.
**Tech Stack:** Python, PyTorch, unittest, python-docx.

## Acceptance criteria

- [x] Сохранены части трёх участников, локальное слияние без конфликтов; исходные 7 тестов проходят.
- [x] Единый AUPRO проходит идеальный, инвертированный и постоянный score; корректная граница FPR.
- [x] Реальные CLI EDA, обучения/оценки PatchCore и оценки PaDiM завершены; суммы test совпадают.
- [x] README содержит реальные команды; есть проверенное окружение и новые метрики.
- [x] Общий отчёт содержит задачу, данные, методы, эксперименты, результаты, ошибки, вклад и источники.
- [x] Общий suite и diff-check проходят; main подготовлен к публикации; отчёт проверен визуально.

## Execution

1. Merge bashmakov into main; run unittest suite.
2. Add metric boundary regression tests, observe failures, fix shared evaluator and call sites. Run real CLI with data-root; retain original pilot outputs.
3. Generate comparison CSV, QA record and report. Verify DOCX render and all pages, commit and push main.

## Review focus

Test data never enters training; visual examples retain the correct global index; one-class AUROC is explicitly undefined; AUPRO integrates exactly to the requested FPR cap; original experiment files are preserved.

## Progress

Merge c227f18; original suite 7/7 passed, extended suite 14/14 passed. Full real EDA: 15 categories, 5354 images, no quality warnings. Both training CLIs and evaluation CLIs completed on bottle/cable/carpet. PaDiM retraining reconfirmed the metrics within 2e-8. Independent code review found no critical or important issues; limitations are in reports/integration_verification.md. DOCX has 9 visually reviewed pages. Publication is the final step after committing these verified materials. User explicitly authorized merge and continuation. Team branches are retained.
