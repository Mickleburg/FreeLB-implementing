# FreeLB

Я реализовал дообучение языковой модели по статье [FreeLB](https://arxiv.org/abs/1909.11764). Метод добавляет возмущения к эмбеддингам, накапливает градиенты на нескольких проходах и обновляет веса после всей последовательности. За основу взял Algorithm 1 и [код авторов](https://github.com/zhuchen03/FreeLB).

На BERT-base и SST-2 получена validation accuracy **93,58%**. Обучение заняло около 1 часа 15 минут на одной Tesla T4. Подробности записаны в [результатах](results/README.md), объяснение метода — в [разборе статьи](research/RESEARCH_NOTES.md).

## Запуск

Нужен Python 3.10 или новее. Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m freelb train --config configs/bert_sst2.json
```

На Linux вместо `.\.venv\Scripts\python.exe` используется `.venv/bin/python`. Для обучения на GPU нужна CUDA-сборка PyTorch. Параметры задаются JSON-файлами в `configs/`; для нового запуска нужно выбрать свободный `output_dir`.

Для Kaggle есть [самостоятельный ноутбук](notebooks/FreeLB_Kaggle.ipynb). Его нужно импортировать, включить GPU и Internet, затем выполнить ячейки по порядку. Checkpoint и validation сохраняются каждые 100 обновлений. После интерактивного запуска нужно сохранить версию через Quick Save с включённым сохранением outputs. Для продолжения обучения в ноутбуке есть `RESUME_RUN_DIR`.

## Как устроен код

- `src/freelb/algorithm.py` — возмущения, L2-проекция, повторение dropout и накопление градиентов.
- `src/freelb/training.py` — цикл обучения, validation, выбор лучших весов и checkpoints.
- `src/freelb/data.py` — загрузка GLUE или локальных данных и токенизация.
- `src/freelb/config.py` — параметры и их проверка.
- `src/freelb/cli.py` — команды `train`, `evaluate` и `results`.

Поддерживаются BERT, RoBERTa и ALBERT, классификация, регрессия и multiple choice. Реализация использует FP32, eager attention и одно вычислительное устройство. Своим данным нужны поля `text`, необязательное `text_pair` и числовой `label`; для multiple choice — `question`, список `choices` и индекс ответа `label`.

## Как продолжить работу

Основной интерфейс — `from freelb import FreeLB, FreeLBConfig`. Метод `FreeLB(config).backward(model, batch)` накапливает градиенты, но не меняет веса. Модель должна быть в `train()`; батч содержит `input_ids`, `attention_mask` и `labels`. Обнуление градиентов, clipping и `optimizer.step()` выполняются снаружи. При накоплении батчей `loss_weight` задаёт долю примеров текущего батча в общем окне.

Для нового датасета обычно достаточно изменить конфигурацию и обработку данных. Изменения алгоритма находятся в `algorithm.py`, изменения обучения — в `training.py`. Проверки запускаются так:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Ноутбук содержит копию кода из `src/`. Перед загрузкой изменённой реализации в Kaggle нужно обновить эту копию:

```powershell
python notebooks/sync.py
```

## Результаты и веса

Сводка находится в [results.csv](results.csv), журнал, конфигурация и график — в `results/kaggle/`. Лучшая модель сохранена в [results/bert-sst2-freelb-model.zip](results/bert-sst2-freelb-model.zip). Это checkpoint на шаге 5100 вместе с tokenizer.

Архив модели хранится через Git LFS. После клонирования репозитория его можно скачать и распаковать из корня проекта:

```powershell
git lfs install --local
git lfs pull
python -m zipfile -e results/bert-sst2-freelb-model.zip .
```

Для этих команд нужен установленный [Git LFS](https://git-lfs.com/). После распаковки веса находятся в `results/kaggle/runs/bert-sst2-freelb/best/`. Они подходят для оценки и дальнейшего дообучения; состояния optimizer и scheduler в архив модели не входят.

Сохранённую модель можно проверить командой:

```powershell
.\.venv\Scripts\python.exe -m freelb evaluate --config configs/bert_sst2.json --checkpoint results/kaggle/runs/bert-sst2-freelb/best
```

Это один запуск с seed 42. Сравнение с обычным дообучением и проверка adversarial-устойчивости остаются отдельными экспериментами.
