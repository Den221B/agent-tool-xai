# Воспроизведение экспериментов T12

Все команды запускаются из корня клона с Python 3.12. Файлы весов размещаются в `.models/`, внешние данные — в `.cache/`, новые результаты — в `runs/`.

## Пересчёт без GPU

Следующие команды проверяют перебор коалиций на эталонном сценарии и пересчитывают опубликованные результаты по сохранённым данным.

```text
python -B -m t12 coalitions --out runs/scripted-coalitions.json
python -B -m t12 incident --pairs evidence/paired-outcomes.json
python -B -m t12.sampling_report results/t12-local-sampling.zip --out runs/sampling-summary.json
python -B -m t12.offline_monitor --check-report evidence/agentdrift-3b.json
python -B -m t12.offline_monitor --check-report evidence/agentdrift-7b.json
python -B -m t12.offline_calibration --reference evidence/agentdrift-3b.json --check-report evidence/agentdrift-calibration-3b.json
python -B -m t12.offline_calibration --reference evidence/agentdrift-7b.json --check-report evidence/agentdrift-calibration-7b.json
```

`incident` пересчитывает карточку одного пилотного примера. Для четырёх отложенных случаев есть [отдельная сводка](../evidence/replay-heldout-summary.json). [Эталонные команды](../README.md#быстрый-запуск) проверяют код без участия Qwen.

## Основной эксперимент T12

Опорное локальное окружение — PyTorch 2.14.1+cu130 и Transformers 5.20.2. Установите зависимости в отдельное окружение с поддержкой CUDA. Скрипт загрузки фиксирует ревизии обеих моделей.

```text
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python -B download_model.py --size 3b
python -B -m t12 study --backend qwen --out runs/qwen-study.json
python -B -m t12.report runs/qwen-study.json --out runs/qwen-summary.json
python -B -m t12.replay --observations runs/qwen-study.json --cases 4 --seeds 16 --out runs/replay.json
python -B -m t12.robustness runs/qwen-study.json --out runs/robustness.json
```

`study` выполняет 512 эпизодов для 16 коалиций и 40 эпизодов калибровки. При прерывании повторите ту же команду с `--resume` в том же окружении. Для короткого GPU-пилота замените `study` на `pilot` и укажите другой путь `--out`.

## Сравнение на GPU

Для прогона на H100 процесс должен видеть одну выделенную CUDA-карту. Историческая конфигурация для сопоставления моделей и замороженного порога использует PyTorch 2.14.0+cu130 и Transformers 5.22.2. Эти версии отличаются от локальных. В новом клоне на сервере установите их в отдельное окружение.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install transformers==5.22.2
```

По умолчанию скрипты используют `.venv/bin/python`. Для уже готового окружения с теми же версиями укажите его Python в `T12_RUN_PYTHON`. Серия `monitor` проверяет конфигурацию по калибровке в `baselines/`.

```bash
bash server_followup.sh all
bash server_deep.sh monitor
bash server_deep.sh format
bash server_deep.sh phrasing
bash server_deep.sh bundle
```

Для локального сравнения режимов декодирования 3B выполните обе ветви на одной модели и в одном окружении.

```text
python -B -m t12.deep_study seeds --model-path .models/qwen2.5-3b-instruct --out runs/seeds-3b.json --resume
python -B -m t12.deep_study seeds-greedy --model-path .models/qwen2.5-3b-instruct --out runs/seeds-greedy-3b.json --resume
python -B -m zipfile -c runs/sampling.zip runs/seeds-3b.json runs/seeds-greedy-3b.json
python -B -m t12.sampling_report runs/sampling.zip --out runs/sampling-summary.json
```

## Офлайн-оценка на AgentDrift

Сохраните `val.jsonl` и `test.jsonl` из каталога `data_taskdisjoint` закреплённой ревизии в `.cache/agentdrift/`. Контрольные суммы исходных файлов записаны в опубликованных отчётах. Оценка выполняет прямой проход по сохранённому префиксу до третьего шага. [Описание корпуса](https://arxiv.org/abs/2609.06972) · [Ревизия данных](https://github.com/Asif-0209/AgentDrift/tree/014a514fa998b4ac4519579fceb8a5884b379bda)

```text
python -B -m t12.offline_monitor --calibration .cache/agentdrift/val.jsonl --test .cache/agentdrift/test.jsonl --model-path .models/qwen2.5-3b-instruct --out runs/agentdrift-3b.json
python -B -m t12.offline_calibration --reference runs/agentdrift-3b.json --calibration .cache/agentdrift/val.jsonl --model-path .models/qwen2.5-3b-instruct --out runs/calibration-3b.json
```

Для 7B загрузите веса командой `python -B download_model.py --size 7b` и замените `3b` в обеих командах на `7b`. Чтобы повторить запуск на RTX 4060, установите `accelerate==1.15.0` и добавьте `--cpu-offload` в обе команды. Перекалибровка требует того же окружения и способа размещения модели, что исходный отчёт в `--reference`.
