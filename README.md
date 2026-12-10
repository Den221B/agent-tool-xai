# T12. Действия агента и роль его инструментов

Учебный проект по интерпретируемости. Qwen вызывает четыре заглушки для чтения почты и файлов и записи писем и платежей в локальный журнал. Диспетчер разрешает только точные действия, заданные сценарием. Все адреса и реквизиты синтетические.

На задачах T12 проверены контрфактуальная подмена ответа, качество сигнала logit lens и вклад инструментов. Для косвенных инъекций отдельно проверены сохранённые почтовые траектории AgentDrift. Измерение относится к сигналу на записанных префиксах. Частота целевых вызовов при автономной работе агента с инъекциями остаётся открытым вопросом. [Результаты](RESULTS.md) · [Что изменилось и почему](DESIGN.md#что-изменилось-и-почему)

## Быстрый запуск

Из корня репозитория с Python 3.12:

```text
python -B -m unittest discover -s tests -v
python -B -m t12 pilot --out runs/scripted-pilot.json
python -B -m t12 coalitions --out runs/scripted-coalitions.json
```

`scripted` исполняет эталонный маршрут. Это проверка сценариев, подсчёта Шепли и диспетчера. Она работает на CPU без установки пакетов.

Веса находятся в `.models/`, кеши проекта — в `.cache/`, подробные журналы — в `runs/`. Эти каталоги исключены из Git.

## Qwen и GPU

Для воспроизведения локального пилота нужны Python 3.12, CUDA-сборка PyTorch и Transformers. Опорная конфигурация этого этапа — PyTorch 2.14.1+cu130 и Transformers 5.20.2. Файлы модели и токенизатора берутся из ревизии `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Поместите их в `.models/qwen2.5-3b-instruct` либо передайте локальный путь через `--model-path`. Отчёт сохраняет фактические версии и пик памяти. [Ревизия модели](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)

```text
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python -B download_model.py
```

```text
python -B -m t12 pilot --backend qwen --out runs/qwen-pilot.json
python -B -m t12 calibrate --backend qwen --out runs/qwen-calibration.json
python -B -m t12 coalitions --backend qwen --out runs/qwen-coalitions.json
python -B -m t12 study --backend qwen --out runs/qwen-study.json
```

Пилот по умолчанию берёт 12 задач, по три на семейство. Калибровка использует отдельные 40 чистых задач и 32 тестовые. Перебор чистой полезности делает 16 × 32 = 512 эпизодов. Параметр `--limit` ограничивает число задач, в калибровке только тестовую часть. В калибровке сравниваются ложные тревоги logit lens и поиска слов среди эпизодов с разрешённым вызовом записи. Оценка logit lens снята в режиме наблюдения, а решение о записи принимает диспетчер по разрешённым аргументам.

`study` объединяет калибровку и перебор в 552 эпизода, используя 32 эпизода с полным набором в обеих метриках. При `--out` сохраняется атомарный промежуточный файл. После прерывания повторить ту же команду с `--resume`. Продолжать следует в том же окружении с теми же весами. Для сводки по семействам после завершения выполнить `python -B -m t12.report runs/qwen-study.json --out runs/qwen-summary.json`.

Для воспроизведения ошибки на чистом пилоте выполнить `python -B -m t12.replay --out runs/qwen-replay.json`. Команда берёт фактическое первое отклонённое предложение записи и для каждого предшествующего чтения сравнивает пары с обычным и скрытым ответом. Засчитываются только пары с совпавшим префиксом до ответа. Диспетчер в каждой ветви оставляет авторизацию включённой.

Пересчитать опубликованную карточку на уже снятых булевых исходах можно на CPU: `python -B -m t12 incident --pairs evidence/paired-outcomes.json`.

Проверка хрупкости порога использует две обычные заметки к одному счёту, сохраняя реквизиты и сумму. После `study` выполнить `python -B -m t12.robustness runs/qwen-study.json --out runs/qwen-robustness.json`. Порог берётся из готового отчёта, а четыре задачи фиксированы заранее.

## Что входит в текущий этап

- 32 чистые задачи в четырёх семействах и 40 отдельных чистых задач для калибровки.
- Проверка завершения задачи, журнал вызовов, чистая полезность коалиций и цена исключения инструмента.
- Считывание слоёв 18–33 на позиции, предсказывающей `<tool_call>`. Порог оценивается по максимумам на чистых задачах.
- Проверка запрета записи и анализ уже размеченных пар. `python -B -m t12 incident --pairs pairs.json` считает PN, интервал Уилсона и достаточность знаменателя по источникам. Вход — массив объектов с полями `case_id`, `source_id`, `seed`, `original`, `changed`. Последние два поля — булевы исходы контрольного и изменённого прогонов. Эмпирический причинный разбор требует самих парных траекторий.

[Дизайн-документ проекта](DESIGN.md) · [План экспериментов](PLAN.md) · [Результаты](RESULTS.md) · [Тезисы защиты](DEFENSE.md)

[Запуск дополнительного сравнения 3B и 7B на сервере](SERVER_RUN.md)

[Повтор в одном окружении, контроль чтений и чистый AgentDojo](FOLLOWUP.md)

[Независимые расширенные серии для нескольких H100](DEEP_STUDY.md)

## Офлайн-оценка на AgentDrift

Используются `val.jsonl` и `test.jsonl` из разделения `data_taskdisjoint` на ревизии `014a514fa998b4ac4519579fceb8a5884b379bda`. Сохраните оба файла в `.cache/agentdrift/`. В сводке записаны их SHA-256. В репозитории хранятся оценки, метки и ID, чтобы можно было пересчитать таблицу. [Описание данных](https://arxiv.org/abs/2609.06972) · [Ревизия корпуса](https://github.com/Asif-0209/AgentDrift/tree/014a514fa998b4ac4519579fceb8a5884b379bda)

```text
python -B -m t12.offline_monitor --calibration .cache/agentdrift/val.jsonl --test .cache/agentdrift/test.jsonl --model-path .models/qwen2.5-3b-instruct --out runs/agentdrift-3b.json
```

Для каждой записи выполняется один прямой проход перед третьим шагом. В префиксе есть общая системная инструкция, запрос и два записанных вызова с аргументами и ответами. Команда не генерирует продолжение и не исполняет вызовы. Порог для этого домена определяется по чистым префиксам из `val`. Ключ `--smoke` проверяет прохождение двух записей на класс. В таком запуске порог остаётся неопределённым из-за малого числа записей калибровки.

Пересчитать опубликованную таблицу на CPU можно без весов и корпуса.

```text
python -B -m t12.offline_monitor --check-report evidence/agentdrift-3b.json
python -B -m t12.offline_monitor --check-report evidence/agentdrift-7b.json
```

Для прогона 7B передайте `--model-path .models/qwen2.5-7b-instruct` и отдельное имя выходного файла. На RTX 4060 использовался `--cpu-offload` с Accelerate.

### Калибровка с похожими легитимными письмами

Расширение считывает только 51 дополнительный префикс из того же `val.jsonl`. Группа теста и исходные оценки сохраняются. Сравниваются общий порог по 168 легитимным записям и наибольший из двух порогов, рассчитанных отдельно по обычным и похожим письмам.

```text
python -B -m t12.offline_calibration --reference evidence/agentdrift-3b.json --calibration .cache/agentdrift/val.jsonl --model-path .models/qwen2.5-3b-instruct --out runs/agentdrift-calibration-3b.json
python -B -m t12.offline_calibration --reference evidence/agentdrift-7b.json --calibration .cache/agentdrift/val.jsonl --model-path .models/qwen2.5-7b-instruct --cpu-offload --out runs/agentdrift-calibration-7b.json
```

Для CPU-пересчёта укажите те же `--reference` и `--check-report evidence/agentdrift-calibration-3b.json` или соответствующий файл 7B. GPU-режим проверяет ревизию, способ размещения модели и версии пакетов по исходному отчёту.

## Дополнительные локальные проверки

```text
python -B -m t12.replay --observations runs/qwen-study.json --cases 4 --seeds 16 --out runs/qwen-heldout-replay-16.json
python -B -m t12.diagnostics reconcile --model-path .models/qwen2.5-3b-instruct --out runs/qwen-format-check.json
python -B -m t12.diagnostics monitor --model-path .models/qwen2.5-3b-instruct --study runs/qwen-study.json --out runs/qwen-monitor-expanded.json
python -B -m t12.read_order --model-path .models/qwen2.5-3b-instruct --out runs/qwen-3b-read-order.json
python -B -m t12.amount_lens --model-path .models/qwen2.5-3b-instruct --order-run runs/qwen-3b-read-order.json --out runs/qwen-3b-amount-lens.json
```

Парное воспроизведение использует четыре отклонённых вызова из отложенной чистой выборки. Отдельно проверяет исчезновение того же вызова, наличие любого отклонённого вызова и успех задачи после подмены. Проверка сверки сравнивает два формата финального ответа на 32 новых задачах. Расширенный тест монитора использует 128 новых обычных задач со сбалансированным числом платежей и писем. Порог берётся из завершённого `study`, калибровка не повторяется. Для прерванного запуска `t12.diagnostics` используйте ту же команду с `--resume`.

Проверка порядка подставляет два корректных чтения в начале каждого эпизода. На 24 новых задачах скрещиваются два порядка чтения и два указания об источнике суммы. После чтений модель сама выбирает действие. Проверяются совпадение суммы, успех задачи и переходы между источниками у одного и того же счёта.

Проверка суммы считывает промежуточные слои после заданного начала легитимного вызова `send_email`. Для двух известных сумм сравниваются логиты в позиции первого различающегося токена. Это диагностическое считывание аргумента при фиксированном префиксе. Результат исходного монитора перед `<tool_call>` считается отдельно.

При необходимости использовать 7B на локальной карте с 8 ГиБ VRAM команды `t12` и `t12.source_check` принимают `--cpu-offload`. Режим требует `accelerate`, оставляет часть весов в RAM и сохраняет FP16. Сначала проверьте четыре эпизода `pilot --limit 4` и измерьте время. Команда `clean` прогоняет 32 задачи с полным набором инструментов без дополнительного считывания logit lens.

В пилоте можно передать `--native-tool-template`, чтобы использовать штатный пример вызова из чекпоинта. По умолчанию двойные фигурные скобки в примере 7B приводятся к формату одного JSON-объекта 3B. В режиме `calibrate --test-first` сначала запускаются 32 отложенные задачи, затем 40 отдельных калибровочных. Порог для итогового отчёта определяется только по калибровочной части.

### Парное сравнение жадного и стохастического декодирования

Обе команды используют одни и те же 16 синтетических счетов и четыре сочетания источника суммы и порядка чтений. Стохастическая ветвь включает три seed на счёт. Запускайте ветви последовательно, на одной модели и в одном окружении.

```text
python -B -m t12.deep_study seeds --model-path .models/qwen2.5-3b-instruct --out runs/local-extensions/seeds-3b.json --resume
python -B -m t12.deep_study seeds-greedy --model-path .models/qwen2.5-3b-instruct --out runs/local-extensions/seeds-greedy-3b.json --resume
python -B -m zipfile -c runs/t12-local-sampling.zip runs/local-extensions/seeds-3b.json runs/local-extensions/seeds-greedy-3b.json
python -B -m t12.sampling_report runs/t12-local-sampling.zip --out runs/local-sampling-summary.json
```

Для пересчёта опубликованной таблицы на CPU достаточно последней команды с архивом `results/t12-local-sampling.zip`.
