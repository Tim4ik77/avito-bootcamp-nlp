# Запуск моделей и обучение

По умолчанию `python infer.py` собирает `answer.csv` из файлов `q9.csv`, `q14.csv`, `q7.csv` и `qa.csv` в папке `reference/`. Чтобы собрать ответ из другой папки, укажите её через `--pred-dir`, например `python infer.py --pred-dir predictions`.

Для запуска самих моделей нужен флаг `--run-models`.

## Подготовка

Команды выполняются из корня репозитория в одной сессии Bash. Нужны Linux, Python 3.12 и видеокарта NVIDIA с CUDA. Для Qwen3-14B предусмотрено 32 ГБ видеопамяти. Модели запускаются по очереди. При первом запуске базовые модели загружаются с Hugging Face.

Положите исходный `test.csv` в папку `data/`. Для обучения добавьте туда `train.csv` и `val.csv`. Все три файла есть в папке `original/` [архива с данными](https://drive.google.com/file/d/1CuBN2cHP2EPYPSQSWL_AsEzTJzitms2x/view?usp=sharing), который использует ноутбук.

У моделей разные версии библиотек, поэтому для них нужны три окружения.

```bash
for env in q9 q14 q7-qa; do
  python3.12 -m venv ".venv-$env"
  ".venv-$env/bin/python" -m pip install -r "requirements/$env.txt"
done

export PYTHON_Q9="$PWD/.venv-q9/bin/python"
export PYTHON_Q14="$PWD/.venv-q14/bin/python"
export PYTHON_Q7="$PWD/.venv-q7-qa/bin/python"
export PYTHON_QA="$PYTHON_Q7"
```

## Запуск с готовыми весами

Скачайте [веса моделей с Google Drive](https://drive.google.com/drive/folders/117Cn3n2muutJyrIO7_2p0S3ARHjinf0F?usp=sharing). Поместите содержимое скачанной папки в `weights/` в корне репозитория. Внутри `weights/` должны лежать каталоги `q9`, `q14`, `q7`, `qa` и файл `SHA256SUMS`.

```bash
(cd weights && sha256sum -c SHA256SUMS)
"$PYTHON_Q9" infer.py --run-models
```

Отдельные прогнозы появятся в `predictions/`, общий ответ в `answer.csv`. Чтобы проверить пути и порядок запуска без загрузки моделей, добавьте к команде `--plan`. Для запуска одной модели укажите её имя, например `"$PYTHON_Q9" infer.py --run-models q9`. В этом случае обновится только `predictions/q9.csv`.

## Обучение

Для обучения нужны три исходных CSV. Готовые веса из архива не требуются. Используйте пустую папку `work/`.

```bash
"$PYTHON_Q9" -m pip install -r requirements/q9-fast.txt
"$PYTHON_Q9" train.py all --work work
"$PYTHON_Q9" infer.py --run-models --work work
```

[Подготовка данных](../prepare.py) выполняется автоматически. Для всех моделей использованы исходные метки.

| Модель | Обучение |
| --- | --- |
| Qwen3.5-9B | Одна эпоха на 19 831 очищенном диалоге train и дополнительный проход по 3 620 диалогам val |
| Qwen3-14B | Две эпохи на 23 451 диалоге из train и val |
| Qwen2.5-7B-Instruct | Одна эпоха на исходном train |
| ruRoBERTa-large | Три эпохи на исходном train, выбор лучшей эпохи по val |

Для Qwen2.5 и ruRoBERTa порог выдачи цены подбирается отдельно по категориям на val.
