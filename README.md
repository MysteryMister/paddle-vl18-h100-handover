# PaddleOCR-VL 1.8 и LiteLLM для RHEL 9 / H100

**Начните с [START-HERE.md](START-HERE.md)** — там команды загрузки весов, сборки из зеркал, запуска контейнеров и первого запроса OCR. После запуска используйте [H100-ACCEPTANCE.md](H100-ACCEPTANCE.md) для проверки производительности и качества на целевой GPU.

В комплекте код адаптера, сборка двух образов, конфигурации OCR и инструменты приёмки. Веса трёх моделей передаются отдельно и подключаются к OCR-контейнеру при запуске. OCR-образ использует CUDA 12.9.1 и Ubuntu 24.04 внутри контейнера. На RHEL 9 нужны совместимый драйвер NVIDIA и Docker с NVIDIA Container Toolkit или Podman с настроенным NVIDIA CDI.

PaddleOCR и PaddleX закреплены на 3.8.0, PaddlePaddle GPU на 3.3.1, vLLM на 0.19.0, LiteLLM на 1.113.4. vLLM устанавливается из опубликованного wheel с PyTorch CUDA 12.9. LiteLLM вызывает локальный адаптер через Mistral OCR, адаптер вызывает PaddleX `/layout-parsing`.

## Сборка и передача образов

Из каталога комплекта соберите образы на Linux x86_64 с доступом к разрешённым зеркалам. Для создания образов GPU не требуется. Для полностью закрытой VM соберите образы там, где доступны зеркала, затем передайте их как Docker-архив.

```bash
docker build --platform linux/amd64 --file deploy/Dockerfile.gpu \
  --tag paddle-litellm-ocr:vl1.8-runtime-cu129 .
docker build --platform linux/amd64 --file deploy/Dockerfile.litellm \
  --tag litellm-paddle-handover:1.113.4 .
```

- Для GPU-образа есть параметры `CUDA_IMAGE`, `UBUNTU_MIRROR`, `PIP_INDEX_URL`, `TORCH_INDEX_URL` и `PADDLE_GPU_INDEX_URL`. Для LiteLLM — `PYTHON_IMAGE` и `PIP_INDEX_URL`. Подставляйте URL внутренних зеркал без секретов.
- Зеркала должны отдавать именно CUDA 12.9 wheels PyTorch 2.10.0, torchvision 0.25.0, torchaudio 2.10.0 и PaddlePaddle GPU 3.3.1. Публичный PyPI и специализированные GPU-индексы имеют разные наборы файлов.
- `UBUNTU_MIRROR` — зеркало Ubuntu со всеми нужными pocket, включая `noble-security`. При сборке в закрытом контуре базовые образы должны быть уже загружены либо доступны во внутреннем registry.
- GPU-образ собирается из базового NVIDIA CUDA и Python-пакетов. Модельный каталог исключён из сборки и нужен при запуске.

```bash
set -o pipefail
docker save paddle-litellm-ocr:vl1.8-runtime-cu129 litellm-paddle-handover:1.113.4 \
  | gzip > paddle-vl18-runtime-images.tar.gz
sha256sum paddle-vl18-runtime-images.tar.gz > paddle-vl18-runtime-images.tar.gz.sha256

# На целевой VM.
sha256sum --check paddle-vl18-runtime-images.tar.gz.sha256
docker load --input paddle-vl18-runtime-images.tar.gz
```

## Отдельная передача моделей

Модели ожидаются в каталоге со следующими подкаталогами.

```text
PaddleOCR-VL-1.8/
PP-DocLayoutV4/
PP-LCNet_x1_0_doc_ori/
```

Если передаются официальные файлы `*_infer.tar`, утилита проверяет все SHA-256 по `deploy/models.sha256` и распаковывает их в новый каталог. Уже распакованный каталог с той же структурой можно передать скрипту запуска напрямую.

```bash
deploy/tools/prepare-models.sh /transfer/model-archives /srv/paddle-vl18-models
```

## Запуск и проверка

Первый запуск выполняйте в профиле `baseline`. Порт LiteLLM по умолчанию опубликован на `127.0.0.1:4000`. Для файловой системы с SELinux можно указать `OCR_SELINUX_LABEL=Z` для выделенных каталогов. Используйте `z`, если каталоги совместно используются несколькими контейнерами. Для Podman задайте `CONTAINER_ENGINE=podman` и при необходимости `OCR_CDI_DEVICE`. Используйте Podman для загрузки образов, если запуск также будет через Podman.

```bash
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 32)"
export PADDLE_OCR_ADAPTER_API_KEY="sk-$(openssl rand -hex 32)"
export OCR_TEST_DIR=/srv/ocr-acceptance
mkdir -p "$OCR_TEST_DIR"
python3 deploy/tools/make-smoke-pdf.py "$OCR_TEST_DIR/smoke.pdf"

nvidia-smi
deploy/tools/run-stack.sh start /srv/paddle-vl18-models
docker inspect --format '{{.State.Health.Status}}' paddle-vl18-ocr
docker logs --tail 80 paddle-vl18-ocr
```

После статуса `healthy` выполните запрос через LiteLLM. Значение `LITELLM_MASTER_KEY` передаётся дочернему процессу из окружения.

```bash
docker exec --env LITELLM_MASTER_KEY paddle-vl18-ocr \
  /home/paddleocr/gateway-venv/bin/python /home/paddleocr/handover/benchmark.py \
  pdf /inputs/smoke.pdf --expect-pages 1 --warmups 0 --trials 1
```

Для smoke нужен результат с одной страницей и ненулевым числом символов Markdown. Затем повторите проверку на представительном PDF, включая таблицы и бледные сканы. В профилях используется PP-DocLayoutV4 с классификатором ориентации. UVDoc, коррекция перспективы V4 и межстраничная постобработка выключены.

## Профили приёмки

| `OCR_PROFILE` | Лимит PaddleX / vLLM | Vision encoder | KV-кэш |
|---|---:|---|---|
| `baseline` | 8 / 16 | Штатный | Автоматический |
| `native64` | 64 / 64 | Штатный | 8 GiB |
| `batched64` | 64 / 64 | Пакетное кодирование кропов | 8 GiB |
| `batched128` | 128 / 128 | Пакетное кодирование кропов | 8 GiB |

В профилях токенный бюджет по умолчанию равен 16 384. Сравните `native64` и `batched64` при одинаковых вводе, GPU и параметрах attention. Профиль `batched128` используйте для проверки масштабирования. Для смены профиля остановите комплект, затем запустите его с нужной переменной.

```bash
deploy/tools/run-stack.sh stop
OCR_PROFILE=batched64 deploy/tools/run-stack.sh start /srv/paddle-vl18-models
```

Для приёмки запустите два независимых теста на пустом сервере. Первый делает один прогревочный запрос PDF, затем измеряет три запроса. Для второго положите в `$OCR_TEST_DIR/pages` заранее отрендеренные PNG/JPEG и сравните несколько уровней клиентского параллелизма. PDF и набор страниц задаёт оператор.

```bash
docker exec --env LITELLM_MASTER_KEY paddle-vl18-ocr \
  /home/paddleocr/gateway-venv/bin/python /home/paddleocr/handover/benchmark.py \
  pdf /inputs/document.pdf --expect-pages 18

docker exec --env LITELLM_MASTER_KEY paddle-vl18-ocr \
  /home/paddleocr/gateway-venv/bin/python /home/paddleocr/handover/benchmark.py \
  pages /inputs/pages --concurrency 16
```

PDF-тест пишет полное время, выходные токены vLLM, причины завершения и выборочную задержку после последнего обычного ответа кропа до получения документа. Для метрики хвоста используется шаг опроса 250 мс. Когда обычные ответы закончились между последним опросом и HTTP-ответом, поле хвоста имеет значение `null`. При параллельной работе посторонних клиентов метрики vLLM относятся ко всему процессу. Тест потока пишет страницы в секунду и задержки p50 / p95. Его уровень параллелизма относится к запросам страниц, а лимиты профиля — к кропам.

## Повторы при генерации

По умолчанию клиент PaddleX пишет в журнал только числовые метаданные кропов, завершённых по лимиту длины или по детектору повторов. Для подробной диагностики включите `OCR_TRACE_CROPS=1`. Метки включают номер запроса, времена и число выходных токенов. Изображения и OCR-текст в эти события не входят.

Дополнительный профиль качества включается через `OCR_TEXT_REPETITION_DETECTION=1` при запуске. Он передаёт штатный `repetition_detection` vLLM только для текстовых кропов. Тестовые параметры — от 2 до 64 токенов в шаблоне и 8 повторов. На тестовом A10 эта настройка остановила три зацикливания досрочно. Генерация формул с меняющимся индексом всё равно дошла до лимита. Для приёмки сравните полноту распознавания с выключенной опцией, особенно для бледного текста и нумерованных списков.

```bash
deploy/tools/run-stack.sh stop
OCR_PROFILE=batched64 OCR_TEXT_REPETITION_DETECTION=1 \
  deploy/tools/run-stack.sh start /srv/paddle-vl18-models
docker logs paddle-vl18-ocr 2>&1 | grep 'OCR_CROP'
```

## FlashAttention на H100

vLLM 0.19.0 предпочитает FA3 на Hopper, когда расширение доступно и выбран backend `FLASH_ATTN`. Проверка ниже показывает возможности wheel на фактически видимом GPU. После запуска ориентируйтесь отдельно на строку `Using FlashAttention version` языковой части и на `OCR vision attention backend=...` в пакетном профиле, где выводится версия активного vision attention. Для A/B на одной H100 задайте при запуске `OCR_FLASH_ATTENTION_VERSION=2` и затем `3` с одинаковым профилем. По умолчанию выбор автоматический. Сравнивайте после прогрева и фиксируйте, какая версия реально выбрана в журнале.

```bash
docker run --rm --pull=never --gpus all \
  --entrypoint /home/paddleocr/vllm-venv/bin/python \
  paddle-litellm-ocr:vl1.8-runtime-cu129 /home/paddleocr/handover/flash-check.py
docker logs paddle-vl18-ocr 2>&1 | grep -E 'FlashAttention version|MMEncoderAttention|OCR vision attention'
```

[Выбор версии FA в vLLM 0.19.0](https://github.com/vllm-project/vllm/blob/v0.19.0/vllm/v1/attention/backends/fa_utils.py#L49-L95) · [Vision attention](https://github.com/vllm-project/vllm/blob/v0.19.0/vllm/model_executor/layers/attention/mm_encoder_attention.py#L190-L212) · [CUDA 12.9.1 и матрица драйверов](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)
