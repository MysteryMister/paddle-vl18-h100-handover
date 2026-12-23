# Запуск PaddleOCR-VL 1.8 на корпоративной VM

## 1. Подготовить код и модели

Клонируйте репозиторий на машину с доступом к GitHub. Если целевая VM работает в закрытом контуре, перенесите распакованный код и три архива моделей на неё разрешённым способом. Для автономной сборки на Linux нужны доступные внутренние зеркала.

- `deploy/` — Dockerfile, настройки OCR, скрипты запуска и тестов.
- `paddle_litellm_ocr/` — Python-адаптер между LiteLLM и PaddleX.
- `H100-ACCEPTANCE.md` — последующие эксперименты с производительностью и качеством.

```bash
git clone https://github.com/MysteryMister/paddle-vl18-h100-handover.git
cd paddle-vl18-h100-handover
```

Загрузите три официальных архива весов из PaddlePaddle BOS в локальный `model-archives/` либо поместите в этот каталог уже переданные архивы.

```bash
mkdir -p model-archives
model_url=https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0
for model in PaddleOCR-VL-1.8 PP-DocLayoutV4 PP-LCNet_x1_0_doc_ori; do
  curl -fL --retry 3 "$model_url/${model}_infer.tar" \
    -o "model-archives/${model}_infer.tar"
done
```

Архивы занимают около 2 ГБ. `deploy/models.sha256` фиксирует использованные версии файлов. Если скачанные файлы изменятся у источника, скрипт распаковки сообщит о несовпадении контрольной суммы. Уже проверенная переданная копия также подходит.

Результат сборки — два локальных образа. Первый содержит PaddlePaddle, vLLM, PaddleX и адаптер OCR. Второй содержит LiteLLM. При запуске оба контейнера подключаются к общей сети, а первый получает три распакованные модели через read-only mount. Клиент отправляет PDF через LiteLLM на `http://127.0.0.1:4000/v1/ocr`.

## 2. Проверить окружение и распаковать модели

На VM откройте Bash и выполните из каталога `paddle-vl18-h100-handover`.

```bash
nvidia-smi
docker info
```

Для запуска Docker должен поддерживать NVIDIA GPU (`nvidia-container-toolkit`). Вариант Podman с NVIDIA CDI описан в [README.md](README.md). Все последующие команды иллюстрируют Docker.

Распакуйте и проверьте три модели штатным скриптом. Он создаст каталог `models` и проверит SHA-256 исходных архивов. Команда рассчитана на первый запуск, когда каталог ещё отсутствует.

```bash
deploy/tools/prepare-models.sh "$PWD/model-archives" "$PWD/models"
```

## 3. Собрать образы из зеркал

Если все публичные источники пакетов и Docker-образы доступны с машины сборки, можно выполнить команды `docker build` без дополнительных `--build-arg` из раздела сборки в [README.md](README.md).

Агенту нужно выяснить адреса ресурсов внутри компании и подставить их в переменные ниже. URL и имена образов в угловых скобках — места для замены. В предоставленных файлах эти значения заранее неизвестны.

- `CUDA_IMAGE` — локальный или внутренний образ, предпочтительно эквивалент `nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04`.
- `PYTHON_IMAGE` — локальный или внутренний образ Python, предпочтительно эквивалент `python:3.12-slim`.
- `UBUNTU_MIRROR` — источник Ubuntu 24.04 для системных пакетов, включая `noble-security`.
- `PIP_INDEX_URL` — зеркало Python-пакетов, включая `vllm==0.19.0`, PaddleOCR/PaddleX 3.8.0 и LiteLLM 1.113.4.
- `TORCH_INDEX_URL` — источник CUDA 12.9 wheels `torch==2.10.0+cu129`, `torchvision==0.25.0+cu129`, `torchaudio==2.10.0+cu129`.
- `PADDLE_GPU_INDEX_URL` — источник CUDA 12.9 wheel `paddlepaddle-gpu==3.3.1`.

Если корпоративное pip-зеркало объединяет все эти пакеты и wheel-варианты, используйте его адрес во всех трёх переменных. В противном случае понадобится соответствующий дополнительный внутренний источник. Агент проверит фактически доступные базовые образы, версии пакетов и доступ к зеркалам из среды сборки. Если эквивалентов нет, ему нужно определить, какого конкретно артефакта не хватает, прежде чем менять версии.

```bash
export CUDA_IMAGE='<имя CUDA-образа во внутреннем registry или локальный tag>'
export PYTHON_IMAGE='<имя Python-образа во внутреннем registry или локальный tag>'
export UBUNTU_MIRROR='<URL зеркала Ubuntu>'
export PIP_INDEX_URL='<URL pip-зеркала>'
export TORCH_INDEX_URL='<URL зеркала torch CUDA 12.9>'
export PADDLE_GPU_INDEX_URL='<URL зеркала paddlepaddle-gpu CUDA 12.9>'
```

Соберите из папки `paddle-vl18-h100-handover`.

```bash
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
  --build-arg CUDA_IMAGE="$CUDA_IMAGE" \
  --build-arg UBUNTU_MIRROR="$UBUNTU_MIRROR" \
  --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" \
  --build-arg TORCH_INDEX_URL="$TORCH_INDEX_URL" \
  --build-arg PADDLE_GPU_INDEX_URL="$PADDLE_GPU_INDEX_URL" \
  --file deploy/Dockerfile.gpu \
  --tag paddle-litellm-ocr:vl1.8-runtime-cu129 .

docker build --platform linux/amd64 \
  --build-arg PYTHON_IMAGE="$PYTHON_IMAGE" \
  --build-arg PIP_INDEX_URL="$PIP_INDEX_URL" \
  --file deploy/Dockerfile.litellm \
  --tag litellm-paddle-handover:1.113.4 .
```

Dockerfile GPU устанавливает vLLM из wheel. Он проверяет версию vLLM и CUDA PyTorch. Первая сборка может занять значительное время из-за объёма пакетов. Точный CUDA-образ, способ подключения зеркал и наличие wheel проверяются на корпоративной VM.

## 4. Первый запуск и smoke-test

В той же папке сгенерируйте ключи и тестовый PDF. Для повторных запусков сохраняйте нужные ключи в разрешённом корпоративном хранилище секретов.

```bash
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 32)"
export PADDLE_OCR_ADAPTER_API_KEY="sk-$(openssl rand -hex 32)"
export OCR_TEST_DIR="$PWD/test-inputs"
mkdir -p "$OCR_TEST_DIR"
python3 deploy/tools/make-smoke-pdf.py "$OCR_TEST_DIR/smoke.pdf"

OCR_PROFILE=baseline deploy/tools/run-stack.sh start "$PWD/models"
docker logs --tail 80 paddle-vl18-ocr
docker inspect --format '{{.State.Health.Status}}' paddle-vl18-ocr
```

Дождитесь `healthy`. Холодный старт может занять несколько минут. Если на RHEL 9 SELinux блокирует доступ к выделенным каталогам, README описывает `OCR_SELINUX_LABEL=Z` или `z` для общих каталогов.

Запустите один тест через LiteLLM.

```bash
docker exec --env LITELLM_MASTER_KEY paddle-vl18-ocr \
  /home/paddleocr/gateway-venv/bin/python /home/paddleocr/handover/benchmark.py \
  pdf /inputs/smoke.pdf --expect-pages 1 --warmups 0 --trials 1
```

Первый этап завершён, если тест вернул одну страницу, ненулевое значение `markdown_chars` и запрос успешно завершился.

Чтобы посмотреть сам OCR результата, отправьте PDF в multipart-запросе и сохраните JSON. В `pages[].markdown` будет текст распознанных страниц.

```bash
curl --fail-with-body --noproxy '*' \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -F 'model=paddleocr-vl-1.8' \
  -F 'table_format=html' \
  -F "file=@$OCR_TEST_DIR/smoke.pdf" \
  http://127.0.0.1:4000/v1/ocr > smoke-ocr.json
```

Для остановки обоих контейнеров используйте `deploy/tools/run-stack.sh stop`.

## 5. Что делать после первого теста

Продолжите по [H100-ACCEPTANCE.md](H100-ACCEPTANCE.md). Там описаны четыре профиля, сравнение скорости, проверка FlashAttention и детектор повторов в OCR. Перед переходом к его командам остановите первый baseline через `deploy/tools/run-stack.sh stop`, поскольку гайд приёмки задаёт отдельное имя стека и порт 4010. Повторно собирать образы уже не требуется. В текущем комплекте использованы версии, проверенные на A10. Сборку из корпоративных зеркал и запуск на H100 предстоит подтвердить.
