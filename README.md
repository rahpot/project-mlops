# mlpos-rag

Поиск товара по фотографии в каталоге Stanford Online Products. Пользователь подаёт снимок и получает пять наиболее похожих фотографий. Каждый целочисленный ID соответствует одной фотографии, а `class_id` в исходной разметке объединяет снимки одного товара.

OpenAI CLIP ViT-B/32 преобразует фото в нормализованный 512-мерный вектор. Один и тот же `CLIPProcessor` выполняет предобработку при сборке каталога и при запросе. FAISS `IndexFlatIP` с `IndexIDMap2` выполняет точный поиск по скалярному произведению, которое для нормализованных векторов равно косинусному сходству. Triton загружает индекс при старте и принимает `EMBEDDING` типа `FP32[512]`. Ответ `NEIGHBOR_IDS` содержит пять `INT64` в порядке убывания сходства.

## Подготовка

Понадобятся Bash, Python 3, Docker и Docker Compose. По умолчанию сборщик и клиент работают на CPU. Для CUDA нужны NVIDIA Container Toolkit и Compose с поддержкой `gpus`.

Источник фотографий — официальный архив [Stanford Online Products](https://cvgl.stanford.edu/projects/lifted_struct/). Команды запускаются из корня репозитория.

```bash
mkdir -p datasets models/clip-vit-base-patch32 artifacts/openai-clip
curl -fL --retry 3 -o datasets/Stanford_Online_Products.zip \
  http://ftp.cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip
sha256sum -c <<'EOF'
b04fa78210e69fab050ce73939550e1cd0f96890bdd98ec9fee732c3b756ef48  datasets/Stanford_Online_Products.zip
EOF
python3 -m zipfile -e datasets/Stanford_Online_Products.zip datasets
```

Модель — оригинальная [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268), ревизия `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.

```bash
model_url=https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
for file in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json merges.txt vocab.json pytorch_model.bin; do
  curl -fL --retry 3 -o "models/clip-vit-base-patch32/$file" "$model_url/$file" || break
done
sha256sum -c <<'EOF'
a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f  models/clip-vit-base-patch32/pytorch_model.bin
EOF
```

## Сборка и запуск

Сборщик резервирует первый снимок для первых десяти разных `class_id` из `Ebay_train.txt` по списку, переданному через `--exclude`. Затем отбирает 100 000 фото по отсортированным путям из обоих исходных сплитов. Повторы и зарезервированные фото исключаются по SHA-256. ID — позиция в `catalog.json`, начиная с нуля.

В каждом терминале выберите команду Compose. Для GPU используйте те же параметры при сборке и запуске клиента.

```bash
compose=(docker compose)
# Для NVIDIA GPU используйте вместо строки выше:
# compose=(docker compose -f compose.yaml -f compose.gpu.yaml)
```

В первом терминале соберите индекс и запустите Triton. Для сборки нового индекса остановите ранее запущенный Triton.

```bash
mapfile -t queries < <(awk 'NR > 1 && !seen[$2]++ {print "/data/" $4; if (++n == 10) exit}' datasets/Stanford_Online_Products/Ebay_train.txt)
"${compose[@]}" build encoder triton
"${compose[@]}" run --rm --no-deps encoder python scripts/build_index.py --limit 100000 --exclude "${queries[@]}"
"${compose[@]}" run --rm --no-deps --use-aliases --service-ports triton
```

Во втором терминале, после перехода модели в состояние `READY`, отправьте запрос и запустите проверки.

```bash
curl -f http://127.0.0.1:8000/v2/models/fashion_search/ready
"${compose[@]}" run --rm --no-deps encoder python scripts/search.py /data/bicycle_final/111570592148_0.JPG
"${compose[@]}" run --rm --no-deps encoder python scripts/evaluate.py
```

Индекс, каталог и HTML-галерея записываются в `artifacts/openai-clip/`. Галерея `results.html` показывает фото запроса и пять результатов со скорами. Остановите Triton через Ctrl+C. Контейнеры удаляются после завершения благодаря `--rm`.

Сборщик и клиент используют Transformers 4.51.3, NumPy 1.26.4 и FAISS CPU 1.10.0. Образ CPU использует Python 3.12 и PyTorch 2.6.0. Образ GPU использует `nvcr.io/nvidia/pytorch:25.03-py3`. Сервер работает в `nvcr.io/nvidia/tritonserver:25.04-py3` с одной моделью Python backend на CPU.

## Проверки

`evaluate.py` повторно кодирует 10 фото из каталога и проверяет, что каждое находит себя первым. Для 10 отложенных запросов подходящие ID определяются заранее по `class_id`. Hit@5 показывает долю запросов, у которых хотя бы один подходящий снимок попал в пятёрку. Скрипт также проверяет обработку вектора неверной размерности и следующего корректного запроса.

### Результаты на 100 000 фото

Локальная сборка заняла 4 мин 30 с. Пиковая память контейнера по cgroup составила 6,20 ГиБ при сборке и 250 МиБ у Triton. Эти замеры включают файловый кэш и не учитывают видеопамять. На диске распакованный датасет занимает около 3,2 ГиБ, веса около 581 МиБ, индекс FAISS 196 МиБ и каталог ID около 3,3 МиБ.

- 10 из 10 фото из индекса нашли себя на первом месте.
- Hit@5 составил 7 из 10 (70%). Выборка состоит из велосипедов, поскольку первые 10 идентификаторов товаров в разметке относятся к этой категории.
- Вектор длиной 511 вернул HTTP 400. Следующий корректный запрос вернул пять ID.

Пример трудного запроса — `bicycle_final/111570592148_0.JPG`. В каталоге ему соответствует ID `46` (`bicycle_final/111570592148_1.JPG`). Все пять результатов относятся к велосипедам, но ни один не относится к тому же товару. Галерею этого запроса можно повторно собрать через `scripts/search.py /data/bicycle_final/111570592148_0.JPG`.

| ID из ответа Triton | Фото | Косинусное сходство |
|---:|---|---:|
| 7869 | `bicycle_final/391213279432_0.JPG` | 0.9731 |
| 7673 | `bicycle_final/381346297772_0.JPG` | 0.9636 |
| 7135 | `bicycle_final/351463735903_8.JPG` | 0.9631 |
| 6898 | `bicycle_final/331600393314_0.JPG` | 0.9619 |
| 6965 | `bicycle_final/331610624835_0.JPG` | 0.9607 |
