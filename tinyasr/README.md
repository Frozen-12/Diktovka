# TinyASR в «Диктовке»

[TinyASR](https://github.com/dkaraush/tinyasr) — лёгкий движок распознавания речи от Telegram
(лицензия GPL-3.0-or-later): одна языковая модель занимает ~30 МБ и быстро работает на процессоре,
без видеокарты и интернета.

## Как включить

В `config.json` укажите:

```json
"model": "tinyasr"
```

и перезапустите «Диктовку». Подойдут также написания `Tiny TSR`, `tiny-tsr`, `tiny_asr`.
Чтобы вернуться к Whisper, верните `"model": "large-v3-turbo"` (или `"small"` и т. п.).

- Язык берётся из `"language"` (`ru`, `en`, `uk` — файл `en-ru-uk`, другие языки — свой файл).
- Модель для языка и `silero_vad.onnx` лежат в `models\tinyasr\`. Если нужного файла нет,
  при первом запуске он скачается (~30 МБ) с проверкой размера и SHA-256.
- `device`, `prompt` и `auto_send` к TinyASR не относятся; `auto_send` по-прежнему работает.
- Дополнительно можно задать `"tinyasr_threads": 4` (по умолчанию до 4 потоков).

## Проверка

```powershell
.\venv\Scripts\python.exe diktovka.py --download        # загрузить и проверить модель из config.json
.\venv\Scripts\python.exe diktovka.py --test file.wav   # распознать файл
```

## Файлы

- `tinyasr.dll` — движок TinyASR с C API, сборка из исходников (ревизия `b96f6cd`, см. `build.ps1`).
- `models.json` — адреса, размеры и SHA-256 моделей (из проекта
  [tinyasr-python](https://github.com/yshalsager/tinyasr-python), GPL-3.0).
- `tinyasr.h` — заголовок C API, `LICENSE`, `LICENSE-EXCEPTION.md` — лицензии TinyASR.
- `build.ps1` — пересобрать `tinyasr.dll` из исходников (нужны git и интернет; Rust скачается сам).
