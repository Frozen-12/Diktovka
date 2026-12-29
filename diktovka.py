# Диктовка – русский голосовой ввод в любое окно (Kimi, браузер, мессенджеры).
# F8 – начать запись, F8 ещё раз – распознать и вставить текст туда, где стоит курсор.
# Распознаёт локально: Whisper (faster-whisper) на видеокарте NVIDIA или на процессоре,
# GigaAM-v4 (в config.json: "model": "gigaam") – самая точная для русского, на процессоре,
# либо лёгкая модель TinyASR (в config.json: "model": "tinyasr") на процессоре.

import os, sys, json, time, threading, queue, ctypes, traceback

# pythonw.exe (и ярлык без консоли) не даёт stdout/stderr – они None, а tqdm/huggingface_hub
# при скачивании модели пытаются в них писать. Подставляем «пустоту», чтобы загрузка не падала.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")  # без пугающего «unauthenticated requests»
import warnings; warnings.filterwarnings("ignore")
LOG = os.path.join(BASE, "diktovka.log")
CFG_PATH = os.path.join(BASE, "config.json")

DEFAULT_CFG = {
    "hotkey": "f8",              # клавиша вкл/выкл записи
    "language": "ru",
    "model": "large-v3-turbo",   # Whisper: "large-v3-turbo", на слабом ноутбуке "small"; "gigaam" – GigaAM-v4 (лучшая для русского, CPU); "tinyasr" – лёгкая TinyASR (~30 МБ, CPU)
    "device": "auto",            # auto / cuda / cpu
    "beep": True,                # звук при старте и остановке записи
    "auto_send": False,          # True – после вставки нажать Enter (сразу отправить)
    "live": False,               # True – печатать текст в поле по мере речи, не дожидаясь второй клавиши
    "prompt": "Привет. Это голосовое сообщение на русском языке, с точками и запятыми.",
}


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, encoding="utf-8-sig") as f:
                cfg.update(json.load(f))
        except Exception as e:
            log("config.json не прочитан:", e)
    else:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CFG, f, ensure_ascii=False, indent=2)
    return cfg


def save_cfg(cfg):
    # Пишем через временный файл, чтобы config.json не остался обрезанным при сбое
    tmp = CFG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, CFG_PATH)


def add_cuda_dlls():
    # Библиотеки CUDA ставятся pip-пакетами nvidia-* – подсказываем Windows, где их искать.
    # Смотрим и site-packages, и каталоги из sys.path: лаунчер запускает базовый pythonw.exe
    # с PYTHONPATH=<venv>\Lib\site-packages, тогда как sys.prefix указывает на сам Python.
    try:
        import site
        roots = site.getsitepackages() + [site.getusersitepackages()]
    except Exception:
        roots = []
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    roots += [p for p in sys.path if p]
    seen = set()
    for r in roots:
        r = os.path.normcase(os.path.abspath(r))
        if r in seen:
            continue
        seen.add(r)
        for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            d = os.path.join(r, "nvidia", sub, "bin")
            if os.path.isdir(d):
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass


# ---------- TinyASR: лёгкое офлайн-распознавание на процессоре (github.com/dkaraush/tinyasr) ----------

TINYASR_DIR = os.path.join(BASE, "tinyasr")
TINYASR_DLL = os.path.join(TINYASR_DIR, "tinyasr.dll")
TINYASR_REGISTRY = os.path.join(TINYASR_DIR, "models.json")   # адреса, размеры и SHA-256 моделей
TINYASR_MODELS_DIR = os.path.join(BASE, "models", "tinyasr")
TINYASR_NAMES = {"tinyasr", "tiny-asr", "tiny_asr", "tiny tsr", "tiny-tsr", "tiny_tsr"}
TINYASR_PREFERRED = {"ru": "en-ru-uk", "uk": "en-ru-uk", "en": "en-ru-uk"}


def is_tinyasr(cfg):
    return str(cfg.get("model", "")).strip().lower() in TINYASR_NAMES


def tinyasr_registry():
    with open(TINYASR_REGISTRY, encoding="utf-8") as f:
        return json.load(f)


def tinyasr_pack(lang):
    # В одном файле TinyASR бывает несколько языков: ищем файл, где есть нужный язык из config.json
    lang = (lang or "ru").strip().lower().replace("_", "-")
    base = lang.split("-")[0]
    reg = tinyasr_registry()
    name = TINYASR_PREFERRED.get(base)
    if not name or name not in reg:
        name = next((n for n in reg if n != "silero_vad" and base in n.split("-")), None)
    if not name:
        raise RuntimeError(f"TinyASR: язык «{lang}» не поддерживается")
    return base, name


def tinyasr_fetch(meta, dst):
    # Скачиваем .gz, сверяем размер и SHA-256 и распаковываем (модели ~30 МБ, качаются один раз)
    import gzip, hashlib, shutil, tempfile, urllib.request
    folder = os.path.dirname(dst)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".gz.part")
    os.close(fd)
    part = dst + ".part"
    try:
        sha, total = hashlib.sha256(), 0
        req = urllib.request.Request(meta["url"], headers={"User-Agent": "Diktovka"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                total += len(block)
                if total > meta["size"]:
                    raise OSError("файл больше ожидаемого")
                sha.update(block)
                f.write(block)
        if total != meta["size"] or sha.hexdigest() != meta["sha256"]:
            raise OSError("размер или SHA-256 не совпали")
        with gzip.open(tmp, "rb") as src, open(part, "wb") as f:
            shutil.copyfileobj(src, f)
        os.replace(part, dst)
    finally:
        for p in (tmp, part):
            try:
                os.remove(p)
            except OSError:
                pass


def tinyasr_files(lang, progress=None):
    # Возвращает (код языка для движка, путь к .tzf, путь к silero_vad.onnx), докачивая недостающее
    code, pack = tinyasr_pack(lang)
    reg = tinyasr_registry()
    os.makedirs(TINYASR_MODELS_DIR, exist_ok=True)
    paths = []
    for key, filename in ((pack, pack + ".tzf"), ("silero_vad", "silero_vad.onnx")):
        path = os.path.join(TINYASR_MODELS_DIR, filename)
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            msg = f"Диктовка: скачиваю TinyASR ({key}.gz, {reg[key]['size'] // 1048576} МБ)…"
            log(msg)
            if progress:
                progress(msg)
            tinyasr_fetch(reg[key], path)
        paths.append(path)
    return code, paths[0], paths[1]


def join_words(words):
    # Слова TinyASR уже с пунктуацией; иероглифы и знаки препинания пишем без лишнего пробела
    text = ""
    for w in words:
        if not text:
            text = w
        elif w[0] in ".,!?;:%)]}»…" or (ord(w[0]) >= 0x2E80 and ord(text[-1]) >= 0x2E80):
            text += w
        else:
            text += " " + w
    return text


class TinyAsrModel:
    def __init__(self, cfg, progress=None):
        if not os.path.isfile(TINYASR_DLL):
            raise RuntimeError("не найден tinyasr\\tinyasr.dll – пересобери его скриптом tinyasr\\build.ps1")
        self.lang, asr, vad = tinyasr_files(cfg.get("language") or "ru", progress)
        self.lib = ctypes.CDLL(TINYASR_DLL)
        L = self.lib
        L.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        L.tinyasr_load_file.restype = ctypes.c_void_p
        L.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        L.tinyasr_file_new.restype = ctypes.c_void_p
        L.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.tinyasr_file_push.restype = None
        L.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        L.tinyasr_file_finish.restype = None
        L.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        L.tinyasr_file_next.restype = ctypes.c_char_p
        L.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        L.tinyasr_file_free.restype = None
        err = ctypes.create_string_buffer(1024)
        self.models = L.tinyasr_load_file(os.fsencode(asr), os.fsencode(vad), err, len(err))
        if not self.models:
            raise RuntimeError("TinyASR: " + err.value.decode("utf-8", "replace"))
        threads = int(cfg.get("tinyasr_threads") or min(4, max(1, (os.cpu_count() or 2) - 1)))
        L.tinyasr_set_threads(self.models, max(1, min(64, threads)))

    def _drain(self, f, words):
        while True:
            raw = self.lib.tinyasr_file_next(f)   # JSON [{"text","start","end"}, ...] или NULL
            if not raw:
                return
            for piece in json.loads(raw.decode("utf-8")):
                text = (piece.get("text") or "").strip()
                if text:
                    words.append(text)

    def transcribe(self, audio):
        import numpy as np
        err = ctypes.create_string_buffer(1024)
        f = self.lib.tinyasr_file_new(self.models, self.lang.encode("utf-8"), 4, err, len(err))
        if not f:
            raise RuntimeError("TinyASR: " + err.value.decode("utf-8", "replace"))
        try:
            words = []
            # Отдаём звук кусками по 2 с (16 кГц), затем finish и дочитываем остаток
            for i in range(0, len(audio), 32000):
                chunk = np.ascontiguousarray(audio[i:i + 32000], dtype="float32")
                self.lib.tinyasr_file_push(f, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
                self._drain(f, words)
            self.lib.tinyasr_file_finish(f)
            self._drain(f, words)
            return join_words(words)
        finally:
            self.lib.tinyasr_file_free(f)


# ---------- GigaAM-v4: лучшая открытая модель для русского языка (Sber, MIT) ----------
# onnx-asr крутит ONNX-экспорт istupakov/gigaam-v4-onnx: RNN-T с «e2e»-головой, которая сама
# ставит пунктуацию и заглавные буквы. Идёт на процессоре (int8), модель весит ~250 МБ.

GIGAAM_MODEL = "gigaam-v4-e2e-rnnt"       # id модели в onnx-asr
GIGAAM_REPO = "istupakov/gigaam-v4-onnx"  # репозиторий на Hugging Face (кэш в models\hub)
GIGAAM_ENC_FILE = "v4_rnnt_encoder.int8.onnx"   # по нему видно, что модель уже скачана
GIGAAM_CHUNK = 30 * 16000                 # дальше режем на куски по ~30 с: на длинном аудио модель квадратично медленнее
GIGAAM_NAMES = {"gigaam", "gigaam4", "giga-am", "gigaam-v4", "gigaam-4", "gigaam-rnnt",
                "gigaam-v4-rnnt", "gigaam-v4-e2e", "gigaam-v4-e2e-rnnt"}


def gigaam_model(cfg):
    # "gigaam" и похожие написания – это GigaAM-v4 (RNN-T с пунктуацией);
    # другой id onnx-asr, начинающийся с gigaam- (например gigaam-v4-ctc), берётся как есть
    name = str(cfg.get("model", "")).strip().lower().replace("_", "-").replace(" ", "-")
    if name in GIGAAM_NAMES:
        return GIGAAM_MODEL
    if name.startswith("gigaam-"):
        return name
    return None


def is_gigaam(cfg):
    return gigaam_model(cfg) is not None


def gigaam_cached():
    # Скачана ли модель в models\hub (тогда при загрузке не показываем «скачиваю…»)
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(GIGAAM_REPO, GIGAAM_ENC_FILE)
        return isinstance(path, str) and os.path.isfile(path)
    except Exception:
        return False


def gigaam_cut(audio, start, end):
    # Точка разреза длинной записи: середина самого тихого окна 0,2 с в последние 5 с куска
    import numpy as np
    win, step = int(0.2 * 16000), int(0.05 * 16000)
    left = max(start + 5 * 16000, end - 5 * 16000)
    seg = audio[left:end].astype(np.float64)
    if len(seg) < win + step:
        return end
    sq = np.concatenate(([0.0], np.cumsum(seg * seg)))
    starts = np.arange(0, len(seg) - win, step)
    return left + int(starts[int(np.argmin(sq[starts + win] - sq[starts]))]) + win // 2


class GigaAmModel:
    def __init__(self, cfg, progress=None):
        import numpy as np
        self.id = gigaam_model(cfg)
        lang = str(cfg.get("language") or "ru").strip().lower().replace("_", "-").split("-")[0]
        if self.id == GIGAAM_MODEL and lang not in ("ru", "en"):
            raise RuntimeError(f"GigaAM-v4 понимает русский и английский, а не «{cfg.get('language')}» – "
                               "выбери Whisper или TinyASR")
        try:
            import onnx_asr
        except ImportError:
            raise RuntimeError("для GigaAM не установлен пакет onnx-asr – выполни: uv pip install \"onnx-asr[hub]\"")
        if self.id == GIGAAM_MODEL and not gigaam_cached():
            msg = "Диктовка: скачиваю GigaAM-v4 (~250 МБ)…"
            log(msg)
            if progress:
                progress(msg)
        self.asr = onnx_asr.load_model(self.id, quantization="int8", providers=["CPUExecutionProvider"])
        self._recognize(np.zeros(8000, dtype="float32"))   # прогрев, чтобы первая диктовка не ждала

    def _recognize(self, audio):
        return (self.asr.recognize(audio, sample_rate=16000) or "").strip()

    def transcribe(self, audio):
        import numpy as np
        audio = np.ascontiguousarray(audio, dtype="float32")
        if len(audio) <= GIGAAM_CHUNK:
            return self._recognize(audio)
        # Длинную запись режем на куски по ~30 с в самом тихом месте перед границей:
        # так и быстрее (внимание модели растёт квадратично), и точность та же
        parts, start = [], 0
        while start < len(audio):
            end = min(start + GIGAAM_CHUNK, len(audio))
            if end < len(audio):
                end = gigaam_cut(audio, start, end)
            piece = audio[start:end]
            # куски короче 0,1 с onnx-asr не берёт, а цифровую тишину можно и не отдавать модели
            if len(piece) >= 1600 and float(np.sqrt(np.mean(piece * piece))) >= 1e-5:
                text = self._recognize(piece)
                if text:
                    parts.append(text)
            start = end
        return " ".join(parts)


def load_model(cfg, progress=None):
    if is_gigaam(cfg):
        m = GigaAmModel(cfg, progress)
        return m, ("GigaAM-v4 на процессоре" if m.id == GIGAAM_MODEL else "GigaAM на процессоре")
    if is_tinyasr(cfg):
        return TinyAsrModel(cfg, progress), "TinyASR на процессоре"
    add_cuda_dlls()
    import ctranslate2
    from faster_whisper import WhisperModel
    dev = cfg["device"]
    if dev == "auto":
        try:
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            dev = "cpu"
    if dev == "cuda":
        try:
            m = WhisperModel(cfg["model"], device="cuda", compute_type="float16")
            warm(m, cfg)
            return m, "видеокарта"
        except Exception as e:
            log("CUDA не завелась, перехожу на процессор:", e)
    threads = max(2, (os.cpu_count() or 4) - 1)
    m = WhisperModel(cfg["model"], device="cpu", compute_type="int8", cpu_threads=threads)
    return m, "процессор"


def warm(model, cfg):
    import numpy as np
    list(model.transcribe(np.zeros(16000, dtype="float32"), language=cfg["language"])[0])


def transcribe(model, audio, cfg):
    if isinstance(model, (TinyAsrModel, GigaAmModel)):
        return model.transcribe(audio)
    segs, _ = model.transcribe(
        audio, language=cfg["language"], beam_size=5, vad_filter=True,
        initial_prompt=cfg.get("prompt") or None, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segs).strip()


# ---------- живая печать: текст появляется в поле по мере речи, запись не останавливается ----------

LIVE_TICK = 0.55        # каждые столько секунд новой речи обновляем «черновик» в поле
LIVE_MAX_SEG = 7.0      # сегмент длиннее – закрываем в самом тихом месте (на длинном модель тормозит)
LIVE_PAUSE = 0.45       # столько тишины подряд = пауза, сегмент готов
LIVE_GUARD = 1          # последнее слово сегмента остаётся «черновым», пока не придёт продолжение


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_size_t)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUTUNION)]


def _make_input(vk=0, scan=0, flags=0):
    inp = _INPUT()
    inp.type = 1                       # INPUT_KEYBOARD
    inp.u.ki = _KEYBDINPUT(vk, scan, flags, 0, 0)
    return inp


def _send_inputs(events):
    if not events:
        return True
    u = ctypes.windll.user32
    u.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
    u.SendInput.restype = ctypes.c_uint
    arr = (_INPUT * len(events))(*events)
    return u.SendInput(len(events), arr, ctypes.sizeof(_INPUT)) == len(events)


def type_text(text):
    # Напечатать текст в активное окно «как с клавиатуры» (Unicode-символы, буфер обмена не трогаем)
    events = []
    for ch in text:
        if ch == "\n":
            events += [_make_input(vk=0x0D), _make_input(vk=0x0D, flags=2)]
        elif ch == "\t":
            events += [_make_input(vk=0x09), _make_input(vk=0x09, flags=2)]
        elif ch != "\r":
            data = ch.encode("utf-16-le")
            for i in range(0, len(data), 2):
                code = data[i] | (data[i + 1] << 8)
                events.append(_make_input(scan=code, flags=0x0004))             # KEYEVENTF_UNICODE
                events.append(_make_input(scan=code, flags=0x0004 | 0x0002))    # ... | KEYEVENTF_KEYUP
    return _send_inputs(events)


def press_backspaces(n):
    if n <= 0:
        return True
    events = []
    for _ in range(n):
        events.append(_make_input(vk=0x08))                # VK_BACK
        events.append(_make_input(vk=0x08, flags=2))
    return _send_inputs(events)


class LiveDictation:
    # Речь режется на сегменты по паузам (или по 7 с, если паузы нет). Внутри сегмента раз в ~0,55 с
    # «черновик» в поле обновляется: устойчивые слова закрепляются навсегда, а последние слова
    # могут перепечатываться (Backspace + ввод), пока модель не договорит. По паузе сегмент
    # распознаётся целиком и фиксируется. Запись при этом не останавливается.

    def __init__(self, app):
        self.app = app
        self.model = app.model
        self.cfg = dict(app.cfg)
        self.target = app.target
        self.q = queue.Queue()
        self.ops = []            # очередь правок (сколько Backspace, какой текст) – ждут, пока цель в фокусе
        self.thread = None
        self.started = time.time()
        self.samples = 0
        self.chars = 0
        self.segments = 0
        self.has_text = False

    def feed(self, block):
        self.q.put(block)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _focused(self):
        return ctypes.windll.user32.GetForegroundWindow() == self.target

    def flush(self, force=False):
        # Отправляем накопленные правки в поле; без force – только пока целевое окно в фокусе
        if not self.ops:
            return
        if not force and not self._focused():
            return
        ops, self.ops = self.ops, []
        for back, add in ops:
            if back:
                press_backspaces(back)
                self.chars = max(0, self.chars - back)
            if add:
                type_text(add)
                self.chars += len(add)

    def finish(self):
        # Конец записи: поток дообрабатывает хвост и выходит, затем допечатываем то, что не успели
        if self.thread is not None:
            self.q.put(None)
            self.thread.join()
        if self.ops:
            if self.target and ctypes.windll.user32.GetForegroundWindow() != self.target:
                ctypes.windll.user32.SetForegroundWindow(self.target)
                time.sleep(0.15)
            self.flush(force=True)

    def _run(self):
        import numpy as np, difflib, re
        cfg, model = self.cfg, self.model

        def norm(w):
            return re.sub(r"[^\w]+", "", w.lower().replace("ё", "е"))

        def cover(commit, hyp):
            # (c_end, f_end): сколько слов commit и hyp совпали по порядку (с пропусками из-за правок)
            if not commit or not hyp:
                return 0, 0
            a = [norm(w) for w in commit]
            b = [norm(w) for w in hyp]
            c_end = f_end = 0
            for i, j, size in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
                if size:
                    c_end, f_end = i + size, j + size
            return c_end, f_end

        FRAME = 320                        # 20 мс
        buf = np.zeros(0, dtype=np.float32)
        scan_rem = np.zeros(0, dtype=np.float32)
        peak = 0.0
        silent_run = 0                     # тихих кадров подряд
        speech_frames = 0                  # громких кадров в текущем сегменте
        last_tick = 0
        sep = ""                           # ведущий пробел сегмента, если в поле уже есть текст
        shown = ""                         # текст текущего сегмента, который сейчас в поле
        commit, tail, prev_tail = [], [], []

        def scan(samples):
            nonlocal scan_rem, peak, silent_run, speech_frames
            x = np.concatenate([scan_rem, samples]) if len(scan_rem) else samples
            n = len(x) // FRAME
            if n == 0:
                scan_rem = x.copy()
                return
            fr = x[:n * FRAME].reshape(n, FRAME)
            scan_rem = x[n * FRAME:].copy()
            rms = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1))
            for r in rms.tolist():
                peak = max(r, peak * 0.998)
                if r < max(0.0008, 0.08 * peak):
                    silent_run += 1
                else:
                    silent_run = 0
                    speech_frames += 1

        def render(new_shown):
            nonlocal shown
            if new_shown == shown:
                return
            n = 0
            m = min(len(shown), len(new_shown))
            while n < m and shown[n] == new_shown[n]:
                n += 1
            self.ops.append((len(shown) - n, new_shown[n:]))
            shown = new_shown
            if new_shown.strip():
                self.has_text = True
            self.flush()

        def tick(hyp):
            nonlocal commit, tail, prev_tail
            if not hyp:
                return
            if commit:
                _, p = cover(commit, hyp)
                if p == 0:                 # ни одно закреплённое слово не нашлось – ждём следующую гипотезу
                    return
            else:
                p = 0
            cand = hyp[p:]
            if not cand:
                return
            promote = 0
            if prev_tail:
                a = 0
                for x, y in zip(prev_tail, cand):
                    if norm(x) != norm(y):
                        break
                    a += 1
                promote = max(0, min(a, len(cand) - LIVE_GUARD))
            if promote:
                # закрепляем в формах из свежей гипотезы: справа уже есть контекст,
                # поэтому запятые, точки и регистр у закреплённых слов правильные
                commit = commit + cand[:promote]
            tail = cand[promote:]
            prev_tail = list(tail)
            render(sep + " ".join(commit + tail))

        def finalize(cut, drop_from, why):
            nonlocal buf, last_tick, sep, shown, commit, tail, prev_tail, silent_run, speech_frames, scan_rem
            seg = buf[:cut]
            final = []
            dt = 0.0
            if speech_frames > 0 and len(seg) >= 1600:
                t0 = time.time()
                final = transcribe(model, np.ascontiguousarray(seg, dtype=np.float32), cfg).split()
                dt = time.time() - t0
            c_end, f_end = cover(commit, final)
            remainder = final[f_end:]
            if commit and c_end == 0:
                kept = []                  # финальный текст полностью переписал черновик
            elif drop_from < len(buf):
                kept = commit[:c_end]      # неподтверждённый хвост относился к звуку за точкой разреза
            else:
                kept = list(commit)
            new_commit = kept + remainder
            if new_commit or tail or shown:
                render(sep + " ".join(new_commit))
            if new_commit or tail:
                self.segments += 1
            log(f"живой сегмент ({why}) {len(seg)/16000:.1f} с → {dt:.1f} с: {' '.join(new_commit)}")
            sep = " "
            shown = ""
            commit, tail, prev_tail = [], [], []
            buf = buf[drop_from:].copy() if drop_from < len(buf) else np.zeros(0, dtype=np.float32)
            silent_run = 0
            speech_frames = 0
            scan_rem = np.zeros(0, dtype=np.float32)
            if len(buf):
                scan(buf)                  # хвост после разреза считаем заново
            last_tick = len(buf)

        def quiet_cut(a, min_len, tail_len):
            end = len(a)
            left = max(min_len, end - tail_len)
            win, step = int(0.1 * 16000), int(0.02 * 16000)
            part = a[left:end]
            if len(part) < win + step:
                return end
            sq = np.concatenate(([0.0], np.cumsum(part.astype(np.float64) ** 2)))
            starts = np.arange(0, len(part) - win, step)
            return left + int(starts[int(np.argmin(sq[starts + win] - sq[starts]))]) + win // 2

        pause_s = int(LIVE_PAUSE * 16000)
        max_s = int(LIVE_MAX_SEG * 16000)
        tick_s = int(LIVE_TICK * 16000)
        try:
            while True:
                try:
                    block = self.q.get(timeout=0.05)
                except queue.Empty:
                    self.flush()           # фокус мог вернуться в целевое окно
                    continue
                if block is None:
                    break
                self.samples += len(block)
                buf = np.concatenate([buf, block])
                scan(block)
                if silent_run * FRAME >= pause_s:
                    if speech_frames > 0 or tail or commit:
                        finalize(len(buf) - silent_run * FRAME, len(buf), "пауза")
                    else:                  # тишина до речи – просто выбрасываем
                        buf = np.zeros(0, dtype=np.float32)
                        silent_run = 0
                        scan_rem = np.zeros(0, dtype=np.float32)
                elif speech_frames > 0 and len(buf) >= max_s:
                    cut = quiet_cut(buf, int(3.5 * 16000), int(1.5 * 16000))
                    finalize(cut, cut, "лимит 7 с")
                elif speech_frames > 0 and len(buf) - last_tick >= tick_s and len(buf) >= 3200:
                    last_tick = len(buf)
                    text = transcribe(model, np.ascontiguousarray(buf, dtype=np.float32), cfg).strip()
                    if text:
                        tick(text.split())
                self.flush()
            # запись остановлена: дописываем остаток сегмента
            if speech_frames > 0:
                finalize(max(0, len(buf) - silent_run * FRAME), len(buf), "стоп")
            self.flush()
        except Exception:
            log("живая печать:", traceback.format_exc())


# ---------- окошко-индикатор (не забирает фокус у Kimi) ----------

class Overlay:
    def __init__(self):
        import tkinter as tk
        self.tk = tk
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(bg="#2B292E")
        self.label = tk.Label(self.root, text="", fg="white", bg="#2B292E",
                              font=("Segoe UI", 12, "bold"), padx=18, pady=9)
        self.label.pack()
        self.q = queue.Queue()
        self.hide_at = None
        self.root.update_idletasks()
        self._no_activate()
        self.root.after(50, self._poll)

    def _no_activate(self):
        try:
            u = ctypes.windll.user32
            hwnd = u.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            GWL_EXSTYLE = -20
            style = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
            # NOACTIVATE | TOOLWINDOW | TRANSPARENT (клики насквозь) | TOPMOST
            u.SetWindowLongW(hwnd, GWL_EXSTYLE, style | 0x08000000 | 0x80 | 0x20 | 0x08)
        except Exception as e:
            log("overlay style:", e)

    def show(self, text, color, seconds=None):
        self.q.put((text, color, seconds))

    def hide(self):
        self.q.put(None)

    def do(self, fn):
        # выполнить fn в главном потоке (там, где живёт tkinter)
        self.q.put(fn)

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                if item is None:
                    self.root.attributes("-alpha", 0.0)
                    self.hide_at = None
                    continue
                if callable(item):
                    try:
                        item()
                    except Exception:
                        log(traceback.format_exc())
                    continue
                text, color, seconds = item
                self.label.configure(text=text, bg=color)
                self.root.configure(bg=color)
                self.root.update_idletasks()
                w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
                sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                self.root.geometry(f"+{(sw - w) // 2}+{sh - h - 90}")
                self.root.attributes("-alpha", 0.93)
                self.hide_at = time.time() + seconds if seconds else None
        except queue.Empty:
            pass
        if self.hide_at and time.time() > self.hide_at:
            self.root.attributes("-alpha", 0.0)
            self.hide_at = None
        self.root.after(50, self._poll)


# ---------- основная логика ----------

class App:
    def __init__(self, cfg, overlay):
        self.cfg = cfg
        self.ov = overlay
        self.model = None
        self.recording = False
        self.busy = False
        self.chunks = []
        self.stream = None
        self.target = None
        self.lock = threading.Lock()
        self.load_lock = threading.Lock()
        self.load_gen = 0
        self.loading = False
        self.where = None
        self.hotkeys = None
        self.icon = None
        self.settings = None
        self.live = None
        self.key = cfg["hotkey"].upper()

    def beep(self, f, ms):
        if self.cfg.get("beep"):
            import winsound
            threading.Thread(target=winsound.Beep, args=(f, ms), daemon=True).start()

    def toggle(self):
        with self.lock:
            if self.busy:
                return
            if self.model is None:
                self.ov.show("Модель ещё загружается, секунду…", "#8A6D1F", 2)
                return
            if not self.recording:
                self.start()
            else:
                self.recording = False
                self.busy = True
                threading.Thread(target=self.finish, daemon=True).start()

    def start(self):
        import sounddevice as sd
        self.target = ctypes.windll.user32.GetForegroundWindow()
        if self.settings is not None and self.settings.is_foreground(self.target):
            self.target = None
            self.ov.show("Настройки открыты – закрой их или переключись в нужное окно", "#8A6D1F", 3)
            return
        self.chunks = []
        self.live = LiveDictation(self) if self.cfg.get("live") else None

        def cb(indata, frames, t, status):
            block = indata[:, 0].copy()
            if self.live is not None:
                self.live.feed(block)
            else:
                self.chunks.append(block)

        try:
            self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=cb)
            self.stream.start()
        except Exception as e:
            log("микрофон:", e)
            self.live = None
            self.ov.show("Не вижу микрофон – проверь его в Windows", "#B3261E", 4)
            return
        self.recording = True
        log("запись началась" + (" (живая печать)" if self.live is not None else ""))
        self.beep(880, 90)
        if self.live is not None:
            self.live.start()
            self.ov.show(f"●  Говорите…  текст печатается сам   {self.key} – стоп", "#C62828")
        else:
            self.ov.show(f"●  Говорите…   {self.key} – готово", "#C62828")

    def finish(self):
        import numpy as np
        live = self.live
        try:
            self.stream.stop(); self.stream.close()
            self.beep(660, 90)
            if live is not None:
                # живая печать: поток сам дописывает остаток речи в поле
                live.finish()
                self.live = None
                log(f"живая печать: {live.samples/16000:.1f} с речи, сегментов {live.segments}, "
                    f"напечатано {live.chars} зн., {time.time()-live.started:.1f} с от старта до конца печати")
                if live.has_text and self.cfg.get("auto_send"):
                    if self.target and ctypes.windll.user32.GetForegroundWindow() != self.target:
                        ctypes.windll.user32.SetForegroundWindow(self.target)
                        time.sleep(0.2)
                    time.sleep(0.15)
                    press([0x0D])            # Enter
                if live.has_text:
                    self.ov.hide()
                else:
                    self.ov.show("Не расслышал, попробуй ещё раз", "#555555", 2)
                return
            audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype="float32")
            log(f"запись остановлена, {len(audio)/16000:.1f} с")
            if len(audio) < 16000 * 0.3:
                self.ov.show("Пусто – ничего не записалось", "#555555", 2)
                return
            self.ov.show("Распознаю…", "#567FE8")
            t0 = time.time()
            text = transcribe(self.model, audio, self.cfg)
            log(f"{len(audio)/16000:.1f} с речи → {time.time()-t0:.1f} с: {text}")
            if not text:
                self.ov.show("Не расслышал, попробуй ещё раз", "#555555", 2)
                return
            self.paste(text)
            self.ov.hide()
        except Exception:
            log(traceback.format_exc())
            self.ov.show("Ошибка – подробности в diktovka.log", "#B3261E", 4)
        finally:
            self.busy = False

    def paste(self, text):
        import pyperclip
        u = ctypes.windll.user32
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
        pyperclip.copy(text)
        if self.target and u.GetForegroundWindow() != self.target:
            u.SetForegroundWindow(self.target)
            time.sleep(0.15)
        time.sleep(0.05)
        press([0x11, 0x56])          # Ctrl+V
        if self.cfg.get("auto_send"):
            time.sleep(0.15)
            press([0x0D])            # Enter
        time.sleep(0.4)
        if old is not None:
            try:
                pyperclip.copy(old)
            except Exception:
                pass

    def load(self):
        # первая загрузка модели при старте (уже в фоновом потоке)
        with self.load_lock:
            self.load_gen += 1
            gen = self.load_gen
            self.loading = True
        self._load_worker(self.cfg, gen)

    def reload_model(self, cfg):
        # загрузка новой модели из настроек: старая работает, пока новая не готова
        with self.load_lock:
            self.load_gen += 1
            gen = self.load_gen
            self.loading = True
        threading.Thread(target=self._load_worker, args=(cfg, gen), daemon=True).start()

    def _load_worker(self, cfg, gen):
        try:
            self.ov.show("Диктовка: загружаю модель…", "#555555")
            t0 = time.time()
            model, where = load_model(cfg, progress=lambda msg: self.ov.show(msg, "#555555"))
            with self.load_lock:
                if gen != self.load_gen:     # пока грузились, в настройках выбрали другую модель
                    return
                self.model, self.where, self.loading = model, where, False
            log(f"модель {cfg['model']} загружена ({where}) за {time.time()-t0:.1f} с")
            if self.hotkeys is not None and not self.hotkeys.registered:
                self.ov.show(f"Диктовка готова ({where}), но {self.key} занята – выбери клавишу в настройках", "#B3261E", 8)
            else:
                self.ov.show(f"Диктовка готова – жми {self.key}  ({where})", "#2E7D32", 4)
        except Exception:
            log(traceback.format_exc())
            with self.load_lock:
                if gen != self.load_gen:
                    return
                self.loading = False
                had_model = self.model is not None
            if had_model:
                self.ov.show("Новая модель не загрузилась – осталась прежняя, подробности в diktovka.log", "#B3261E", 6)
            else:
                self.ov.show("Модель не загрузилась – смотри diktovka.log", "#B3261E", 8)


def press(vks):
    # нажать и отпустить сочетание клавиш (виртуальные коды Windows)
    kb = ctypes.windll.user32.keybd_event
    for vk in vks:
        kb(vk, 0, 0, 0)
    for vk in reversed(vks):
        kb(vk, 0, 2, 0)  # KEYEVENTF_KEYUP


MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
NAMED = {"space": 0x20, "pause": 0x13, "insert": 0x2D, "home": 0x24, "end": 0x23,
         "pageup": 0x21, "pagedown": 0x22, "scrolllock": 0x91, "capslock": 0x14,
         "`": 0xC0, "tab": 0x09, "enter": 0x0D}


def parse_hotkey(s):
    mods, vk = 0, None
    for part in s.lower().replace(" ", "").split("+"):
        if part in MODS:
            mods |= MODS[part]
        elif part in NAMED:
            vk = NAMED[part]
        elif len(part) >= 2 and part[0] == "f" and part[1:].isdigit():
            vk = 0x6F + int(part[1:])          # F1 = 0x70
        elif len(part) == 1 and part.isalnum():
            vk = ord(part.upper())
    if vk is None:
        raise ValueError(f"Не понял клавишу «{s}» – подойдёт f8, ctrl+alt+space, ctrl+shift+d и т. п.")
    return mods, vk


WM_HOTKEY = 0x0312
WM_HOTKEY_RELOAD = 0x8000 + 1     # WM_APP + 1: переназначить клавишу


class Hotkeys:
    # Системная горячая клавиша Windows: в отличие от перехвата клавиатуры,
    # не отключается после сна, блокировки экрана или подвисания.
    # Умеет переназначаться на лету: set_hotkey() можно звать из любого потока.
    def __init__(self, app):
        self.app = app
        self.registered = False
        self.current = None
        self.tid = None
        self.ready = threading.Event()       # поток стартовал, tid известен
        self.init_done = threading.Event()   # первая регистрация (или попытка) сделана
        self.req_lock = threading.Lock()
        self.req_done = threading.Event()
        self.req_hotkey = None
        self.req_result = (False, None)
        threading.Thread(target=self._run, daemon=True).start()

    def _register(self, hotkey):
        # Ставим новую клавишу; если не вышло – возвращаем прежнюю и отдаём (False, причину)
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        u.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        if self.registered:
            u.UnregisterHotKey(None, 1)
            self.registered = False
        try:
            mods, vk = parse_hotkey(hotkey)
        except Exception as e:
            err = str(e)
        else:
            if u.RegisterHotKey(None, 1, mods | 0x4000, vk):   # 0x4000 – без автоповтора
                self.registered = True
                self.current = hotkey
                self.app.key = hotkey.upper()
                return True, None
            err = f"клавиша {hotkey.upper()} занята другой программой"
        if self.current:
            try:
                mods, vk = parse_hotkey(self.current)
                if u.RegisterHotKey(None, 1, mods | 0x4000, vk):
                    self.registered = True
            except Exception:
                pass
        return False, err

    def _run(self):
        from ctypes import wintypes
        u = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThreadId.restype = ctypes.c_uint32
        self.tid = k32.GetCurrentThreadId()
        msg = wintypes.MSG()
        u.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)   # создаём очередь сообщений потока
        self.ready.set()
        ok, err = self._register(self.app.cfg["hotkey"])
        if not ok:
            log("горячая клавиша не назначена:", err)
        self.init_done.set()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == WM_HOTKEY:
                self.app.toggle()
            elif msg.message == WM_HOTKEY_RELOAD:
                with self.req_lock:
                    hotkey = self.req_hotkey
                result = self._register(hotkey)
                with self.req_lock:
                    self.req_result = result
                self.req_done.set()

    def _post(self, message):
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        return bool(u.PostThreadMessageW(self.tid, message, 0, 0))

    def set_hotkey(self, hotkey):
        # Из окна настроек: назначает клавишу и ждёт итог -> (True, None) или (False, причина)
        if not self.init_done.wait(3):
            return False, "поток горячей клавиши не запустился"
        with self.req_lock:
            self.req_hotkey = hotkey
            self.req_done.clear()
        if not self._post(WM_HOTKEY_RELOAD):
            return False, "не удалось передать запрос"
        if not self.req_done.wait(3):
            return False, "поток горячей клавиши не ответил"
        with self.req_lock:
            return self.req_result


def refresh_tray(app):
    # Обновить всплывающую подсказку и меню трея (там показывается горячая клавиша)
    icon = app.icon
    if not icon:
        return
    try:
        icon.title = f"Диктовка ({app.key})"
        icon.update_menu()
    except Exception as e:
        log("трей:", e)


def open_settings(app):
    # Выполняется в главном потоке tkinter (через ov.do)
    if app.settings is None:
        app.settings = SettingsWindow(app)
    app.settings.open()


# ---------- окно настроек ----------

MODEL_CHOICES = [
    ("large-v3-turbo", "Whisper large-v3-turbo (по умолчанию)"),
    ("large-v3", "Whisper large-v3"),
    ("medium", "Whisper medium"),
    ("small", "Whisper small (для слабого ПК)"),
    ("gigaam", "GigaAM-v4 — лучшая для русского (CPU)"),
    ("tinyasr", "TinyASR — лёгкая, ~30 МБ (CPU)"),
]
MODEL_HINTS = {
    "whisper": "Whisper (faster-whisper): видеокарта NVIDIA, если есть, иначе процессор. Понимает много языков; "
               "«Язык», «Устройство» и «Подсказка» работают.",
    "gigaam": "GigaAM-v4 от Sber: самая точная для русского и английского, сама ставит знаки препинания и заглавные "
              "буквы. Считает на процессоре — видеокарта, «Устройство» и «Подсказка» не нужны.",
    "gigaam-other": "Другой вариант GigaAM из onnx-asr; обычно достаточно «GigaAM-v4». Считает на процессоре.",
    "tinyasr": "TinyASR от Telegram: лёгкая (~30 МБ), быстро считает на процессоре. Языки: русский, английский, "
               "украинский; «Устройство» и «Подсказка» не нужны.",
}
LANG_CHOICES = [("ru", "ru — русский"), ("en", "en — английский"), ("uk", "uk — украинский"),
                ("de", "de — немецкий"), ("fr", "fr — французский"), ("es", "es — испанский"),
                ("it", "it — итальянский"), ("pt", "pt — португальский"), ("pl", "pl — польский"),
                ("tr", "tr — турецкий"), ("kk", "kk — казахский"), ("zh", "zh — китайский"),
                ("ja", "ja — японский"), ("ko", "ko — корейский"), ("ar", "ar — арабский")]
DEVICE_CHOICES = [("auto", "auto — сама (видеокарта, если есть)"),
                  ("cuda", "cuda — видеокарта NVIDIA"),
                  ("cpu", "cpu — процессор")]


def need_reload(old, new):
    # Нужно ли перезагружать модель после смены настроек
    if is_gigaam(old) or is_gigaam(new):
        return gigaam_model(old) != gigaam_model(new)
    if is_tinyasr(old) or is_tinyasr(new):
        return is_tinyasr(old) != is_tinyasr(new) or str(old.get("language")) != str(new.get("language"))
    return (str(old.get("model")) != str(new.get("model"))
            or str(old.get("device", "auto")) != str(new.get("device", "auto")))


class SettingsWindow:
    def __init__(self, app):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.app = app
        self._model_map = {}
        self._lang_map = {}
        self._device_map = {}
        self.win = tk.Toplevel(app.ov.root)
        self.win.withdraw()
        self.win.title("Диктовка — настройки")
        self.win.resizable(False, False)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.bind("<Escape>", lambda e: self.close())
        self.win.bind("<Return>", lambda e: self.save())

        f = ttk.Frame(self.win, padding=(18, 14, 18, 12))
        f.grid(row=0, column=0, sticky="nsew")
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Настройки «Диктовки»", font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        def label(text, row, pady=(0, 2)):
            ttk.Label(f, text=text).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=pady)

        def hint(text, row):
            lab = ttk.Label(f, text=text, foreground="#666666", wraplength=430, justify="left")
            lab.grid(row=row, column=1, sticky="w", pady=(0, 9))
            return lab

        label("Горячая клавиша", 1)
        self.v_hotkey = tk.StringVar()
        self.hotkey_e = ttk.Entry(f, textvariable=self.v_hotkey, width=34)
        self.hotkey_e.grid(row=1, column=1, sticky="w", pady=(0, 2))
        self.hotkey_hint = hint("например: f8, ctrl+alt+space, ctrl+shift+d", 2)

        label("Модель", 3)
        self.v_model = tk.StringVar()
        self.model_cb = ttk.Combobox(f, textvariable=self.v_model, state="readonly", width=44)
        self.model_cb.grid(row=3, column=1, sticky="w", pady=(0, 2))
        self.model_cb.bind("<<ComboboxSelected>>", lambda e: self._model_changed())
        self.model_hint = hint("", 4)

        label("Язык", 5, pady=(0, 6))
        self.v_lang = tk.StringVar()
        self.lang_cb = ttk.Combobox(f, textvariable=self.v_lang, state="readonly", width=28)
        self.lang_cb.grid(row=5, column=1, sticky="w", pady=(0, 6))

        label("Устройство", 6)
        self.v_device = tk.StringVar()
        self.device_cb = ttk.Combobox(f, textvariable=self.v_device, state="readonly", width=36)
        self.device_cb.grid(row=6, column=1, sticky="w", pady=(0, 2))
        self.device_hint = hint("только для Whisper: auto — видеокарта, если она есть", 7)

        self.v_beep = tk.BooleanVar()
        ttk.Checkbutton(f, text="Звуковые сигналы при старте и остановке записи", variable=self.v_beep).grid(
            row=8, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.v_send = tk.BooleanVar()
        ttk.Checkbutton(f, text="Автоотправка: нажимать Enter после вставки текста", variable=self.v_send).grid(
            row=9, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.v_live = tk.BooleanVar()
        ttk.Checkbutton(f, text="Печатать текст по мере речи, не дожидаясь второй клавиши",
                        variable=self.v_live).grid(row=10, column=0, columnspan=2, sticky="w", pady=(0, 2))
        self.live_hint = ttk.Label(f, foreground="#666666", wraplength=430, justify="left",
                                   text="живая печать: текст появляется в поле во время речи (по паузам и каждые ~0,5 с), "
                                        "запись останавливается той же клавишей")
        self.live_hint.grid(row=11, column=1, sticky="w", pady=(0, 8))

        label("Подсказка", 12)
        self.v_prompt = tk.StringVar()
        self.prompt_e = ttk.Entry(f, textvariable=self.v_prompt, width=48)
        self.prompt_e.grid(row=12, column=1, sticky="ew", pady=(0, 2))
        self.prompt_hint = hint("для Whisper: имена, термины, стиль текста — модель будет их учитывать", 13)

        ttk.Separator(f, orient="horizontal").grid(row=14, column=0, columnspan=2, sticky="ew", pady=(2, 8))

        self.v_status = tk.StringVar()
        ttk.Label(f, textvariable=self.v_status, foreground="#555555").grid(
            row=15, column=0, columnspan=2, sticky="w")
        self.v_error = tk.StringVar()
        ttk.Label(f, textvariable=self.v_error, foreground="#B3261E", wraplength=440, justify="left").grid(
            row=16, column=0, columnspan=2, sticky="w", pady=(4, 0))

        btns = ttk.Frame(f)
        btns.grid(row=17, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(btns, text="Отмена", command=self.close).pack(side="right")
        ttk.Button(btns, text="Сохранить", command=self.save).pack(side="right", padx=(0, 8))

        self.win.after(500, self._tick)

    def open(self):
        cfg = self.app.cfg
        # --- модель: "gigaam"/"tinyasr" или имя Whisper; незнакомое значение из config.json показываем как есть
        if is_gigaam(cfg):
            key = "gigaam" if gigaam_model(cfg) == GIGAAM_MODEL else gigaam_model(cfg)
        elif is_tinyasr(cfg):
            key = "tinyasr"
        else:
            key = str(cfg.get("model", "large-v3-turbo"))
        self._model_map = self._fill(self.model_cb, self.v_model, MODEL_CHOICES, key)
        # --- язык
        lang = str(cfg.get("language", "ru")).strip().lower()
        self._lang_map = self._fill(self.lang_cb, self.v_lang, LANG_CHOICES, lang)
        # --- устройство
        dev = str(cfg.get("device", "auto")).strip().lower()
        self._device_map = self._fill(self.device_cb, self.v_device, DEVICE_CHOICES, dev)
        # --- остальное
        self.v_hotkey.set(cfg.get("hotkey", "f8"))
        self.v_beep.set(bool(cfg.get("beep")))
        self.v_send.set(bool(cfg.get("auto_send")))
        self.v_live.set(bool(cfg.get("live")))
        self.v_prompt.set(cfg.get("prompt") or "")
        self.v_error.set("")
        self._model_changed()
        self._update_status()
        hk = self.app.hotkeys
        if hk is not None and not hk.registered:
            self.hotkey_hint.configure(text=f"Сейчас {self.app.key} не работает – клавиша занята другой программой. "
                                            "Выбери другую и сохрани.", foreground="#B3261E")
        else:
            self.hotkey_hint.configure(text="например: f8, ctrl+alt+space, ctrl+shift+d", foreground="#666666")
        self.win.update_idletasks()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.win.geometry(f"+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 60)}")
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()
        self.hotkey_e.focus_set()

    @staticmethod
    def _fill(combo, var, choices, current):
        # Ставим в выпадающий список choices; если текущего значения там нет – добавляем его сверху
        items = list(choices)
        if current not in [k for k, _ in items]:
            items.insert(0, (current, f"{current} (из config.json)"))
        combo.configure(values=[lab for _, lab in items])
        var.set(next(lab for k, lab in items if k == current))
        return {lab: k for k, lab in items}

    def _model_kind(self):
        key = self._model_map.get(self.v_model.get(), "")
        cfg = {"model": key}
        if is_gigaam(cfg):
            return "gigaam" if gigaam_model(cfg) == GIGAAM_MODEL else "gigaam-other"
        if is_tinyasr(cfg):
            return "tinyasr"
        return "whisper"

    def _model_changed(self):
        kind = self._model_kind()
        self.model_hint.configure(text=MODEL_HINTS[kind])
        whisper = kind == "whisper"
        self.device_cb.configure(state="readonly" if whisper else "disabled")
        self.prompt_e.configure(state="normal" if whisper else "disabled")

    def _update_status(self):
        app = self.app
        if app.model is None:
            text = "Сейчас: модель загружается…"
        elif app.loading:
            text = f"Сейчас: {app.where}, загружается новая модель…"
        else:
            text = f"Сейчас: {app.where}"
        self.v_status.set(text)

    def _tick(self):
        try:
            if self.win.winfo_viewable():
                self._update_status()
        except Exception:
            return
        self.win.after(500, self._tick)

    def is_foreground(self, hwnd):
        # Фокус сейчас в окне настроек? (тогда диктовать туда нельзя – текст попал бы в поля)
        try:
            if not self.win.winfo_viewable():
                return False
            root = ctypes.windll.user32.GetAncestor(self.win.winfo_id(), 2)   # GA_ROOT
            return int(hwnd or 0) in (int(root or 0), int(self.win.winfo_id()))
        except Exception:
            return False

    def _error(self, text):
        self.v_error.set(text)

    def close(self):
        self.v_error.set("")
        self.win.withdraw()

    def save(self):
        self.v_error.set("")
        app = self.app
        old = app.cfg
        # собираем новый конфиг из полей, остальные ключи (tinyasr_threads и т. п.) сохраняем как были
        new = dict(old)
        new["hotkey"] = self.v_hotkey.get().strip().lower()
        new["model"] = self._model_map.get(self.v_model.get(), old.get("model"))
        new["language"] = self._lang_map.get(self.v_lang.get(), old.get("language", "ru"))
        new["device"] = self._device_map.get(self.v_device.get(), old.get("device", "auto"))
        new["beep"] = bool(self.v_beep.get())
        new["auto_send"] = bool(self.v_send.get())
        new["live"] = bool(self.v_live.get())
        new["prompt"] = self.v_prompt.get().strip()

        hotkey = new["hotkey"]
        if not hotkey:
            return self._error("Укажи горячую клавишу, например f8")
        try:
            parse_hotkey(hotkey)
        except Exception as e:
            return self._error(str(e))
        lang = str(new["language"]).strip().lower().replace("_", "-")
        lang = lang.split("-")[0]
        new["language"] = lang
        if gigaam_model(new) == GIGAAM_MODEL and lang not in ("ru", "en"):
            return self._error("GigaAM-v4 понимает только русский и английский: выбери язык ru или en "
                               "(или другую модель).")
        if is_tinyasr(new):
            try:
                tinyasr_pack(lang)
            except Exception as e:
                return self._error(str(e))
        # горячая клавиша: если поменялась (или сейчас не назначена) – сразу переназначаем
        old_hotkey = str(old.get("hotkey", "")).strip().lower()
        hk = app.hotkeys
        if hotkey != old_hotkey or (hk is not None and not hk.registered):
            if hk is None:
                return self._error("Горячая клавиша сейчас недоступна – перезапусти «Диктовку».")
            ok, err = hk.set_hotkey(hotkey)
            if not ok:
                return self._error(f"Не получилось назначить клавишу: {err}. Выбери другую.")
        try:
            save_cfg(new)
        except Exception as e:
            log("config.json не записан:", e)
            return self._error(f"Не удалось записать config.json: {e}")
        app.cfg = new
        refresh_tray(app)
        self.close()
        if need_reload(old, new):
            app.reload_model(new)
        else:
            app.ov.show("Настройки сохранены", "#2E7D32", 2)


def tray(app):
    try:
        import pystray
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((2, 2, 62, 62), fill="#567FE8")
        d.rounded_rectangle((24, 12, 40, 40), 8, fill="white")
        d.arc((16, 22, 48, 48), 0, 180, fill="white", width=4)
        d.line((32, 48, 32, 54), fill="white", width=4)

        def open_cfg(icon, item):
            os.startfile(CFG_PATH)

        def toggle_live(icon, item):
            app.cfg["live"] = not bool(app.cfg.get("live"))
            try:
                save_cfg(dict(app.cfg))
            except Exception as e:
                log("config.json не записан:", e)
            app.ov.show("Печать по мере речи: " + ("включена" if app.cfg["live"] else "выключена"), "#555555", 2)
            refresh_tray(app)

        def quit_(icon, item):
            icon.stop()
            os._exit(0)

        icon = pystray.Icon("diktovka", img, f"Диктовка ({app.key})", menu=pystray.Menu(
            pystray.MenuItem(lambda item: f"Запись: {app.key}", lambda i, it: app.toggle()),
            pystray.MenuItem("Настройки…", lambda i, it: app.ov.do(lambda: open_settings(app)), default=True),
            pystray.MenuItem("Печатать по мере речи", toggle_live, checked=lambda item: bool(app.cfg.get("live"))),
            pystray.MenuItem("Открыть config.json", open_cfg),
            pystray.MenuItem("Выход", quit_),
        ))
        app.icon = icon
        icon.run_detached()
    except Exception as e:
        log("трей:", e)


def single_instance():
    ctypes.windll.kernel32.CreateMutexW(None, False, "Global\\Diktovka_AIM")
    return ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS


def main():
    cfg = load_cfg()

    if "--download" in sys.argv:          # вызывается установщиком: скачать модель и проверить
        m, where = load_model(cfg)
        print(f"OK: модель {cfg['model']} работает, считает {where}")
        return
    if "--test" in sys.argv:              # проверка на файле: --test file.wav
        import numpy as np, subprocess
        wav = sys.argv[sys.argv.index("--test") + 1]
        raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", wav, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                             capture_output=True).stdout
        audio = np.frombuffer(raw, dtype="float32")
        m, where = load_model(cfg)
        t0 = time.time()
        text = transcribe(m, audio, cfg)
        print(f"{where}, {len(audio)/16000:.1f} с речи распознано за {time.time()-t0:.1f} с: {text}")
        return

    if not single_instance():
        ctypes.windll.user32.MessageBoxW(None, "Диктовка уже запущена – значок микрофона возле часов.", "Диктовка", 0x40)
        return

    ov = Overlay()
    app = App(cfg, ov)
    app.hotkeys = Hotkeys(app)
    app.hotkeys.init_done.wait(3)        # ждём первую регистрацию, чтобы подсказка была правдивой
    threading.Thread(target=app.load, daemon=True).start()
    tray(app)
    log("запущена, клавиша", cfg["hotkey"])
    ov.root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
