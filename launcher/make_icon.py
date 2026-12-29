# Рисует launcher\icon.ico — тот же синий значок с микрофоном, что и в трее «Диктовки».
# Запуск: .\venv\Scripts\python.exe launcher\make_icon.py
import os
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
k = S / 64.0  # рисуем в координатах 64x64, как в tray() в diktovka.py


def sc(box):
    return tuple(int(round(v * k)) for v in box)


d.ellipse(sc((2, 2, 62, 62)), fill="#567FE8")
d.rounded_rectangle(sc((24, 12, 40, 40)), int(8 * k), fill="white")
d.arc(sc((16, 22, 48, 48)), 0, 180, fill="white", width=int(4 * k))
d.line(sc((32, 48, 32, 54)), fill="white", width=int(4 * k))

out = os.path.join(HERE, "icon.ico")
img.save(out, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)])
print("saved", out, os.path.getsize(out), "bytes")
