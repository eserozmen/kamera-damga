# Kamera Damga

Kamera kayıtlarındaki gömülü tarih/saat damgasını silip yerine yeni bir zaman
damgası yazan arayüzlü masaüstü aracıdır. Damga alanı fareyle işaretlenir,
ayarlar kamera profili olarak saklanır ve videolar toplu halde işlenir.

## Kurulum

### Gereksinimler

| Yazılım | Zorunlu mu? | İndirme / kurulum |
| --- | --- | --- |
| **Python 3.10+** | Evet | https://www.python.org/downloads/ — kurulumda **"Add python.exe to PATH"** kutusunu işaretleyin |
| **FFmpeg** | Önerilir (ses + kaliteli çıktı) | Windows: https://www.gyan.dev/ffmpeg/builds/ — `ffmpeg-release-essentials.zip` indirip içindeki `bin` klasörünü PATH'e ekleyin. Alternatif: `winget install Gyan.FFmpeg` |
| PySide6, OpenCV, Pillow, NumPy | Evet | `run.bat` ilk açılışta otomatik kurar |

FFmpeg yoksa uygulama yine açılır; çıktı sessiz olabilir ve kodlama kalitesi düşük kalabilir.

### GitHub'dan kurulum

```bash
git clone https://github.com/<KULLANICI>/kamera-damga.git
cd kamera-damga
```

Windows'ta `run.bat` dosyasına çift tıklayın. Eksik paketler otomatik kurulur.

Elle:

```bash
pip install -r requirements.txt
python -m kamera_damga.app
```

### Klasör kopyalayarak

`kamera-damga` klasörünü (`profiles` dahil) kopyalayın. Hedef PC'de Python
(+ mümkünse FFmpeg) kurulu olsun; ardından `run.bat` yeterli. Kaynak videoları
ayrı kopyalamanız gerekir.

## Kullanım

1. Videoları pencereye **sürükleyip bırakın** veya **Video ekle** / `Ctrl+O`
   ile seçin. Dosya adında tarih varsa başlangıç zamanı otomatik doldurulur.
2. Sağ panelde **gösterilecek tarih/saati** kontrol edin.
3. İsterseniz bir **kamera profili** seçin veya ayarladıktan sonra kaydedin.
4. Önizlemede eski damganın üzerine **fareyle dikdörtgen çizin**.
   **Alana zoom** (`Ctrl+1`), **Orijinal** / `Space` ile karşılaştırma.
5. **Kuyruğu işle** ile render başlar. Bitince çıktıyı açabilirsiniz.

Çıktı varsayılan olarak kaynak videonun yanına `<ad>_damgali.mp4` yazılır.

## Klasör yapısı

```
kamera-damga/
├── run.bat
├── requirements.txt
├── profiles/              # kaydedilen kamera profilleri (JSON)
└── kamera_damga/
    ├── app.py
    ├── core/
    └── ui/
```

## Lisans

Bu proje kişisel / dahili kullanım için paylaşılabilir.
