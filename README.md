# Ses Kayıtlarından Makine Öğrenmesi Tabanlı Makam Sınıflandırma

YTÜ Bilgisayar Mühendisliği BLM9000 Bitirme Projesi.
Muhammed Denli, Ahmet Furkan Çınarka. Danışman: Dr. Ahmet Elbir.

Türk makam müziği kayıtlarını 20 makama sınıflandırıyoruz. Üç temsil karşılaştırılıyor: mel spektrogram, lineer spektrogram ve perde histogramı (PCD/PD).

## Klasör yapısı

```
kod/makam_veri.py   ön işleme, segmentasyon, spektrogram, perde (CREPE) ve analiz aşamaları
sekiller/           betiklerin ürettiği şekiller
requirements.txt
Veri Seti/          (repoda yok) ham mp3'ler: Veri Seti/Makamlar/<makam>/*.mp3
```

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
# torch'u CUDA sürümünüze göre kurun (komut: https://pytorch.org/get-started/locally/), örn.:
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Test edilen ortam: Python 3.11, torch 2.14 (CUDA 13), librosa 0.11, pandas 3.1, scikit-learn 1.9.

## Veri seti

Ses dosyaları telif nedeniyle repoda yok. Betik, kayıtları `Veri Seti/Makamlar/<makam>/` altında bekler. Her dosya adı YouTube video kimliğini köşeli parantez içinde taşımalıdır, örn. `Sanatçı - Eser [0QdBYKl7y-8].mp3`. yt-dlp'nin varsayılan adlandırması bu biçimdedir. Video kimliği, aynı kaydın segmentlerini aynı fold'da tutmak için grup anahtarı olarak kullanılır.

Türetilen veri (16 kHz FLAC, segment listesi, f0 eğrileri, histogramlar) varsayılan olarak `~/makam_veri` altına yazılır. Bu konum `MAKAM_VERI` ortam değişkeniyle değiştirilebilir.

## Çalıştırma

Aşamalar sırayla çalışır ve her biri bir öncekinin çıktısını kullanır. Yarıda kalan bir aşama yeniden çalıştırıldığında kaldığı yerden devam eder.

```bash
cd kod
python makam_veri.py on-isleme     # mp3 -> 16 kHz mono FLAC, kayitlar.csv
python makam_veri.py segment       # 30 sn segmentler + 5 katlı fold'lar, segmentler.csv
python makam_veri.py spektrogram   # mel/lineer özet ve şekiller
python makam_veri.py perde         # CREPE ile f0 (GPU), tonik, PCD/PD histogramları
python makam_veri.py analiz        # makam şablonları ve üç temsilin basit sınıflandırıcıyla kıyası
python makam_veri.py hepsi         # tümü sırayla
```

`perde` aşaması GPU ister: RTX 4050'de yaklaşık 2,5 saat sürer, CPU'da pratik değildir.
