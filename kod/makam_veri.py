"""Makam sınıflandırma projesi: ön işleme, segmentasyon ve spektrogram temsilleri.

Aşamalar sırayla çalıştırılır; her biri bir öncekinin çıktısını kullanır ve yeniden çalıştırılabilir:
    python makam_veri.py on-isleme      mp3 -> 16 kHz mono FLAC, kayitlar.csv
    python makam_veri.py segment        30 sn segmentler + 5 katlı fold'lar, segmentler.csv
    python makam_veri.py spektrogram    tüm segmentler için mel/lineer kontrol + özet + şekiller
    python makam_veri.py perde          CREPE ile f0 (GPU) + tonik + perde histogramları (PCD, PD)
    python makam_veri.py analiz         makam şablonları, benzerlik, üç temsilin basit sınıflandırıcıyla kıyası
    python makam_veri.py hepsi          hepsi sırayla

Tam çözünürlüklü spektrogramlar diske yazılmaz (lineer ~60 GB tutardı); eğitimde FLAC'tan anlık hesaplanır.
Eğitim kodu bu dosyadan segment_yukle, mel_spektrogram, lineer_spektrogram, perde_histogramlari ve
perde_zaman fonksiyonlarını import eder; f0 eğrileri f0/ altında, histogramlar perde_ozet.npz'de hazırdır.
Türetilen veri varsayılan olarak ~/makam_veri altına yazılır (OneDrive dışı); MAKAM_VERI ortam değişkeniyle değişir.
"""
import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

PROJE = Path(__file__).resolve().parents[1]
KAYNAK = PROJE / "Veri Seti" / "Makamlar"
VERI = Path(os.environ.get("MAKAM_VERI", Path.home() / "makam_veri"))
SEKILLER = PROJE / "sekiller"

SR = 16000
SEGMENT_SN = 30.0
MAKS_SEGMENT = 10  # kayıt başına; uzun derlemelerin sınıfını domine etmesini önler
FOLD_SAYISI = 5
TOHUM = 42
# Mel: 128 ms pencere, 20 ms adım. Lineer: 256 ms pencere (~3,9 Hz/bin, 300 Hz'de 1 koma ≈ 4 Hz), 0-4 kHz.
MEL = dict(n_fft=2048, hop_length=320, n_mels=128, fmin=20.0, fmax=8000.0)
LINEER = dict(n_fft=4096, hop_length=320, fmax=4000.0)
# Perde: CREPE "full", 20 ms adım; güven (periodicity) eşiği altındaki kareler sessiz/perdesiz sayılır.
CREPE = dict(model="full", hop=320, fmin=50.0, fmax=1000.0)
GUVEN = 0.5
BIN_CENT = 7.5  # 1/3 Holdrian koması (Gedik & Bozkurt, MORTY)
PD_ARALIK = (-1200.0, 2400.0)  # toniğe göre 3 oktav (katlanmamış perde dağılımı)
ISCI = max(1, min(12, (os.cpu_count() or 4) - 2))

sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- 1. ön işleme
def _donustur(mp3):
    """mp3 -> 16 kHz mono, sessizliği kırpılmış, tepe normalize FLAC. Varsa yeniden üretmez."""
    try:
        makam = mp3.parent.name
        vid = re.search(r"\[([A-Za-z0-9_-]{11})\]\.mp3$", mp3.name).group(1)
        hedef = VERI / "ses16k" / makam / f"{vid}.flac"
        if not hedef.exists():
            y, _ = librosa.load(mp3, sr=SR, mono=True, res_type="soxr_hq")
            y, _ = librosa.effects.trim(y, top_db=60)
            if len(y) < SR:
                return None, f"{mp3.name}: 1 sn'den kısa ses"
            y = 0.95 * y / np.abs(y).max()
            hedef.parent.mkdir(parents=True, exist_ok=True)
            gecici = hedef.with_suffix(".tmp.flac")
            sf.write(gecici, y, SR, subtype="PCM_16")
            gecici.replace(hedef)
        return dict(kayit_id=f"{makam}/{vid}", makam=makam, grup=vid,
                    dosya=hedef.relative_to(VERI).as_posix(), kaynak=mp3.relative_to(KAYNAK).as_posix(),
                    sure_sn=round(sf.info(hedef).duration, 2)), None
    except Exception as e:  # tek dosyanın hatası tüm işi durdurmasın
        return None, f"{mp3.name}: {e}"


def on_isleme():
    mp3ler = sorted(KAYNAK.glob("*/*.mp3"))
    print(f"{len(mp3ler)} mp3 -> {VERI / 'ses16k'}  ({ISCI} işçi)", flush=True)
    satirlar, hatalar = [], []
    with ProcessPoolExecutor(ISCI) as ex:
        for i, (satir, hata) in enumerate(ex.map(_donustur, mp3ler, chunksize=4), 1):
            if satir:
                satirlar.append(satir)
            else:
                hatalar.append(hata)
            if i % 250 == 0 or i == len(mp3ler):
                print(f"  {i}/{len(mp3ler)}", flush=True)
    k = pd.DataFrame(satirlar).sort_values("kayit_id", ignore_index=True)
    assert k["kayit_id"].is_unique, "aynı makam klasöründe aynı YouTube ID'si iki kez var"
    k.to_csv(VERI / "kayitlar.csv", index=False, encoding="utf-8-sig")
    print(f"kayitlar.csv: {len(k)} kayıt, {k['sure_sn'].sum() / 3600:.1f} saat")
    for h in hatalar:
        print("  HATA", h)


# ---------------------------------------------------------------- 2. segmentasyon
def segment_baslangiclari(sure):
    """30 sn'lik, örtüşmeyen, kayıt boyunca eşit aralıklı en fazla MAKS_SEGMENT segment; son segment kaydın
    sonunda biter (karar notası dahil). 30 sn'den kısa kayıt tek segment olur (yüklemede sıfırla doldurulur)."""
    if sure <= SEGMENT_SN:
        return [0.0]
    n = min(MAKS_SEGMENT, int(sure // SEGMENT_SN))
    return [sure - SEGMENT_SN] if n == 1 else np.linspace(0.0, sure - SEGMENT_SN, n).tolist()


def segment():
    from sklearn.model_selection import StratifiedGroupKFold

    k = pd.read_csv(VERI / "kayitlar.csv")
    # Fold'lar kayıt düzeyinde; aynı YouTube ID'sinden bölünmüş parçalar aynı fold'a düşer.
    sgkf = StratifiedGroupKFold(n_splits=FOLD_SAYISI, shuffle=True, random_state=TOHUM)
    k["fold"] = -1
    for f, (_, test) in enumerate(sgkf.split(k, k["makam"], groups=k["grup"])):
        k.loc[test, "fold"] = f
    k.to_csv(VERI / "kayitlar.csv", index=False, encoding="utf-8-sig")

    satirlar = [dict(segment_id=f"{r.kayit_id}#{j}", kayit_id=r.kayit_id, makam=r.makam, grup=r.grup,
                     fold=r.fold, dosya=r.dosya, bas_sn=round(b, 2), son_sn=round(min(b + SEGMENT_SN, r.sure_sn), 2))
                for r in k.itertuples() for j, b in enumerate(segment_baslangiclari(r.sure_sn))]
    s = pd.DataFrame(satirlar)
    s.to_csv(VERI / "segmentler.csv", index=False, encoding="utf-8-sig")

    tablo = pd.DataFrame({"kayit": k.groupby("makam").size(), "segment": s.groupby("makam").size()})
    print(f"segmentler.csv: {len(s)} segment, {len(k)} kayıt\n")
    print(tablo.sort_values("segment").to_string())
    print("\nfold başına segment:", s.groupby("fold").size().to_dict())


# ---------------------------------------------------------------- 3. spektrogram temsilleri
def segment_yukle(dosya, bas_sn, sure_sn=SEGMENT_SN):
    """Segmenti FLAC'tan okur; kısa kalırsa sonunu sıfırla doldurur (sabit uzunluk)."""
    n = int(sure_sn * SR)
    with sf.SoundFile(VERI / dosya) as f:
        f.seek(int(bas_sn * SR))
        y = f.read(n, dtype="float32")
    return np.pad(y, (0, n - len(y)))


def mel_spektrogram(y):
    """Log-mel güç spektrogramı (dB, segmentin tepesine göre, 80 dB taban): (128, T)."""
    m = librosa.feature.melspectrogram(y=y, sr=SR, power=2.0, **MEL)
    return librosa.power_to_db(m, ref=np.max, top_db=80.0).astype(np.float32)


def lineer_spektrogram(y):
    """Log lineer güç spektrogramı, 0-4 kHz (dB, segmentin tepesine göre, 80 dB taban): (1025, T)."""
    S = np.abs(librosa.stft(y, n_fft=LINEER["n_fft"], hop_length=LINEER["hop_length"])) ** 2
    S = S[: int(LINEER["fmax"] * LINEER["n_fft"] / SR) + 1]
    return librosa.power_to_db(S, ref=np.max, top_db=80.0).astype(np.float32)


def _ozet(arg):
    """Segmentin iki temsilini hesaplar; zaman ekseninde ortalama ve std'yi döndürür (analiz için)."""
    dosya, bas = arg
    y = segment_yukle(dosya, bas)
    m, l = mel_spektrogram(y), lineer_spektrogram(y)
    if not (np.isfinite(m).all() and np.isfinite(l).all()):
        return None
    return np.concatenate([m.mean(1), m.std(1)]), np.concatenate([l.mean(1), l.std(1)])


def spektrogram():
    import time

    s = pd.read_csv(VERI / "segmentler.csv")
    y = segment_yukle(s.dosya[0], s.bas_sn[0])
    t0 = time.perf_counter()
    for _ in range(5):
        m, l = mel_spektrogram(y), lineer_spektrogram(y)
    print(f"segment başına süre (tek çekirdek): {(time.perf_counter() - t0) / 5 * 1000:.0f} ms | "
          f"mel {m.shape}, lineer {l.shape}")
    print(f"{len(s)} segment işleniyor ({ISCI} işçi)...", flush=True)
    with ProcessPoolExecutor(ISCI) as ex:
        sonuc = list(ex.map(_ozet, zip(s.dosya, s.bas_sn), chunksize=16))
    bos_m, bos_l = np.full(2 * m.shape[0], np.nan, np.float32), np.full(2 * l.shape[0], np.nan, np.float32)
    mel = np.stack([r[0] if r else bos_m for r in sonuc])
    lin = np.stack([r[1] if r else bos_l for r in sonuc])
    hatali = s.segment_id[[r is None for r in sonuc]].tolist()
    np.savez_compressed(VERI / "spektrogram_ozet.npz", segment_id=s.segment_id.to_numpy(str), mel=mel, lineer=lin)
    print(f"spektrogram_ozet.npz: mel {mel.shape}, lineer {lin.shape} (zaman ortalaması + std) | "
          f"hatalı segment: {len(hatali)} {hatali[:5]}")
    sekilleri_ciz(s)


# ---------------------------------------------------------------- 4. perde dağılımı
def cent_egrisi(f0, guven, ref_hz):
    """Kare kare ref'e göre cent (seslendirilmemiş kare = NaN). 5 karelik (100 ms) NaN'a dayanıklı kayan medyan,
    CREPE'in çok sesli kayıtlarda yaptığı kısa oktav/beşli sıçramalarını bastırır."""
    ok = (guven > GUVEN) & (f0 > 0)
    c = np.full(len(f0), np.nan)
    c[ok] = 1200 * np.log2(f0[ok] / ref_hz)
    m = pd.Series(c).rolling(5, center=True, min_periods=3).median().to_numpy()
    return np.where(ok, m, np.nan)


def tonik_bul(f0, guven, son_sn=4.0):
    """Karar notası (Hz): kaydın son seslendirilmiş ~4 sn'sindeki en yoğun perde sınıfı, o notanın oktavıyla."""
    c_tum = cent_egrisi(f0, guven, 440.0)
    ok = np.flatnonzero(np.isfinite(c_tum))
    if len(ok) < 50:
        return np.nan
    son = ok[ok >= ok[-1] - int(son_sn * SR / CREPE["hop"])]
    c = c_tum[son]
    h, _ = np.histogram(c % 1200, bins=240, range=(0, 1200))
    h = np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(5), "valid")
    pc = (np.argmax(h) + 0.5) * 5
    yakin = np.abs((c - pc + 600) % 1200 - 600) < 50
    return float(440.0 * 2 ** (np.median(c[yakin]) / 1200))


def _yumusat(h, dairesel):
    k = np.exp(-0.5 * np.arange(-3, 4) ** 2)  # Gauss, sigma = 1 bölme (7,5 cent)
    if dairesel:
        return np.convolve(np.r_[h[-3:], h, h[:3]], k / k.sum(), "valid")
    return np.convolve(h, k / k.sum(), "same")


def perde_histogramlari(f0, guven, tonik_hz):
    """Toniğe göre perde sınıfı dağılımı (PCD, 160 bölme, 1 oktav) ve perde dağılımı (PD, 480 bölme, 3 oktav).
    Bölmeler 0, 7,5, 15 ... cent merkezli; 0 = tonik. Toplamları 1'e normalize."""
    c = cent_egrisi(f0, guven, tonik_hz)
    c = c[np.isfinite(c)] + BIN_CENT / 2
    pcd = np.histogram(c % 1200, bins=int(1200 / BIN_CENT), range=(0, 1200))[0].astype(np.float32)
    pdh = np.histogram(c, bins=int((PD_ARALIK[1] - PD_ARALIK[0]) / BIN_CENT), range=PD_ARALIK)[0].astype(np.float32)
    pcd, pdh = _yumusat(pcd, True), _yumusat(pdh, False)
    return pcd / max(pcd.sum(), 1e-9), pdh / max(pdh.sum(), 1e-9)


def perde_zaman(f0, guven, tonik_hz, pencere_sn=1.0):
    """CNN/ViT için 2B perde temsili: her pencerenin toniğe göre PCD'si yan yana -> (160, pencere sayısı)."""
    n = int(pencere_sn * SR / CREPE["hop"])
    return np.stack([perde_histogramlari(f0[i:i + n], guven[i:i + n], tonik_hz)[0]
                     for i in range(0, len(f0) - n + 1, n)], axis=1)


def perde():
    import time

    import torch
    import torchcrepe

    s = pd.read_csv(VERI / "segmentler.csv")
    cihaz = "cuda:0" if torch.cuda.is_available() else "cpu"
    klasor = VERI / "f0"
    klasor.mkdir(exist_ok=True)
    parca = 500
    print(f"f0 çıkarımı: {len(s)} segment, CREPE-{CREPE['model']}, {cihaz}", flush=True)
    t0 = time.time()
    for p0 in range(0, len(s), parca):
        hedef = klasor / f"parca_{p0 // parca:03d}.npz"
        if hedef.exists():  # yarıda kalırsa kaldığı yerden devam eder
            continue
        alt = s.iloc[p0:p0 + parca]
        f0s, guvens = [], []
        with ThreadPoolExecutor(4) as ex:  # disk okuma GPU ile paralel
            for y in ex.map(lambda r: segment_yukle(*r), zip(alt.dosya, alt.bas_sn)):
                # fp16: ~%25 hızlı; fp32 ile f0 farkı medyan 0,00 cent (%0,04 kare > 7,5 cent)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cihaz != "cpu"):
                    f0, per = torchcrepe.predict(torch.from_numpy(y)[None], SR, CREPE["hop"], CREPE["fmin"],
                                                 CREPE["fmax"], model=CREPE["model"], return_periodicity=True,
                                                 decoder=torchcrepe.decode.weighted_argmax, batch_size=2048,
                                                 device=cihaz)
                    per = torchcrepe.filter.median(per.float(), 3)  # .float(): torch 2.5 has no half reflection pad
                f0s.append(f0[0].float().cpu().numpy())
                guvens.append(per[0].float().cpu().numpy().astype(np.float16))
        np.savez_compressed(hedef, segment_id=alt.segment_id.to_numpy(str), f0=np.stack(f0s), guven=np.stack(guvens))
        bitti = min(p0 + parca, len(s))
        gecen = time.time() - t0
        print(f"  {bitti}/{len(s)}  ({gecen / 60:.0f} dk geçti)", flush=True)
    histogram_hesapla(s)


def f0_yukle():
    # allow_pickle: ilk sürümde segment_id object dizisi olarak yazıldı (kendi dosyalarımız)
    d = [np.load(p, allow_pickle=True) for p in sorted((VERI / "f0").glob("parca_*.npz"))]
    return (np.concatenate([x["segment_id"] for x in d]), np.concatenate([x["f0"] for x in d]),
            np.concatenate([x["guven"] for x in d]).astype(np.float32))


def histogram_hesapla(s):
    ids, f0, g = f0_yukle()
    assert (ids == s.segment_id.to_numpy()).all(), "f0 parçaları segmentler.csv ile uyuşmuyor"
    son_segment = s.groupby("kayit_id")["bas_sn"].idxmax()  # son segment kaydın sonunda biter
    tonik = {kid: tonik_bul(f0[i], g[i]) for kid, i in son_segment.items()}
    # Tonik oktavı: son notanın oktavı çok sesli kayıtta güvenilmez (bas çalgı, oktav hatası). Toniği, kaydın
    # medyan perdesi toniğin üstündeki ilk oktava düşecek şekilde kaydırırız; böylece PD aralığı melodiyi kapsar.
    for kid, idx in s.groupby("kayit_id").indices.items():
        c = np.concatenate([cent_egrisi(f0[i], g[i], 440.0) for i in idx])
        c = c[np.isfinite(c)]
        if len(c) and np.isfinite(tonik[kid]):
            tonik[kid] *= 2.0 ** np.floor((np.median(c) - 1200 * np.log2(tonik[kid] / 440.0)) / 1200)
    t = s.kayit_id.map(tonik).to_numpy()
    n_pcd, n_pd = int(1200 / BIN_CENT), int((PD_ARALIK[1] - PD_ARALIK[0]) / BIN_CENT)
    pcd, pdh = np.zeros((len(s), n_pcd), np.float32), np.zeros((len(s), n_pd), np.float32)
    for i in range(len(s)):
        if np.isfinite(t[i]):
            pcd[i], pdh[i] = perde_histogramlari(f0[i], g[i], t[i])
    seslenmis = ((g > GUVEN) & (f0 > 0)).mean(1)
    np.savez_compressed(VERI / "perde_ozet.npz", segment_id=ids.astype(str), pcd=pcd, pd=pdh, seslenmis=seslenmis,
                        tonik_hz=t)
    k = pd.read_csv(VERI / "kayitlar.csv")
    k["tonik_hz"] = k.kayit_id.map(tonik).round(2)
    k.to_csv(VERI / "kayitlar.csv", index=False, encoding="utf-8-sig")
    print(f"perde_ozet.npz: PCD {pcd.shape}, PD {pdh.shape} | tonik bulunamayan kayıt: {k.tonik_hz.isna().sum()} | "
          f"seslendirilmiş kare oranı medyan %{100 * np.median(seslenmis):.0f}, "
          f"%20'nin altında kalan segment: {(seslenmis < 0.2).sum()}")
    plt = _plt()
    SEKILLER.mkdir(exist_ok=True)
    _sekil_perde(plt, s, f0, g, t)


# ---------------------------------------------------------------- 5. analiz
def analiz():
    s = pd.read_csv(VERI / "segmentler.csv")
    sp = np.load(VERI / "spektrogram_ozet.npz", allow_pickle=True)
    assert (sp["segment_id"] == s.segment_id.to_numpy()).all()
    y, fold = s.makam.to_numpy(), s.fold.to_numpy()
    siniflar = np.array(sorted(set(y)))
    plt = _plt()
    SEKILLER.mkdir(exist_ok=True)
    # Spektrogramlar burada yalnızca zaman ortalaması+std olarak girer (uzun dönem spektrum); tam spektrogramın
    # bilgisini derin modeller kullanacak. Bu kıyas, temsillerin ham ayırt ediciliği için alt sınırdır.
    temsiller = {"mel": ("Mel (zaman ort.+std)", sp["mel"]), "lineer": ("Lineer (zaman ort.+std)", sp["lineer"])}
    if (VERI / "perde_ozet.npz").exists():
        _perde_analizi(s, y, siniflar, plt, temsiller)
    else:
        print("perde_ozet.npz yok: yalnızca mel ve lineer spektrogram analiz ediliyor")
    _siniflandirma_kiyasi(s, y, fold, siniflar, plt, temsiller)


def _perde_analizi(s, y, siniflar, plt, temsiller):
    """Makam şablonları, şablon benzerliği ve tonik tutarlılığı; PCD/PD'yi kıyas listesine ekler."""
    from scipy.cluster.hierarchy import leaves_list, linkage

    pe = np.load(VERI / "perde_ozet.npz", allow_pickle=True)
    assert (pe["segment_id"] == s.segment_id.to_numpy()).all()
    pcd = pe["pcd"]
    sablon = np.stack([pcd[y == m].mean(0) for m in siniflar])
    benzer = (sablon / np.linalg.norm(sablon, axis=1, keepdims=True)) @ (sablon / np.linalg.norm(sablon, axis=1, keepdims=True)).T
    _sekil_sablonlar(plt, siniflar, sablon)
    sira = leaves_list(linkage(sablon, "average", metric="cosine"))
    _sekil_matris(plt, benzer[np.ix_(sira, sira)], siniflar[sira], "Makam şablonları arası kosinüs benzerliği (PCD)",
                  "makam_benzerlik.png", "Benzerlik")
    ciftler = sorted(((benzer[i, j], siniflar[i], siniflar[j]) for i in range(len(siniflar))
                      for j in range(i + 1, len(siniflar))), reverse=True)[:8]
    print("En benzer şablon çiftleri:", ", ".join(f"{a}–{b} {v:.3f}" for v, a, b in ciftler))

    # Tonik tutarlılığı: kaydın ortalama PCD'sinde tonik bölmesi en güçlü 3 tepe arasında mı?
    kayit_pcd = pd.DataFrame(pcd).groupby(s.kayit_id.to_numpy()).mean().to_numpy()
    tepe3 = np.argsort(kayit_pcd, axis=1)[:, -3:]
    print(f"Tonik bölmesi (±1) kaydın en güçlü 3 perdesi arasında: %{100 * np.mean([(np.abs(((r + 1) % 160) - 1) <= 1).any() for r in tepe3]):.0f} kayıt")
    temsiller.update(pcd=("Perde sınıfı dağılımı (PCD)", pcd), pd=("Perde dağılımı (PD, 3 oktav)", pe["pd"]))


def _siniflandirma_kiyasi(s, y, fold, siniflar, plt, temsiller):
    """Her temsil için lojistik regresyon ve kNN; 5 katlı (kayıt düzeyinde gruplu) segment ve kayıt sonuçları."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    modeller = {"Lojistik regresyon": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05)),
                "kNN (k=15)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15))}
    satirlar, en_iyi = [], {}
    for anahtar, (t_ad, X) in temsiller.items():
        X = np.nan_to_num(X.astype(np.float32))
        for m_ad, yap in modeller.items():
            olas = np.zeros((len(y), len(siniflar)), np.float32)
            for f in range(FOLD_SAYISI):
                model = yap().fit(X[fold != f], y[fold != f])
                olas[fold == f] = model.predict_proba(X[fold == f])
            seg = siniflar[olas.argmax(1)]
            ko = pd.DataFrame(olas).groupby(s.kayit_id.to_numpy()).mean()  # kayıt: segment olasılıklarının ortalaması
            ky = s.groupby("kayit_id").makam.first().loc[ko.index].to_numpy()
            kt = siniflar[ko.to_numpy().argmax(1)]
            satir = dict(temsil=t_ad, model=m_ad, segment_dogruluk=accuracy_score(y, seg),
                         segment_makro_f1=f1_score(y, seg, average="macro"), kayit_dogruluk=accuracy_score(ky, kt),
                         kayit_makro_f1=f1_score(ky, kt, average="macro"))
            satirlar.append(satir)
            print(f"  {t_ad:30s} {m_ad:20s} segment doğruluk {satir['segment_dogruluk']:.3f} | "
                  f"kayıt doğruluk {satir['kayit_dogruluk']:.3f}, makro-F1 {satir['kayit_makro_f1']:.3f}", flush=True)
            if satir["kayit_makro_f1"] > en_iyi.get(anahtar, (-1,))[0]:
                en_iyi[anahtar] = (satir["kayit_makro_f1"], t_ad, m_ad, ky, kt)
    sonuc = pd.DataFrame(satirlar)
    sonuc.to_csv(VERI / "temsil_karsilastirma.csv", index=False, encoding="utf-8-sig")
    _sekil_karsilastirma(plt, sonuc)
    for anahtar, (f1, t_ad, m_ad, ky, kt) in en_iyi.items():
        cm = confusion_matrix(ky, kt, labels=siniflar, normalize="true")
        _sekil_matris(plt, cm, siniflar, f"Karışıklık matrisi (kayıt düzeyi): {t_ad}, {m_ad}, makro-F1 {f1:.2f}",
                      f"karisiklik_{anahtar}.png", "Oran", eksenler=("Tahmin", "Gerçek"))
    print(f"temsil_karsilastirma.csv ve şekiller: {SEKILLER}")


# ---------------------------------------------------------------- şekiller
RENK = dict(yuzey="#fcfcfb", murekkep="#0b0b0b", ikincil="#52514e", soluk="#898781", izgara="#e1e0d9",
            eksen="#c3c2b7", seri1="#2a78d6", seri2="#eb6834")
MAVI = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORNEK_SEGMENT = "hicaz/0NBNWmQ9XY0#0"  # Hicaz Taksimi: belirgin perdeler, tek çalgı


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": RENK["murekkep"],
        "figure.facecolor": RENK["yuzey"], "axes.facecolor": RENK["yuzey"], "savefig.facecolor": RENK["yuzey"],
        "axes.edgecolor": RENK["eksen"], "axes.linewidth": 0.8, "axes.labelcolor": RENK["ikincil"],
        "xtick.color": RENK["soluk"], "ytick.color": RENK["soluk"], "text.color": RENK["murekkep"],
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    return plt


def _sekil_temsil(plt, s):
    """Aynı kesitin mel ve lineer spektrogramı; alt satırda 150-700 Hz yakın plan (bant/bin sınırlarıyla)."""
    import librosa.display
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("mavi", MAVI)
    sec = s[s.segment_id == ORNEK_SEGMENT]
    r = (sec if len(sec) else s).iloc[0]
    y = segment_yukle(r.dosya, r.bas_sn, 10.0)
    m, l = mel_spektrogram(y), lineer_spektrogram(y)
    hop = MEL["hop_length"]
    t_kenar = np.arange(m.shape[1] + 1) * hop / SR - hop / SR / 2
    mel_merkez = librosa.mel_frequencies(MEL["n_mels"] + 2, fmin=MEL["fmin"], fmax=MEL["fmax"])[1:-1]
    mel_kenar = np.concatenate([[mel_merkez[0] - (mel_merkez[1] - mel_merkez[0]) / 2],
                                (mel_merkez[1:] + mel_merkez[:-1]) / 2,
                                [mel_merkez[-1] + (mel_merkez[-1] - mel_merkez[-2]) / 2]])
    df = SR / LINEER["n_fft"]
    lin_kenar = (np.arange(l.shape[0] + 1) - 0.5) * df

    fig, ax = plt.subplots(2, 2, figsize=(10, 6.6), constrained_layout=True)
    kw = dict(sr=SR, hop_length=hop, x_axis="time", cmap=cmap, vmin=-80, vmax=0)
    librosa.display.specshow(m, y_axis="mel", fmin=MEL["fmin"], fmax=MEL["fmax"], ax=ax[0, 0], **kw)
    librosa.display.specshow(l, y_axis="linear", y_coords=np.arange(l.shape[0]) * df, ax=ax[0, 1], **kw)
    ax[1, 0].pcolormesh(t_kenar, mel_kenar, m, cmap=cmap, vmin=-80, vmax=0)
    im = ax[1, 1].pcolormesh(t_kenar, lin_kenar, l, cmap=cmap, vmin=-80, vmax=0)
    for a in ax[1]:
        a.set(ylim=(150, 700), ylabel="Hz")
    for a in ax.flat:
        a.set_xlabel("Zaman (s)")
    dfs = f"{df:.1f}".replace(".", ",")
    ax[0, 0].set_title(f"Mel spektrogram ({MEL['n_mels']} bant, 0–8 kHz)")
    ax[0, 1].set_title(f"Lineer spektrogram (0–4 kHz, {dfs} Hz/bin)")
    ax[1, 0].set_title(f"Mel, 150–700 Hz yakın plan: bantlar ~{np.diff(mel_merkez)[5]:.0f} Hz aralıklı")
    ax[1, 1].set_title(f"Lineer, 150–700 Hz yakın plan: {dfs} Hz/bin")
    for a in ax.flat:
        a.tick_params(length=2)
    fig.colorbar(im, ax=ax, shrink=0.5, label="dB (segment tepesine göre)").outline.set_visible(False)
    fig.suptitle(f"Örnek kesit: {r.makam} / {r.kayit_id.split('/')[1]}, ilk 10 sn", x=0.01, ha="left",
                 color=RENK["ikincil"], fontsize=9)
    fig.savefig(SEKILLER / "temsil_ornegi.png", dpi=200)
    plt.close(fig)


def _sekil_cozunurluk(plt):
    """Frekansa göre bant/bin genişliği (cent) ile koma ve perde histogramı bölmesinin karşılaştırması."""
    f = np.geomspace(100, 2000, 400)
    merkez = librosa.mel_frequencies(MEL["n_mels"] + 2, fmin=MEL["fmin"], fmax=MEL["fmax"])
    mel_aralik = np.interp(f, merkez[1:], np.diff(merkez))

    def cent(d):
        return 1200 * np.log2((f + d) / f)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(f, cent(mel_aralik), color=RENK["seri1"], lw=2, solid_capstyle="round", label=f"Mel ({MEL['n_mels']} bant)")
    ax.plot(f, cent(SR / LINEER["n_fft"]), color=RENK["seri2"], lw=2, solid_capstyle="round",
            label=f"Lineer (n_fft = {LINEER['n_fft']})")
    for deger, ad in [(1200 / 53, "1 Holdrian koması ≈ 22,6 cent"), (7.5, "perde histogramı bölmesi = 7,5 cent")]:
        ax.axhline(deger, color=RENK["soluk"], lw=1, zorder=1)
        ax.text(2000, deger * 1.07, ad, color=RENK["ikincil"], fontsize=8, ha="right", va="bottom")
    ax.set(xscale="log", yscale="log", xlabel="Frekans (Hz)", ylabel="Bant / bin genişliği (cent)")
    ax.set_xticks([100, 200, 300, 500, 1000, 2000], ["100", "200", "300", "500", "1000", "2000"])
    ax.set_yticks([2, 5, 10, 20, 50, 100, 200, 500], ["2", "5", "10", "20", "50", "100", "200", "500"])
    ax.set_ylim(2, 500)
    ax.minorticks_off()
    ax.grid(True, color=RENK["izgara"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", labelcolor=RENK["ikincil"])
    ax.set_title("Frekans çözünürlüğü: mel bantları her yerde komadan geniş, lineer ~300 Hz üstünde dar")
    fig.savefig(SEKILLER / "frekans_cozunurlugu.png", dpi=200)
    plt.close(fig)


def _sekil_veri(plt, s):
    """Makam başına kayıt ve segment sayısı (segment sayısına göre sıralı)."""
    k = pd.read_csv(VERI / "kayitlar.csv")
    t = pd.DataFrame({"kayıt": k.groupby("makam").size(), "segment": s.groupby("makam").size()})
    t = t.sort_values("segment")
    fig, ax = plt.subplots(1, 2, figsize=(9, 6), sharey=True, constrained_layout=True)
    for a, sutun in zip(ax, t.columns):
        a.barh(t.index, t[sutun], height=0.55, color=RENK["seri1"])
        for i, v in enumerate(t[sutun]):
            a.text(v, i, f" {v}", va="center", fontsize=8, color=RENK["ikincil"])
        a.set_title(f"Makam başına {sutun} sayısı")
        a.grid(axis="x", color=RENK["izgara"], lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(axis="y", length=0, labelcolor=RENK["ikincil"])
        a.margins(x=0.12)
    fig.savefig(SEKILLER / "veri_dagilimi.png", dpi=200)
    plt.close(fig)


def _mavi_harita():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("mavi", MAVI)


def _tet_izgara(a):
    """12 eşit aralıklı (Batı) perde konumları: makam perdelerinin bunlardan sapması görünsün diye."""
    for c in range(100, 1200, 100):
        a.axvline(c, color=RENK["izgara"], lw=0.8, zorder=0)


def _sekil_perde(plt, s, f0, g, t):
    """Örnek segment: toniğe göre f0 eğrisi, segmentin PCD'si ve 2B perde×zaman temsili."""
    sec = np.flatnonzero(s.segment_id.to_numpy() == ORNEK_SEGMENT)
    i = sec[0] if len(sec) else 0
    zaman = np.arange(len(f0[i])) * CREPE["hop"] / SR
    cent = cent_egrisi(f0[i], g[i], t[i])
    pcd, _ = perde_histogramlari(f0[i], g[i], t[i])
    pz = perde_zaman(f0[i], g[i], t[i])
    x = np.arange(len(pcd)) * BIN_CENT

    fig = plt.figure(figsize=(10, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    a0, a1, a2 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    a0.plot(zaman, cent, color=RENK["seri1"], lw=1.5, solid_capstyle="round")
    for c in (-1200, 0, 1200):
        a0.axhline(c, color=RENK["soluk"], lw=0.8, zorder=0)
    a0.text(zaman[-1], 0, " tonik", color=RENK["ikincil"], fontsize=8, va="center")
    a0.set(xlabel="Zaman (s)", ylabel="Toniğe göre cent", xlim=(0, zaman[-1]))
    a0.set_title("f0 eğrisi (CREPE), toniğe göre")
    _tet_izgara(a1)
    a1.fill_between(x, pcd, color=RENK["seri1"], alpha=0.1, lw=0)
    a1.plot(x, pcd, color=RENK["seri1"], lw=2, solid_capstyle="round")
    a1.set(xlim=(0, 1200), ylim=(0, None), xlabel="Toniğe göre cent (ince çizgiler: 12 eşit aralık)", yticks=[])
    a1.set_xticks(range(0, 1201, 200))
    a1.set_title(f"Perde sınıfı dağılımı (PCD, {BIN_CENT} cent bölme)".replace(".", ","))
    a2.imshow(pz, origin="lower", aspect="auto", cmap=_mavi_harita(), extent=(0, pz.shape[1], 0, 1200))
    a2.set(xlabel="Zaman (s, 1 sn pencere)", ylabel="Toniğe göre cent")
    a2.set_title("2B perde×zaman temsili (CNN/ViT girdisi)")
    r = s.iloc[i]
    fig.suptitle(f"Örnek kesit: {r.makam} / {r.kayit_id.split('/')[1]}, tonik ≈ {t[i]:.1f} Hz", x=0.01, ha="left",
                 color=RENK["ikincil"], fontsize=9)
    fig.savefig(SEKILLER / "perde_ornegi.png", dpi=200)
    plt.close(fig)


def _sekil_sablonlar(plt, siniflar, sablon):
    """Her makamın ortalama PCD'si (küçük çoklu grafik)."""
    x = np.arange(sablon.shape[1]) * BIN_CENT
    fig, ax = plt.subplots(4, 5, figsize=(11, 7.5), sharex=True, constrained_layout=True)
    for a, m, h in zip(ax.flat, siniflar, sablon):
        _tet_izgara(a)
        a.fill_between(x, h, color=RENK["seri1"], alpha=0.1, lw=0)
        a.plot(x, h, color=RENK["seri1"], lw=2, solid_capstyle="round")
        a.set(xlim=(0, 1200), ylim=(0, None), yticks=[])
        a.set_xticks([0, 400, 800])  # 1200 etiketi komşu panelin 0'ıyla çakışıyordu
        a.set_title(m, fontsize=9)
    fig.supxlabel("Toniğe göre cent (ince çizgiler: 12 eşit aralık)", color=RENK["ikincil"], fontsize=9)
    fig.suptitle("Makam şablonları: ortalama perde sınıfı dağılımı", x=0.01, ha="left", fontweight="semibold")
    fig.savefig(SEKILLER / "makam_sablonlari.png", dpi=200)
    plt.close(fig)


def _sekil_matris(plt, M, etiketler, baslik, dosya, cbar_ad, eksenler=None):
    """Kare matris ısı haritası; karışıklıkta yalnızca >= 0,2 hücreler etiketlenir."""
    karisiklik = eksenler is not None
    vmin, vmax = (0.0, 1.0) if karisiklik else (float(M.min()), 1.0)
    fig, a = plt.subplots(figsize=(8.4, 7.4), constrained_layout=True)
    im = a.imshow(M, cmap=_mavi_harita(), vmin=vmin, vmax=vmax)
    a.set_xticks(range(len(etiketler)), etiketler, rotation=90)
    a.set_yticks(range(len(etiketler)), etiketler)
    a.tick_params(length=0, labelcolor=RENK["ikincil"])
    for k in a.spines.values():
        k.set_visible(False)
    if karisiklik:
        a.set(xlabel=eksenler[0], ylabel=eksenler[1])
        for (r, c), v in np.ndenumerate(M):
            if v >= 0.2:
                a.text(c, r, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=6,
                       color="#ffffff" if v > 0.55 else RENK["murekkep"])
    fig.colorbar(im, ax=a, shrink=0.6, label=cbar_ad).outline.set_visible(False)
    a.set_title(baslik)
    fig.savefig(SEKILLER / dosya, dpi=200)
    plt.close(fig)


def _sekil_karsilastirma(plt, sonuc):
    """Her temsilin en iyi basit sınıflandırıcısıyla segment ve kayıt düzeyi makro-F1."""
    en = sonuc.loc[sonuc.groupby("temsil", sort=False)["kayit_makro_f1"].idxmax()].iloc[::-1]
    yv = np.arange(len(en))
    fig, a = plt.subplots(figsize=(8, 1.2 + 0.9 * len(en)), constrained_layout=True)
    for kay, (sutun, ad, renk) in enumerate([("segment_makro_f1", "Segment düzeyi", RENK["seri1"]),
                                             ("kayit_makro_f1", "Kayıt düzeyi (segment oylaması)", RENK["seri2"])]):
        yy = yv + (0.18 if kay == 0 else -0.18)
        a.barh(yy, en[sutun], height=0.32, color=renk, label=ad)
        for v, yk in zip(en[sutun], yy):
            a.text(v, yk, f" {v:.2f}".replace(".", ","), va="center", fontsize=8, color=RENK["ikincil"])
    a.axvline(1 / 20, color=RENK["soluk"], lw=1)
    a.set_ylim(-0.62, len(en) - 0.45)
    a.text(1 / 20, -0.6, " şans düzeyi (20 sınıf)", color=RENK["ikincil"], fontsize=8, va="bottom")
    a.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    a.set_yticks(yv, [f"{t}\n{m}" for t, m in zip(en.temsil, en.model)])
    a.tick_params(axis="y", length=0, labelcolor=RENK["ikincil"])
    a.set(xlim=(0, 1), xlabel="Makro-F1 (5 katlı, kayıt düzeyinde gruplanmış)")
    a.grid(axis="x", color=RENK["izgara"], lw=0.8)
    a.set_axisbelow(True)
    a.legend(loc="upper right", labelcolor=RENK["ikincil"])
    a.set_title("Temsillerin ayırt ediciliği: basit sınıflandırıcı ile ilk kıyas")
    fig.savefig(SEKILLER / "temsil_karsilastirma.png", dpi=200)
    plt.close(fig)


def sekilleri_ciz(s):
    SEKILLER.mkdir(exist_ok=True)
    plt = _plt()
    _sekil_temsil(plt, s)
    _sekil_cozunurluk(plt)
    _sekil_veri(plt, s)
    print(f"şekiller: {SEKILLER}")


# ---------------------------------------------------------------- komut satırı
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("asama", choices=["on-isleme", "segment", "spektrogram", "perde", "analiz", "hepsi"])
    asama = p.parse_args().asama
    VERI.mkdir(parents=True, exist_ok=True)
    if asama in ("on-isleme", "hepsi"):
        on_isleme()
    if asama in ("segment", "hepsi"):
        segment()
    if asama in ("spektrogram", "hepsi"):
        spektrogram()
    if asama in ("perde", "hepsi"):
        perde()
    if asama in ("analiz", "hepsi"):
        analiz()
