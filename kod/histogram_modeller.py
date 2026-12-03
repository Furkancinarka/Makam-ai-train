"""Perde histogramları üzerinde klasik makine öğrenmesi: lojistik regresyon, kNN, Random Forest, XGBoost, CatBoost, SVM.

makam_veri.py ile aynı 5 fold (kayda göre gruplu) ve aynı ölçüler (segment ve kayıt düzeyinde makro-F1; kayıt
tahmini = segment olasılıklarının ortalaması). Test foldu hiçbir seçimde kullanılmaz: XGBoost ve CatBoost'un ağaç
sayısı, eğitim foldlarının içinden kayda göre ayrılan %20'lik bir doğrulama kümesinde erken durdurmayla seçilir,
sonra model bu ağaç sayısıyla tüm eğitim verisinde yeniden eğitilir. Diğer modellerin ayarları sabittir (tarama yok).

Temsiller:
    pcd         PCD, 160 bölme (1 oktav, toniğe göre)
    pcd_kaggle  CNN/ViT'in Kaggle paketindeki PCD (<VERI>/kaggle_paket/pcd.npy). Aynı yöntem, ama f0 ayrı bir
                CREPE çalıştırmasından: yerel PCD ile korelasyon medyanı 0.96, segmentlerin %95'inde tonik farkı
                <= 7,5 cent. CNN/ViT ile birebir aynı girdi bu (paketteki pitch.npy ile korelasyon 0.997).
    pd_kaggle, pcd_pd_kaggle
                paketteki pd.npy ile aynı ikisi
    pcd_3dilim_kaggle
                CNN/ViT'in 2B girdisinden (paketteki pitch.npy, 160 x 30 pencere): 10'ar pencerelik üç dilimin
                toplamı, her dilim toplamı 1 olacak şekilde normalize; 480. (Yerel pcd_3dilim'den farkı: her
                1 sn'lik pencere eşit ağırlıklı, yerelde her seslendirilmiş kare.)
    pcd_pd      PCD + PD (3 oktav), 640
    pcd_3dilim  segmentin üç 10 sn'lik diliminin PCD'leri yan yana, 480 (melodinin seyrinden kaba bir iz)
    pd          PD, 480

Fold'lar (--katlar):
    kaggle  CNN/ViT koşularının kullandığı fold'lar: Kaggle veri paketindeki folds.csv (<VERI>/kaggle_paket/folds.csv).
            Varsayılan: sonuçlar CNN/ViT ile aynı test kümeleri üzerinde karşılaştırılabilir. (Bu fold'lar
            segmentler.csv'dekilerden farklıdır; segment sırası ve etiketler aynıdır.)
    yerel   segmentler.csv'deki fold sütunu (makam_veri.py'nin ilk taban çizgileri bununla hesaplandı).

*_kaggle temsilleri ve --katlar kaggle için Kaggle paketinden <VERI>/kaggle_paket/ altına şunlar indirilir:
folds.csv, pcd.npy, pd.npy, pitch.npy.

    python histogram_modeller.py                                  # hepsi; bitmiş olanlar atlanır
    python histogram_modeller.py --temsil pcd --model xgboost rf --katlar yerel

Çıktılar <VERI>/histogram_ml/<katlar>/ altında: sonuclar.csv, sinif_f1.csv, olasilik_<temsil>_<model>.npz (segment
olasılıkları; SVM için karar değerleri), rf_onem_<temsil>.csv (Random Forest özellik önemleri).
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makam_veri as mv  # noqa: E402

KOK = mv.VERI / "histogram_ml"
TEMSILLER = ["pcd", "pcd_kaggle", "pcd_pd", "pcd_3dilim", "pd", "pcd_3dilim_kaggle", "pcd_pd_kaggle", "pd_kaggle"]
MODELLER = ["lojistik", "knn", "rf", "xgboost", "catboost", "svm"]
MODEL_AD = {"lojistik": "Lojistik regresyon", "knn": "kNN (k=15)", "rf": "Random Forest", "xgboost": "XGBoost",
            "catboost": "CatBoost", "svm": "SVM (RBF)"}
TEMSIL_AD = {"pcd": "PCD (160)", "pcd_kaggle": "PCD, Kaggle paketi (160)", "pcd_pd": "PCD+PD (640)", "pcd_3dilim": "PCD x 3 zaman dilimi (480)",
             "pd": "PD (480)", "pcd_3dilim_kaggle": "PCD x 3 zaman dilimi, Kaggle paketi (480)",
             "pcd_pd_kaggle": "PCD+PD, Kaggle paketi (640)", "pd_kaggle": "PD, Kaggle paketi (480)"}


def paket(ad):
    """CNN/ViT'in Kaggle veri paketinden bir dizi (<VERI>/kaggle_paket/)."""
    return np.load(mv.VERI / "kaggle_paket" / ad, allow_pickle=False)


def dilim_pcd_paket():
    """Paketteki pitch.npy (N, 160, 30): 10'ar pencerelik üç dilim, her dilim toplamı 1 -> (N, 480)."""
    pt = paket("pitch.npy").astype(np.float32)
    X = np.stack([pt[:, :, 10 * j:10 * (j + 1)].sum(2) for j in range(3)], axis=1)
    X /= np.maximum(X.sum(2, keepdims=True), 1e-9)
    return X.reshape(len(pt), -1)


def dilim_pcd(s, tonik):
    """Her segmentin üç eşit zaman diliminin (10 sn) PCD'si yan yana -> (N, 3*160). Önbelleğe yazılır."""
    yol = KOK / "pcd_3dilim.npy"
    if yol.exists():
        return np.load(yol)
    ids, f0, g = mv.f0_yukle()
    assert (ids.astype(str) == s.segment_id.astype(str).to_numpy()).all(), "f0 ile segmentler.csv uyuşmuyor"
    n_pcd = int(1200 / mv.BIN_CENT)
    kenar = np.linspace(0, f0.shape[1], 4).astype(int)
    X = np.zeros((len(s), 3, n_pcd), np.float32)
    for i in range(len(s)):
        if np.isfinite(tonik[i]):
            for j in range(3):
                a, b = kenar[j], kenar[j + 1]
                X[i, j] = mv.perde_histogramlari(f0[i, a:b], g[i, a:b], tonik[i])[0]
    X = X.reshape(len(s), -1)
    np.save(yol, X)
    return X


def gpu_kontrol():
    """XGBoost ve CatBoost GPU'da çalışabiliyor mu (küçük bir deneme eğitimiyle)."""
    rng = np.random.default_rng(0)
    Xd, yd = rng.random((300, 8)).astype(np.float32), np.arange(300) % 3
    sonuc = {}
    try:
        from xgboost import XGBClassifier
        XGBClassifier(n_estimators=3, device="cuda", tree_method="hist").fit(Xd, yd)
        sonuc["xgboost"] = True
    except Exception as e:  # noqa: BLE001
        print("XGBoost GPU yok, CPU kullanılacak:", str(e)[:120])
        sonuc["xgboost"] = False
    try:
        from catboost import CatBoostClassifier
        CatBoostClassifier(iterations=3, task_type="GPU", verbose=False, loss_function="MultiClass").fit(Xd, yd)
        sonuc["catboost"] = True
    except Exception as e:  # noqa: BLE001
        print("CatBoost GPU yok, CPU kullanılacak:", str(e)[:120])
        sonuc["catboost"] = False
    return sonuc


def sabit_model(ad):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if ad == "lojistik":  # makam_veri.py'deki taban çizgisiyle aynı ayar
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05))
    if ad == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(15))
    if ad == "rf":
        return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0)
    if ad == "svm":
        return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"))
    raise ValueError(ad)


def boosting_model(ad, n, gpu, erken=False):
    if ad == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", device="cuda" if gpu else "cpu", eval_metric="mlogloss",
                             early_stopping_rounds=30 if erken else None, random_state=0)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=n, learning_rate=0.1, depth=6, loss_function="MultiClass",
                              task_type="GPU" if gpu else "CPU", random_seed=0, verbose=False,
                              early_stopping_rounds=50 if erken else None, allow_writing_files=False)


def boosting_egit(ad, X, y, grup, gpu, seed):
    """Ağaç sayısını eğitim içi doğrulamada erken durdurmayla seç, sonra tüm eğitim verisinde yeniden eğit."""
    from sklearn.model_selection import StratifiedGroupKFold
    itr, iva = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, grup))
    m = boosting_model(ad, 2000, gpu, erken=True)
    m.fit(X[itr], y[itr], eval_set=[(X[iva], y[iva])] if ad == "xgboost" else (X[iva], y[iva]),
          **({"verbose": False} if ad == "xgboost" else {}))
    en_iyi = (m.best_iteration if ad == "xgboost" else m.get_best_iteration()) + 1
    return boosting_model(ad, en_iyi, gpu).fit(X, y), en_iyi


def calistir(X, y, fold, grup, ad, gpu, K):
    skor = np.zeros((len(y), K), np.float32)
    onem, agac = [], []
    for f in range(mv.FOLD_SAYISI):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        if ad in ("xgboost", "catboost"):
            model, n = boosting_egit(ad, X[tr], y[tr], grup[tr], gpu[ad], seed=f)
            agac.append(n)
        else:
            model = sabit_model(ad).fit(X[tr], y[tr])
        skor[te] = model.decision_function(X[te]) if ad == "svm" else model.predict_proba(X[te])
        if ad == "rf":
            onem.append(model.feature_importances_)
        print(f"    fold {f} bitti", flush=True)
    return skor, onem, agac


def olc(skor, y, fold, kayit, K):
    from sklearn.metrics import accuracy_score, f1_score

    seg = skor.argmax(1)
    ko = pd.DataFrame(skor).groupby(kayit).mean()  # kayıt: segment olasılıklarının ortalaması
    ky = pd.Series(y).groupby(kayit).first().loc[ko.index].to_numpy()
    kt = ko.to_numpy().argmax(1)
    katlar = [f1_score(y[fold == f], seg[fold == f], average="macro") for f in range(mv.FOLD_SAYISI)]
    satir = dict(segment_dogruluk=accuracy_score(y, seg), segment_makro_f1=f1_score(y, seg, average="macro"),
                 kayit_dogruluk=accuracy_score(ky, kt), kayit_makro_f1=f1_score(ky, kt, average="macro"),
                 segment_f1_fold01=float(np.mean(katlar[:2])), segment_f1_katlar=" ".join(f"{v:.3f}" for v in katlar))
    sinif = dict(segment_f1=f1_score(y, seg, average=None, labels=range(K)),
                 kayit_f1=f1_score(ky, kt, average=None, labels=range(K)))
    return satir, sinif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temsil", nargs="+", default=TEMSILLER, choices=TEMSILLER)
    ap.add_argument("--model", nargs="+", default=MODELLER, choices=MODELLER)
    ap.add_argument("--katlar", default="kaggle", choices=["kaggle", "yerel"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    CIKTI = KOK / a.katlar
    CIKTI.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(mv.VERI / "segmentler.csv")
    pe = np.load(mv.VERI / "perde_ozet.npz", allow_pickle=True)
    assert (pe["segment_id"].astype(str) == s.segment_id.astype(str).to_numpy()).all()
    siniflar = np.array(sorted(set(s.makam)))
    K = len(siniflar)
    y = np.searchsorted(siniflar, s.makam.to_numpy())
    if a.katlar == "kaggle":
        kf = pd.read_csv(mv.VERI / "kaggle_paket" / "folds.csv")
        assert (kf.segment.astype(str) == s.segment_id.astype(str)).all(), "paketteki folds.csv sırası farklı"
        assert (kf.makam.to_numpy() == s.makam.to_numpy()).all(), "paketteki etiketler farklı"
        fold = kf.fold.to_numpy()
    else:
        fold = s.fold.to_numpy()
    kayit = s.kayit_id.to_numpy()
    print(f"fold'lar: {a.katlar} {np.bincount(fold).tolist()}", flush=True)
    pcd, pdh = pe["pcd"].astype(np.float32), pe["pd"].astype(np.float32)
    veri = {"pcd": lambda: pcd,
            "pcd_kaggle": lambda: paket("pcd.npy"), "pd_kaggle": lambda: paket("pd.npy"),
            "pcd_pd_kaggle": lambda: np.hstack([paket("pcd.npy"), paket("pd.npy")]),
            "pcd_3dilim_kaggle": dilim_pcd_paket,
            "pcd_pd": lambda: np.hstack([pcd, pdh]),
            "pcd_3dilim": lambda: dilim_pcd(s, pe["tonik_hz"]), "pd": lambda: pdh}
    gpu = gpu_kontrol() if {"xgboost", "catboost"} & set(a.model) else {}
    print("GPU:", gpu, flush=True)

    sonuc_yol, sinif_yol = CIKTI / "sonuclar.csv", CIKTI / "sinif_f1.csv"
    bitmis = set()
    if sonuc_yol.exists():
        eski = pd.read_csv(sonuc_yol)
        bitmis = set(zip(eski.temsil_kod, eski.model_kod))

    for t in a.temsil:
        X = np.nan_to_num(veri[t]().astype(np.float32))
        for m in a.model:
            if (t, m) in bitmis:
                print(f"atlandı (bitmiş): {t} {m}")
                continue
            print(f"{TEMSIL_AD[t]} | {MODEL_AD[m]} ...", flush=True)
            t0 = time.time()
            skor, onem, agac = calistir(X, y, fold, s.grup.to_numpy(), m, gpu, K)  # iç doğrulama: YouTube grubuna göre
            satir, sinif = olc(skor, y, fold, kayit, K)
            satir = dict(temsil=TEMSIL_AD[t], model=MODEL_AD[m], **satir, sure_dk=round((time.time() - t0) / 60, 1),
                         agac_sayisi=" ".join(map(str, agac)), temsil_kod=t, model_kod=m)
            pd.DataFrame([satir]).to_csv(sonuc_yol, mode="a", header=not sonuc_yol.exists(), index=False,
                                         encoding="utf-8-sig")
            pd.DataFrame(dict(temsil=TEMSIL_AD[t], model=MODEL_AD[m], makam=siniflar, **sinif)).to_csv(
                sinif_yol, mode="a", header=not sinif_yol.exists(), index=False, encoding="utf-8-sig")
            np.savez_compressed(CIKTI / f"olasilik_{t}_{m}.npz", skor=skor, segment_id=s.segment_id.to_numpy(),
                                siniflar=siniflar)
            if onem:
                pd.DataFrame(dict(ozellik=np.arange(X.shape[1]), onem=np.mean(onem, 0))).to_csv(
                    CIKTI / f"rf_onem_{t}.csv", index=False)
            print(f"  segment makro-F1 {satir['segment_makro_f1']:.3f} (fold 0-1: {satir['segment_f1_fold01']:.3f}) "
                  f"| kayıt makro-F1 {satir['kayit_makro_f1']:.3f} | {satir['sure_dk']} dk {satir['agac_sayisi']}",
                  flush=True)


if __name__ == "__main__":
    main()
