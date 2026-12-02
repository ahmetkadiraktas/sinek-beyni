"""indir.py: ağa çıkmadan denetlenebilen kısımlar (özet denetimi, hazırlık komutları, sabitlenmiş sürümler)."""
import hashlib
import sys

import indir


def test_denetle_eksik_ve_bozuk_dosyayi_bulur(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"merhaba")
    (tmp_path / "b.bin").write_bytes(b"bozuk")
    beklenen = {"a.bin": hashlib.sha256(b"merhaba").hexdigest(), "b.bin": hashlib.sha256(b"x").hexdigest(),
                "c.bin": "0" * 64}
    assert indir.denetle(tmp_path, beklenen) == ["b.bin", "c.bin"]
    assert indir.denetle(tmp_path, {"a.bin": hashlib.md5(b"merhaba").hexdigest()}, indir.md5) == []


def test_kedi_kopek_hazirligi_ayni_pythonla():
    assert indir.komutlar("kedi-kopek") == [[sys.executable, "veri_hazirla.py"], [sys.executable, "clip_cikar.py"]]
    assert indir.komutlar("pets") == [] and indir.komutlar("kuairand") == []


def test_surumler_sabit_ve_ozetler_tam():
    for ayar in indir.HF.values():
        assert len(ayar["surum"]) == 40 and all(len(h) == 64 for h in ayar["sha256"].values())
    assert indir.HF["kedi-kopek"]["klasor"] == "veri/hf"  # veri_hazirla.py veri/hf/data/*.parquet okur
    assert len(indir.KUAIRAND["md5"]) == 32


def test_flywire_yalniz_adim_yazar(capsys):
    indir.main(["flywire"])
    assert "codex.flywire.ai" in capsys.readouterr().out
