"""Veri gerektiren testler veri yokken başarısız değil, "atlandı" görünür (bkz. VERI.md).

Testler depo kökünden çalıştırılır (`python -m pytest`), çünkü kod `veri/...` yollarını köke göre okur.
Yalnız `veri/` altındaki eksik dosyalar atlanır; başka her FileNotFoundError hata olarak kalır.
"""
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri"
DOSYA_GEREKEN = {"test_foto_yolu_kacisi_engellenir": VERI / "kedi" / "0000.jpg"}


def veri_eksigi(hata: BaseException) -> str | None:
    """Hata `veri/` altında eksik bir dosyadan geliyorsa o dosyanın köke göre yolu, değilse None."""
    if not isinstance(hata, FileNotFoundError) or not hata.filename:
        return None
    yol = Path(hata.filename)
    yol = (yol if yol.is_absolute() else Path.cwd() / yol).resolve()
    return str(yol.relative_to(KOK)) if yol.is_relative_to(VERI) else None


def pytest_collection_modifyitems(items):
    for oge in items:
        gereken = DOSYA_GEREKEN.get(oge.originalname)
        if gereken is not None and not gereken.exists():
            oge.add_marker(pytest.mark.skip(reason=f"veri yok: {gereken.relative_to(KOK)} (bkz. VERI.md)"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    sonuc = yield
    rapor = sonuc.get_result()
    if rapor.failed and call.excinfo is not None:
        eksik = veri_eksigi(call.excinfo.value)
        if eksik:
            rapor.outcome = "skipped"
            rapor.longrepr = (str(item.path), item.location[1] or 0, f"veri yok: {eksik} (bkz. VERI.md)")
