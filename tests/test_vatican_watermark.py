from pathlib import Path
from PIL import Image
import pytest

from rediscover.ocr.vatican_watermark import (
    DEFAULT_TEMPLATE_PATH,
    VaticanWatermarkSuppressor,
    is_vatican_watermark_text,
)


def test_watermark_text_safety_filter():
    assert is_vatican_watermark_text("Vaticana ALL R")
    assert is_vatican_watermark_text("Biblioteca Apostolica")
    assert is_vatican_watermark_text("aticana ALLA")
    assert is_vatican_watermark_text("powered by AMLAD NTT DATA")
    assert is_vatican_watermark_text("Vaticana")
    assert is_vatican_watermark_text("vaticana At")
    assert is_vatican_watermark_text("Apostolci")
    assert not is_vatican_watermark_text("Copia d'uno capitolo del Marchese")
    assert not is_vatican_watermark_text("Da Roma li 21 Marzo 1648")
    assert not is_vatican_watermark_text("Si trovano nel coc. Vaticano segnato num. 6436")
    assert not is_vatican_watermark_text("Modara scrittor Apostolico, li quali citati")


@pytest.mark.skipif(
    not DEFAULT_TEMPLATE_PATH.exists(),
    reason="Vatican watermark template not staged in data/models/",
)
def test_suppressor_skips_narrow_stub_and_blank_white():
    sup = VaticanWatermarkSuppressor()
    # Narrow stub (like Urb.lat.1083 p0250 397x5000)
    stub = Image.new("RGB", (100, 1200), (230, 225, 215))
    out_stub, meta_stub = sup.suppress(stub)
    assert not meta_stub.applied
    assert meta_stub.skipped_reason == "narrow_stub_aspect"
    assert out_stub.height == int(1200 * (1.0 - sup.banner_crop_frac))

    # Plain un-watermarked parchment must NOT trigger watermark subtraction
    blank = Image.new("RGB", (1600, 2250), (235, 230, 218))
    out_blank, meta_blank = sup.suppress(blank)
    assert not meta_blank.applied
    assert out_blank.size == (1600, int(2250 * (1.0 - sup.banner_crop_frac)))


@pytest.mark.skipif(
    not (
        DEFAULT_TEMPLATE_PATH.exists()
        and Path(
            "data/corpora_htr/vatican_avvisi_urblat/MSS_Urb.lat.1038.pt.A/images/p0115.jpg"
        ).exists()
    ),
    reason="Local DigiVatLib pilot page not cached",
)
def test_suppressor_applies_on_real_vatican_page():
    sup = VaticanWatermarkSuppressor()
    im = Image.open(
        "data/corpora_htr/vatican_avvisi_urblat/MSS_Urb.lat.1038.pt.A/images/p0115.jpg"
    )
    out, meta = sup.suppress(im)
    assert meta.applied
    assert abs(meta.dx) <= 2
    assert abs(meta.dy) <= 4
    assert meta.corr >= 0.45
    assert meta.gain >= 0.8
    assert out.width == im.width
    assert out.height < im.height
