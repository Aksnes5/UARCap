from pathlib import Path
import fitz  # PyMuPDF

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
DELIVERY = BASE / "delivery"
OUT_DIR = BASE / "rendered_slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

pdf_files = list(DELIVERY.glob("*.pdf"))
if not pdf_files:
    raise FileNotFoundError("No PDF found in delivery/")
pdf_path = pdf_files[0]

# Clear old pngs
for old in OUT_DIR.glob("slide_*.png"):
    old.unlink()

doc = fitz.open(str(pdf_path))
print(f"PDF: {pdf_path.name}, pages={len(doc)}")
mat = fitz.Matrix(1.6, 1.6)  # ~153 DPI crisp preview for 16:9
for i, page in enumerate(doc, 1):
    pix = page.get_pixmap(matrix=mat, alpha=False)
    out_p = OUT_DIR / f"slide_{i:02d}.png"
    pix.save(str(out_p))
doc.close()
print(f"Rendered {len(list(OUT_DIR.glob('slide_*.png')))} PNGs to {OUT_DIR}")
