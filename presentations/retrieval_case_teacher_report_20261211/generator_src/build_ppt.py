import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ppt_helpers import new_presentation
from build_slides_main_part1 import build_main_part1
from build_slides_main_part2 import build_main_part2
from build_slides_appendix import build_appendix

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
LIVE = BASE / "source_repo" / "research" / "uarcap_v3_live_status"
RCA = LIVE / "retrieval_case_analysis"
DELIVERY = BASE / "delivery"
DELIVERY.mkdir(parents=True, exist_ok=True)
OUT_PPTX = DELIVERY / "UARCap_检索案例分析_姜老师专题汇报.pptx"


def main():
    dist = json.loads((RCA / "RETRIEVAL_DISTRIBUTION_STATS.json").read_text(encoding="utf-8"))
    all_cases = json.loads((RCA / "ALL_CASES.json").read_text(encoding="utf-8"))["cases"]
    ev_manifest = json.loads((RCA / "EVIDENCE_MANIFEST.json").read_text(encoding="utf-8"))
    chart_data = json.loads((SCRIPT_DIR / "chart_data.json").read_text(encoding="utf-8"))

    data = {
        "dist": dist,
        "all_cases": all_cases,
        "cases_by_id": {c["video_id"]: c for c in all_cases},
        "ev_manifest": ev_manifest,
        "chart_data": chart_data,
        "kf_dir": RCA / "keyframes",
        "chart_dir": BASE / "charts",
    }

    prs = new_presentation()
    build_main_part1(prs, data)
    build_main_part2(prs, data)
    build_appendix(prs, data)

    # Sanity checks
    n_slides = len(prs.slides)
    missing_notes = []
    for i, sl in enumerate(prs.slides, 1):
        nt = sl.notes_slide.notes_text_frame.text.strip() if sl.has_notes_slide else ""
        if not nt:
            missing_notes.append(i)

    prs.save(str(OUT_PPTX))
    print(f"SUCCESS: Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")
    print(f"Total slides: {n_slides} (Main: 26, Appendix: {n_slides - 26})")
    print(f"Missing speaker notes: {missing_notes}")


if __name__ == "__main__":
    main()
