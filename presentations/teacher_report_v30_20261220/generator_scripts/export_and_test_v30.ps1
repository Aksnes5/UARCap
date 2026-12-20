$ErrorActionPreference = "Stop"

$scriptDir   = "D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211\scripts"
$deliveryDir = "D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211\delivery_v3.0"
New-Item -ItemType Directory -Force -Path $deliveryDir | Out-Null

$stagedHidden  = Join-Path $scriptDir "_tmp_v30_built.pptx"
$normHidden    = Join-Path $scriptDir "_tmp_v30_normalized_hidden.pptx"
$mainPdfSource = Join-Path $scriptDir "_tmp_v30_main_pdf_source.pptx"
$auditJsonPath = Join-Path $scriptDir "v30_audit.json"

$outMainPptx   = Join-Path $deliveryDir "UARCap_姜老师专题汇报_V3.0_主讲版.pptx"
$outFullPptx   = Join-Path $deliveryDir "UARCap_姜老师专题汇报_V3.0_完整含备用页版.pptx"
$outPdfMain    = Join-Path $deliveryDir "UARCap_姜老师专题汇报_V3.0_主讲版.pdf"
$outPdfFull    = Join-Path $deliveryDir "UARCap_姜老师专题汇报_V3.0_完整含备用页版.pdf"
$logOut        = Join-Path $scriptDir "v30_slideshow_test_log.txt"

$auditJson = Get-Content $auditJsonPath -Raw | ConvertFrom-Json
$EXPECTED_SLIDES = 50
$EXPECTED_LINKS  = 54
$EXPECTED_HIDDEN = "7,10,13,15,16,18,19,20,27,28"

Add-Type @"
using System;
using System.Text;
using System.Runtime.InteropServices;
public class PptSlideshowDriverV30 {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassName(IntPtr hWnd, StringBuilder lpClassName, int nMaxCount);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
    public const uint WM_KEYDOWN = 0x0100;
    public const uint WM_KEYUP   = 0x0101;
    public static IntPtr FindScreen() {
        IntPtr found = IntPtr.Zero;
        EnumWindows((h, l) => {
            if (!IsWindowVisible(h)) return true;
            var cls = new StringBuilder(256); GetClassName(h, cls, cls.Capacity);
            if (cls.ToString() == "screenClass") { found = h; return false; }
            return true;
        }, IntPtr.Zero);
        return found;
    }
    public static void SendKey(IntPtr h, int vk) {
        PostMessage(h, WM_KEYDOWN, new IntPtr(vk), IntPtr.Zero);
        System.Threading.Thread.Sleep(30);
        PostMessage(h, WM_KEYUP, new IntPtr(vk), IntPtr.Zero);
        System.Threading.Thread.Sleep(50);
    }
}
"@

$logs = New-Object System.Collections.Generic.List[string]
function Log($msg) {
    Write-Output $msg
    $logs.Add($msg)
}

function Audit-GeometryAndZOrder($pres, $label) {
    $totalBtns = 0
    $occluded  = 0
    $nonNavAbove = 0
    for ($i = 1; $i -le $pres.Slides.Count; $i++) {
        $sl = $pres.Slides.Item($i)
        $n = $sl.Shapes.Count
        $navIndices = New-Object System.Collections.Generic.HashSet[int]
        for ($si = 1; $si -le $n; $si++) {
            try {
                if ($sl.Shapes.Item($si).ActionSettings.Item(1).Action -eq 7) {
                    $navIndices.Add($si) | Out-Null
                }
            } catch {}
        }
        foreach ($si in $navIndices) {
            $totalBtns++
            $sh = $sl.Shapes.Item($si)
            $bx1 = $sh.Left; $by1 = $sh.Top; $bx2 = $sh.Left + $sh.Width; $by2 = $sh.Top + $sh.Height
            for ($sj = $si + 1; $sj -le $n; $sj++) {
                if (-not $navIndices.Contains($sj)) {
                    $nonNavAbove++
                }
                $o = $sl.Shapes.Item($sj)
                $ox1 = $o.Left; $oy1 = $o.Top; $ox2 = $o.Left + $o.Width; $oy2 = $o.Top + $o.Height
                if ($bx1 -lt $ox2 -and $bx2 -gt $ox1 -and $by1 -lt $oy2 -and $by2 -gt $oy1) {
                    $occluded++
                    Log "  [OCCLUDED $label] Slide $i '$($sh.Name)' occluded by '$($o.Name)' (Z=$sj)"
                }
            }
        }
    }
    Log "[$label GEOM/Z-ORDER] TotalButtons=$totalBtns | OccludedButtons=$occluded | NonNavShapesAboveButtons=$nonNavAbove"
    if ($totalBtns -ne $EXPECTED_LINKS -or $occluded -gt 0 -or $nonNavAbove -gt 0) {
        throw "Geometry/Z-order audit failed on $label (btns=$totalBtns, occluded=$occluded, nonNavAbove=$nonNavAbove)"
    }
}

function Test-AllLinksInRealSlideshow($pres, $label, $checkHiddenSkip) {
    $pres.SlideShowSettings.ShowType = 1
    $pres.SlideShowSettings.ShowPresenterView = 0
    $pres.SlideShowSettings.AdvanceMode = 1
    $ssw = $pres.SlideShowSettings.Run()
    Start-Sleep -Milliseconds 700
    try {
        $hw = [PptSlideshowDriverV30]::FindScreen()
        if ($hw -eq [IntPtr]::Zero) { throw "Could not find screenClass HWND for $label" }
        $v = $ssw.View

        if ($checkHiddenSkip) {
            $skipTests = @(
                @(6,  8,  "S06 -> Next() skips hidden C1(7) -> S07(8)"),
                @(9,  11, "S08 -> Next() skips hidden C2(10) -> S09(11)"),
                @(12, 14, "S10 -> Next() skips hidden C3(13) -> S11(14)"),
                @(14, 17, "S11 -> Next() skips hidden B1(15),B2(16) -> S12(17)"),
                @(17, 21, "S12 -> Next() skips hidden B3(18),B4(19),B5(20) -> S13(21)"),
                @(26, 29, "S18 -> Next() skips hidden B6(27),B7(28) -> S19(29)")
            )
            foreach ($t in $skipTests) {
                $v.GotoSlide($t[0])
                Start-Sleep -Milliseconds 150
                $v.Next()
                Start-Sleep -Milliseconds 150
                $got = $v.Slide.SlideIndex
                $ok = ($got -eq $t[1])
                Log "  [$label SKIP] $($t[2]) => Got=$got | PASS=$ok"
                if (-not $ok) { throw "Skip test failed on $label" }
            }
        }

        $bySlide = @{}
        foreach ($lnk in $auditJson.links) {
            $k = [int]$lnk.src_phys
            if (-not $bySlide.ContainsKey($k)) { $bySlide[$k] = New-Object System.Collections.Generic.List[object] }
            $bySlide[$k].Add($lnk)
        }

        $pass = 0; $fail = 0
        foreach ($src in ($bySlide.Keys | Sort-Object)) {
            $list = $bySlide[$src]
            for ($idx = 0; $idx -lt $list.Count; $idx++) {
                $lnk = $list[$idx]
                $tabs = $idx + 1
                $v.GotoSlide($src)
                Start-Sleep -Milliseconds 150
                for ($t = 0; $t -lt $tabs; $t++) { [PptSlideshowDriverV30]::SendKey($hw, 0x09) }
                Start-Sleep -Milliseconds 80
                [PptSlideshowDriverV30]::SendKey($hw, 0x0D)
                Start-Sleep -Milliseconds 220
                $got = $v.Slide.SlideIndex
                $exp = [int]$lnk.dst_phys
                if ($got -eq $exp) {
                    $pass++
                    Log "  [$label ACTIVATE PASS #$pass] S$src($($lnk.src_label)) tab#$tabs '$($lnk.btn_text)' -> S$got ($($lnk.dst_label))"
                } else {
                    $fail++
                    Log "  [$label ACTIVATE FAIL] S$src($($lnk.src_label)) tab#$tabs '$($lnk.btn_text)' -> got S$got (expect S$exp [$($lnk.dst_label)])"
                }
            }
        }
        Log "[$label SLIDESHOW UI ACTIVATION SUMMARY] PASS=$pass / $EXPECTED_LINKS | FAIL=$fail"
        if ($fail -gt 0 -or $pass -ne $EXPECTED_LINKS) { throw "Slideshow activation failed on $label (pass=$pass, fail=$fail)" }
    } finally {
        $ssw.View.Exit()
        Start-Sleep -Milliseconds 350
    }
}

Log "=== V3.0 COM NORMALIZATION, DUAL-PPTX + DUAL-PDF EXPORT & 54/54 SLIDESHOW VERIFICATION ==="

$pp = New-Object -ComObject PowerPoint.Application
$pp.Visible = -1
try {
    # 1. Open staged build -> normalize via PowerPoint COM SaveAs (slide1..slide50 sequential!)
    $pres = $pp.Presentations.Open($stagedHidden, $false, $false, $true)
    try {
        $nSlides = $pres.Slides.Count
        Log "TotalSlides=$nSlides"
        if ($nSlides -ne $EXPECTED_SLIDES) { throw "Expected $EXPECTED_SLIDES slides, got $nSlides" }

        $hiddenList = New-Object System.Collections.Generic.List[int]
        for ($i = 1; $i -le $nSlides; $i++) {
            if ($pres.Slides.Item($i).SlideShowTransition.Hidden -eq -1) { $hiddenList.Add($i) }
        }
        Log ("HiddenSlideIndices=" + ($hiddenList -join ","))
        if (($hiddenList -join ",") -ne $EXPECTED_HIDDEN) {
            throw "Unexpected hidden slide list: $($hiddenList -join ',')"
        }

        Audit-GeometryAndZOrder $pres "MAIN_HIDDEN_PPTX"

        # Save COM-normalized hidden Main PPTX
        if (Test-Path $normHidden) { Remove-Item $normHidden -Force }
        $pres.SaveAs($normHidden, 24)
        Log "Saved COM-normalized hidden PPTX: $normHidden"

        # Export Unhidden Full Compatible PPTX (ALL 50 slides unhidden) + Full 50-page PDF
        for ($i = 1; $i -le $nSlides; $i++) {
            $pres.Slides.Item($i).SlideShowTransition.Hidden = 0
        }
        if (Test-Path $outFullPptx) { Remove-Item $outFullPptx -Force }
        $pres.SaveAs($outFullPptx, 24)
        Log "Saved unhidden full PPTX: $outFullPptx ($((Get-Item $outFullPptx).Length) bytes)"

        Log "Exporting Full 50-Page PDF with 54 clickable internal links..."
        if (Test-Path $outPdfFull) { Remove-Item $outPdfFull -Force }
        $pres.SaveAs($outPdfFull, 32)
        $pres.Saved = -1
        Log "PDF_FULL_BYTES=$((Get-Item $outPdfFull).Length)"
    } finally {
        $pres.Close()
    }

    Copy-Item -Path $normHidden -Destination $outMainPptx -Force
    Log "Saved delivery Main PPTX: $outMainPptx ($((Get-Item $outMainPptx).Length) bytes)"

    # 2. Export Clean 40-Page Main PDF from static-badge source (hidden slides skipped, ZERO dead buttons!)
    $tmpPdfMain = Join-Path $scriptDir "_tmp_v30_main.pdf"
    if (Test-Path $tmpPdfMain) { Remove-Item $tmpPdfMain -Force }
    $presMainPdf = $pp.Presentations.Open($mainPdfSource, $false, $false, $true)
    try {
        $presMainPdf.PrintOptions.Ranges.ClearAll()
        $rng = $presMainPdf.PrintOptions.Ranges.Add(1, $presMainPdf.Slides.Count)
        Log "Exporting Main 40-Page PDF (static Full-PDF page badges, hidden slides skipped)..."
        $presMainPdf.ExportAsFixedFormat($tmpPdfMain, 2, 2, 0, 1, 1, 0, $rng, 1, "", $true, $true, $true, $true, $false)
        $presMainPdf.Saved = -1
    } finally {
        $presMainPdf.Close()
    }
    Copy-Item -Path $tmpPdfMain -Destination $outPdfMain -Force
    Log "PDF_MAIN_BYTES=$((Get-Item $outPdfMain).Length)"

    # 3. REAL PowerPoint Slideshow Activation Verification of ALL 54 Links on BOTH PPTX Files!
    $pCheck1 = $pp.Presentations.Open($outMainPptx, $true, $false, $true)
    try {
        Audit-GeometryAndZOrder $pCheck1 "FINAL_MAIN_PPTX"
        Test-AllLinksInRealSlideshow $pCheck1 "FINAL_MAIN_PPTX" $true
    } finally {
        $pCheck1.Close()
    }

    $pCheck2 = $pp.Presentations.Open($outFullPptx, $true, $false, $true)
    try {
        $remHidden = 0
        for ($i = 1; $i -le $pCheck2.Slides.Count; $i++) {
            if ($pCheck2.Slides.Item($i).SlideShowTransition.Hidden -eq -1) { $remHidden++ }
        }
        Log "FINAL_FULL_PPTX HiddenSlides=$remHidden (expected 0)"
        if ($remHidden -ne 0) { throw "Full PPTX still has $remHidden hidden slides!" }
        Audit-GeometryAndZOrder $pCheck2 "FINAL_FULL_PPTX"
        Test-AllLinksInRealSlideshow $pCheck2 "FINAL_FULL_PPTX" $false
    } finally {
        $pCheck2.Close()
    }

    Log "ALL_V30_TESTS_AND_EXPORTS_OK"
} finally {
    $pp.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($pp) | Out-Null
}

$logs | Out-File -FilePath $logOut -Encoding utf8
