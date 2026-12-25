# Usage (PowerShell, in the project folder):  .\pack_submission.ps1 HeavyRain   ->  DLC_A2_HeavyRain.zip
# Packs notebooks, code, report, models (< 50 MB) and small result files. The datasets are NOT included.
param([Parameter(Mandatory=$true)][string]$Team)
$out = "DLC_A2_$Team.zip"
$stage = "_pack_stage"
$items = @(
  "part1_phishing.ipynb","part2_logs.ipynb","part3_handover.ipynb",
  "predict.py","dlc2_common.py","models.py","make_report.py",
  "README.md","SCREENSHOTS.md","requirements.txt","requirements-lock.txt",
  "redteam_urls.csv","handover","models","report",
  "artifacts/results_part1.json","artifacts/results_part2.json","artifacts/results_part3.json",
  "artifacts/url_split_manifest.csv.gz","artifacts/logs_split_manifest.csv.gz","artifacts/figures"
)
$missing = $items | Where-Object { -not (Test-Path $_) }
if (-not (Test-Path "report\report.pdf")) { $missing += "report\report.pdf" }
if ($missing) { Write-Host "Missing (create them first):" ($missing -join ", ") -ForegroundColor Red; exit 1 }

$mb = (Get-ChildItem models -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Models folder: {0:N2} MB (limit 50 MB)" -f $mb)
if ($mb -ge 50) { Write-Host "Models are too large." -ForegroundColor Red; exit 1 }

if (Test-Path $out) { Remove-Item $out }
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null
foreach ($i in $items) {
  $dest = Join-Path $stage $i
  New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
  Copy-Item $i $dest -Recurse
}
Copy-Item "report\report.pdf" (Join-Path $stage "DLC_A2_${Team}_report.pdf")
tar -a -c -f $out -C $stage .
Remove-Item $stage -Recurse -Force
Write-Host "Created $out"
Write-Host "Check: the archive must NOT contain the datasets. Files named like the datasets (should print nothing):"
tar -tf $out | Select-String -Pattern "PhiUSIIL|Event_traces|anomaly_label|HDFS_v1"
