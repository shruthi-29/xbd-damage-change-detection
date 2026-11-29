# E13 reproducibility run: fresh clone + fresh venv, smoke test, then one full seed (42, all 5 models).
# Usage: .\run_e13.ps1 -Root <folder holding repo\ and venv\> -DataDir <folder holding the xBD archive and extract>
param(
    [Parameter(Mandatory)] [string] $Root,
    [Parameter(Mandatory)] [string] $DataDir
)
$ErrorActionPreference = 'Stop'
$repo = "$Root\repo"
$py   = "$Root\venv\Scripts\python.exe"
$runs = "$Root\runs"
New-Item -ItemType Directory -Force $runs | Out-Null

# Dataset: the same verified archive, already extracted, reused to avoid an 8 GB re-download.
$env:XBD_ARCHIVE     = "$DataDir\train_images_labels_targets.tar"
$env:XBD_EXTRACT_DIR = "$DataDir\xbd_extracted"
$env:MPLBACKEND = 'Agg'

& $py -m pip freeze | Set-Content "$runs\pip_freeze.txt"
Set-Location "$repo\notebooks"

function Invoke-Notebook($nb, $label) {
    $t0 = Get-Date
    "[$(Get-Date -Format s)] START $label ($nb)"
    & $py -m jupyter nbconvert --to notebook --execute $nb --output-dir $runs --output "$label.ipynb" `
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 2>&1 | Out-File "$runs\$label.log" -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE); see $runs\$label.log" }
    "[$(Get-Date -Format s)] DONE  $label in $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}

# 1) Smoke test exactly as documented (SMOKE_TEST = True default -> xbd_results_smoke/)
Remove-Item Env:XBD_OUTPUT_DIR -ErrorAction SilentlyContinue
Invoke-Notebook '00_pipeline.ipynb' 'e13_smoke'

# 2) One full seed: the only change to the documented notebook is SMOKE_TEST = False and SEEDS = (42,)
& $py -c @"
import json
nb = json.load(open('00_pipeline.ipynb', encoding='utf-8'))
n = 0
for c in nb['cells']:
    s = ''.join(c['source'])
    if 'SMOKE_TEST = True' in s and 'SEEDS = (42,) if SMOKE_TEST' in s:
        s = s.replace('SMOKE_TEST = True', 'SMOKE_TEST = False', 1)
        s = s.replace('SEEDS = (42,) if SMOKE_TEST else (42, 123, 2026)',
                      'SEEDS = (42,) if SMOKE_TEST else (42, 123, 2026)\nSEEDS = (42,)  # E13: one full seed', 1)
        lines = s.split('\n'); c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]; n += 1
assert n == 1, n
json.dump(nb, open('e13_full_seed42.ipynb', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('patched config cells:', n)
"@
$env:XBD_OUTPUT_DIR = "$repo\xbd_results_repro"
Invoke-Notebook 'e13_full_seed42.ipynb' 'e13_full_seed42'
"[$(Get-Date -Format s)] ALL DONE"
