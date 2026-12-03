$ErrorActionPreference = "Continue"
$proj = "C:\Users\sukri\Documents\MyProject"
$env:PROJ_ROOT = $proj
$py = "python"
$dataRoot  = "$proj\dataset_final_for_ai"
$benignDir = "$proj\dataset_final_for_ai\Benign_Only"
$ckptDir   = "$proj\ML_Pipeline\logs\lofo_merged\ckpt"
$fpList    = "$proj\results\revision_r1\r2_analyses\benign_fp_list.json"
$rdir      = "$proj\results\revision_r1\replay_loss\out"
$outDir    = "$proj\results\revision_r1\r2_analyses\dep_out_renamefix"
$scriptPath = "$proj\results\revision_r1\r2_analyses\deployed_sim_renamefix.py"
$logDir    = "$proj\results\revision_r1\r2_analyses\logs_renamefix"

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Guunra first (the family that drove this fix); rest in no particular order.
$families = @("Guunra","Akira","Lockbit","Bert","BlackBasta","HelloKitty","IceFire","Monti","Nitrogen","RansomEXX","RAWorld","Royal","Sodinokibi","SougoLock")

"START $(Get-Date -Format o)" | Out-File -Append "$logDir\_driver.log"
foreach ($f in $families) {
    $log = "$logDir\$f.log"
    "=== $f $(Get-Date -Format o) ===" | Out-File -Append "$logDir\_driver.log"
    & $py $scriptPath $f $dataRoot $benignDir $ckptDir $fpList $rdir $outDir *>> $log
    "--- $f done $(Get-Date -Format o) ---" | Out-File -Append "$logDir\_driver.log"
}
"ALLDONE $(Get-Date -Format o)" | Out-File -Append "$logDir\_driver.log"
