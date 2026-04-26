$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot

powershell.exe -ExecutionPolicy Bypass -File 'scripts\run_two_stage_subset_pipeline.ps1' `
  -Stage1Output 'outputs\stage1_voxtell_baseline_subset50_fixed' `
  -ProposalOutput 'outputs\stage1_voxtell_proposals_subset50_fixed' `
  -Stage2Output 'outputs\stage2_on_stage1_proposals_subset50_fixed' `
  -ClusterOutput 'outputs\stage2_on_stage1_proposals_clustered_subset50_fixed' `
  -SummaryJson 'outputs\two_stage_subset50_fixed_summary.json' `
  -ProgressJson 'outputs\two_stage_subset50_fixed_progress.json' `
  *> 'outputs\two_stage_subset50_fixed_run.log'
