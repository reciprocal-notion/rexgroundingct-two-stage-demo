param(
    [string]$Python = 'C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe',
    [string]$Manifest = 'data\rexgroundingct_stage1_subset\manifest_stage1_subset_50images.jsonl',
    [string]$RawRoot = 'data\rexgroundingct_2d_repo',
    [string]$VoxTellModelDir = 'data\voxtell_ckpt\voxtell_v1.1',
    [string]$TextModel = 'data/modelscope_models/Qwen/Qwen3-Embedding-4B',
    [string]$Stage1Output = 'outputs\stage1_voxtell_baseline_subset50',
    [string]$ProposalOutput = 'outputs\stage1_voxtell_proposals_subset50',
    [string]$Stage2Output = 'outputs\stage2_on_stage1_proposals_subset50',
    [string]$ClusterOutput = 'outputs\stage2_on_stage1_proposals_clustered_subset50',
    [string]$SummaryJson = 'outputs\two_stage_subset50_summary.json',
    [string]$ProgressJson = 'outputs\two_stage_subset50_progress.json',
    [string]$Checkpoint = 'outputs\stage2_stunet_full\best.pt',
    [string]$Variant = 'STU-Net-S',
    [string]$Device = 'cuda'
)

$ErrorActionPreference = 'Stop'

function Write-JsonFile {
    param(
        [string]$Path,
        [object]$Payload
    )
    $dir = Split-Path -Parent $Path
    if ($dir -and -not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $json = $Payload | ConvertTo-Json -Depth 100
    [System.IO.File]::WriteAllText($Path, $json, [System.Text.UTF8Encoding]::new($false))
}

function Update-StepState {
    param(
        [hashtable]$State,
        [string]$Name,
        [string[]]$Command,
        [string]$Status,
        [double]$StartedAt = 0,
        [double]$ElapsedSeconds = 0
    )
    if ($Status -eq 'running') {
        $State.current_step = $Name
        $State.step_status[$Name] = @{
            status = 'running'
            started_at = $StartedAt
            command = $Command
        }
    } elseif ($Status -eq 'completed') {
        $State.step_status[$Name] = @{
            status = 'completed'
            elapsed_seconds = $ElapsedSeconds
            command = $Command
        }
        $State.completed_steps += $Name
    }
}

function Invoke-Step {
    param(
        [hashtable]$State,
        [string]$Name,
        [string[]]$Command,
        [string]$ProgressJsonPath
    )

    $startedAt = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    Update-StepState -State $State -Name $Name -Command $Command -Status 'running' -StartedAt $startedAt
    Write-JsonFile -Path $ProgressJsonPath -Payload $State

    & $Command[0] $Command[1..($Command.Length - 1)]
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Name' failed with exit code $LASTEXITCODE"
    }

    $elapsed = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0) - $startedAt
    Update-StepState -State $State -Name $Name -Command $Command -Status 'completed' -ElapsedSeconds $elapsed
    Write-JsonFile -Path $ProgressJsonPath -Payload $State
}

$state = @{
    started_at = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    current_step = $null
    current_case = $null
    current_proposal = $null
    last_updated_at = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    progress_detail = $null
    completed_steps = @()
    step_status = @{}
    artifacts = @{
        stage1_output = $Stage1Output
        proposal_output = $ProposalOutput
        stage2_output = $Stage2Output
        cluster_output = $ClusterOutput
        summary_json = $SummaryJson
    }
}

Write-JsonFile -Path $ProgressJson -Payload $state

Invoke-Step -State $state -Name 'stage1_voxtell' -ProgressJsonPath $ProgressJson -Command @(
    $Python,
    'scripts/run_stage1_voxtell_baseline.py',
    '--manifest', $Manifest,
    '--raw-root', $RawRoot,
    '--model-dir', $VoxTellModelDir,
    '--text-model', $TextModel,
    '--output-root', $Stage1Output,
    '--device', $Device,
    '--progress-json', $ProgressJson
)

Invoke-Step -State $state -Name 'build_proposals' -ProgressJsonPath $ProgressJson -Command @(
    $Python,
    'scripts/build_stage1_proposals.py',
    '--summary', (Join-Path $Stage1Output 'summary.json'),
    '--mask-root', $Stage1Output,
    '--output-root', $ProposalOutput,
    '--connectivity', '26',
    '--min-component-voxels', '20',
    '--margin-x', '6',
    '--margin-y', '6',
    '--margin-z', '3',
    '--save-component-masks'
)

Invoke-Step -State $state -Name 'stage2_refine' -ProgressJsonPath $ProgressJson -Command @(
    $Python,
    'scripts/run_stage2_on_stage1_proposals.py',
    '--proposal-manifest', (Join-Path $ProposalOutput 'proposal_manifest.jsonl'),
    '--raw-root', $RawRoot,
    '--checkpoint', $Checkpoint,
    '--variant', $Variant,
    '--device', $Device,
    '--output-root', $Stage2Output,
    '--progress-json', $ProgressJson
)

Invoke-Step -State $state -Name 'cluster_dedup' -ProgressJsonPath $ProgressJson -Command @(
    $Python,
    'scripts/cluster_stage1_stage2_proposals.py',
    '--manifest', (Join-Path $Stage2Output 'stage2_result_manifest.jsonl'),
    '--proposal-manifest', (Join-Path $ProposalOutput 'proposal_manifest.jsonl'),
    '--mask-root', $Stage2Output,
    '--output-root', $ClusterOutput,
    '--box-iou-threshold', '0.6',
    '--mask-iou-threshold', '0.5',
    '--min-foreground-voxels', '100'
)

Invoke-Step -State $state -Name 'summarize' -ProgressJsonPath $ProgressJson -Command @(
    $Python,
    'scripts/summarize_two_stage_run.py',
    '--subset-manifest', $Manifest,
    '--stage1-summary', (Join-Path $Stage1Output 'summary.json'),
    '--proposal-manifest', (Join-Path $ProposalOutput 'proposal_manifest.jsonl'),
    '--stage2-manifest', (Join-Path $Stage2Output 'stage2_result_manifest.jsonl'),
    '--cluster-summary', (Join-Path $ClusterOutput 'cluster_summary.jsonl'),
    '--cluster-members', (Join-Path $ClusterOutput 'cluster_members.jsonl'),
    '--output-json', $SummaryJson
)

$state.current_step = $null
$state.status = 'completed'
$state.finished_at = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
Write-JsonFile -Path $ProgressJson -Payload $state
