# push_via_api.ps1 — 走 api.github.com 推送（绕开被阻断的 github.com HTTPS）
# 用法： $env:GITHUB_TOKEN="github_pat_xxx"; .\tools\push_via_api.ps1 -Owner zhaochangjun1983 -Repo hodge-4096

param(
    [string]$Owner = "zhaochangjun1983",
    [string]$Repo  = "hodge-4096",
    [string]$Branch = "main",
    [string]$Message = "hodge-4096: CY4 上同调证书 + Lean 内核核验（首次提交）"
)

$ErrorActionPreference = "Stop"
$token = $env:GITHUB_TOKEN
if (-not $token) { throw "未设置 GITHUB_TOKEN 环境变量" }

$root = Split-Path -Parent $PSScriptRoot
$headers = @{
    Authorization = "Bearer $token"
    Accept        = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
    "User-Agent"  = "hodge-4096-push"
}
$api = "https://api.github.com"

# 1) 取本仓库已跟踪文件列表（尊重 .gitignore）
Push-Location $root
$files = git ls-files
Pop-Location
Write-Host "共 $($files.Count) 个文件待推送"

# 2) 逐个建 blob
$entries = New-Object System.Collections.Generic.List[object]
$i = 0
foreach ($f in $files) {
    $i++
    $full = Join-Path $root ($f -replace '/', '\')
    $bytes = [System.IO.File]::ReadAllBytes($full)
    $b64 = [Convert]::ToBase64String($bytes)
    $body = @{ content = $b64; encoding = "base64" } | ConvertTo-Json -Compress
    $blob = Invoke-RestMethod -Method Post -Uri "$api/repos/$Owner/$Repo/git/blobs" -Headers $headers -Body $body -ContentType "application/json"
    $entries.Add(@{ path = $f; mode = "100644"; type = "blob"; sha = $blob.sha })
    if ($i % 40 -eq 0) { Write-Host "  blob $i/$($files.Count)" }
}
Write-Host "blob 全部完成：$($entries.Count)"

# 3) 建 tree
$treeBody = @{ tree = $entries.ToArray() } | ConvertTo-Json -Depth 6 -Compress
$tree = Invoke-RestMethod -Method Post -Uri "$api/repos/$Owner/$Repo/git/trees" -Headers $headers -Body $treeBody -ContentType "application/json"
Write-Host "tree: $($tree.sha)  entries=$($tree.tree.Count)"

# 4) 建 commit（若是空仓库则无 parent）
$parents = @()
try {
    $ref = Invoke-RestMethod -Uri "$api/repos/$Owner/$Repo/git/ref/heads/$Branch" -Headers $headers
    $parents = @($ref.object.sha)
    Write-Host "已有分支头：$($ref.object.sha)"
} catch {
    Write-Host "分支 $Branch 尚不存在，按首个 commit 处理"
}
$commitBody = @{ message = $Message; tree = $tree.sha; parents = $parents } | ConvertTo-Json -Compress
$commit = Invoke-RestMethod -Method Post -Uri "$api/repos/$Owner/$Repo/git/commits" -Headers $headers -Body $commitBody -ContentType "application/json"
Write-Host "commit: $($commit.sha)"

# 5) 建或更新分支引用
if ($parents.Count -eq 0) {
    $refBody = @{ ref = "refs/heads/$Branch"; sha = $commit.sha } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Post -Uri "$api/repos/$Owner/$Repo/git/refs" -Headers $headers -Body $refBody -ContentType "application/json" | Out-Null
    Write-Host "分支 $Branch 已创建"
} else {
    $refBody = @{ sha = $commit.sha; force = $false } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Patch -Uri "$api/repos/$Owner/$Repo/git/refs/heads/$Branch" -Headers $headers -Body $refBody -ContentType "application/json" | Out-Null
    Write-Host "分支 $Branch 已更新"
}

# 6) 把默认分支设为 main（空仓库首次建 ref 后需要）
try {
    $patch = @{ default_branch = $Branch } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Patch -Uri "$api/repos/$Owner/$Repo" -Headers $headers -Body $patch -ContentType "application/json" | Out-Null
} catch { Write-Host "默认分支设置失败（可忽略）：$($_.Exception.Message)" }

Write-Host "`n完成：https://github.com/$Owner/$Repo/tree/$Branch"
